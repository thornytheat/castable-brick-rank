"""End-to-end orchestration pipeline connecting all seven refractory ranking services."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Sequence

from castable_brick_rank.alumina_feat_align.service import AluminaFeatureAligner
from castable_brick_rank.formula_rank_step.contracts import RankOptimizerConfig
from castable_brick_rank.formula_rank_step.service import FormulaRankStepper
from castable_brick_rank.furnace_shard_fold.service import FurnaceShardFolder
from castable_brick_rank.lining_req_batch.contracts import CampaignWindowSpec, RecipeCandidate
from castable_brick_rank.lining_req_batch.service import LiningRequestBatcher, load_campaign_payload
from castable_brick_rank.recipe_reconciler.service import RecipeParityReconciler
from castable_brick_rank.refrac_ckpt_log.service import RefractoryCheckpointLog, compute_payload_digest
from castable_brick_rank.spall_drift_fence.contracts import FencePolicy
from castable_brick_rank.spall_drift_fence.service import SpallDriftFence


class RefractoryRankingPipeline:
    """Thread-safe coordinator for refractory recipe ranking, checkpoints, and rollback."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        optimizer_config: RankOptimizerConfig | None = None,
        fence_policy: FencePolicy | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._opt_config = optimizer_config or RankOptimizerConfig()
        self._batcher = LiningRequestBatcher()
        self._aligner = AluminaFeatureAligner()
        self._folder = FurnaceShardFolder()
        self._ckpt_log = RefractoryCheckpointLog(
            db_path=db_path,
            initial_weights=self._opt_config.initial_weights,
            optimizer_config=self._opt_config,
        )
        active = self._ckpt_log.get_active_epoch()
        self._fence = SpallDriftFence(policy=fence_policy, active_epoch=active.epoch_id)
        self._stepper = FormulaRankStepper(config=self._opt_config, epoch_id=active.epoch_id, campaign_step=active.campaign_step)
        self._stepper.reset_to_checkpoint(active.epoch_id, active.weights, active.campaign_step)
        self._reconciler = RecipeParityReconciler(optimizer_config=self._opt_config)

    def close(self) -> None:
        """Close underlying SQLite checkpoint log resources."""
        with self._lock:
            self._ckpt_log.close()

    def get_active_state(self) -> dict[str, Any]:
        """Return active epoch checkpoint, fence epoch, and pending accumulator state."""
        with self._lock:
            active = self._ckpt_log.get_active_epoch()
            return {
                "active_epoch": active.to_dict(),
                "fence_epoch": self._fence.active_epoch,
                "stepper": self._stepper.snapshot().to_dict(),
                "recent_holds": self._ckpt_log.list_spall_holds(limit=10),
            }

    def list_epochs(self, limit: int = 25) -> dict[str, Any]:
        """List recent epoch checkpoints and spall holds."""
        with self._lock:
            return {
                "active_epoch": self._ckpt_log.get_active_epoch().epoch_id,
                "epochs": [ckpt.to_dict() for ckpt in self._ckpt_log.list_epochs(limit=limit)],
                "spall_holds": self._ckpt_log.list_spall_holds(limit=limit),
            }

    def commit_candidates(
        self,
        batch_key: str,
        candidates: Sequence[RecipeCandidate],
        window_cutoff_ts: int,
        micro_batch_size: int = 4,
        expected_epoch: int | None = None,
        shard_epoch_override: int | None = None,
    ) -> dict[str, Any]:
        """Run full causal batching -> alignment -> fold -> fence -> rank step -> WAL commit."""
        with self._lock:
            active = self._ckpt_log.get_active_epoch()
            target_epoch = active.epoch_id if expected_epoch is None else int(expected_epoch)
            spec = CampaignWindowSpec(int(window_cutoff_ts), max(1, int(micro_batch_size)))
            ordered, exclusion_stats = self._batcher.filter_and_order(candidates, spec)
            payload_digest = compute_payload_digest({"window_cutoff_ts": spec.window_cutoff_ts, "records": [c.to_dict() for c in ordered]})

            aligned_report = self._aligner.align_batch(ordered)
            aligned_by_key = {(v.zone_id, v.furnace_id, v.recipe_id, v.campaign_ts, v.seq_no): v for v in aligned_report.aligned_vectors}
            shards, _ = self._batcher.partition_by_zone_shards(ordered, spec)
            fold_epoch = active.epoch_id if shard_epoch_override is None else int(shard_epoch_override)

            ledgers = [
                self._folder.fold_shard(
                    shard_id,
                    [aligned_by_key[(c.zone_id, c.furnace_id, c.recipe_id, c.campaign_ts, c.seq_no)] for c in shards[shard_id]],
                    active.weights,
                    epoch_id=fold_epoch,
                )
                for shard_id in sorted(shards)
            ]
            verdict = self._fence.arbitrate_shards(ledgers, expected_epoch=active.epoch_id)

            staged = FormulaRankStepper(config=self._opt_config, epoch_id=active.epoch_id, campaign_step=active.campaign_step)
            staged.reset_to_checkpoint(active.epoch_id, active.weights, active.campaign_step)
            staged.accumulate_verdict(verdict)
            step_receipt = staged.apply_accumulated_step(expected_epoch=active.epoch_id)

            commit_receipt = self._ckpt_log.commit_batch(
                batch_key, target_epoch, payload_digest, step_receipt, verdict.accepted_ledgers, verdict.holds
            )
            if not commit_receipt.duplicate:
                self._stepper.reset_to_checkpoint(commit_receipt.epoch_id, commit_receipt.weights, commit_receipt.campaign_step)
                self._fence.sync_epoch(commit_receipt.epoch_id)

            ranked = self._folder.rank_candidates(aligned_report.aligned_vectors, weights=commit_receipt.weights)
            return {
                "commit": commit_receipt.to_dict(),
                "exclusion_stats": exclusion_stats.to_dict(),
                "fence_summary": {
                    "accepted_shards": len(verdict.accepted_ledgers), "attenuated_count": verdict.attenuated_count,
                    "quarantined_count": verdict.quarantined_count, "rejected_stale_count": verdict.rejected_stale_count,
                    "shard_weights": verdict.shard_weights,
                },
                "top_recipes": [entry.to_dict() for entry in ranked[:10]],
            }

    def retract_batch(self, batch_key: str, reason: str = "late_shard_retraction") -> dict[str, Any]:
        """Retract a committed batch and synchronize fence and stepper to the new epoch."""
        with self._lock:
            receipt = self._ckpt_log.retract_batch(batch_key=batch_key, reason=reason)
            active = self._ckpt_log.get_active_epoch()
            self._stepper.reset_to_checkpoint(active.epoch_id, active.weights, active.campaign_step)
            self._fence.sync_epoch(active.epoch_id)
            return {"retraction": receipt.to_dict(), "active_epoch": active.to_dict()}

    def rollback_to_epoch(self, target_epoch: int, reason: str = "operator_rollback") -> dict[str, Any]:
        """Roll back checkpoint log and isolate downstream stepper and drift fence."""
        with self._lock:
            receipt = self._ckpt_log.rollback_to_epoch(target_epoch=target_epoch, reason=reason)
            self._stepper.reset_to_checkpoint(receipt.new_fence_epoch, receipt.restored_weights, receipt.restored_campaign_step)
            self._fence.sync_epoch(receipt.new_fence_epoch)
            return {"rollback": receipt.to_dict(), "active_epoch": self._ckpt_log.get_active_epoch().to_dict()}

    def run_campaign_file(self, path: str | Path, batch_key: str) -> dict[str, Any]:
        """Load a JSON refractory campaign file and execute one durable commit."""
        spec, records = load_campaign_payload(path)
        return self.commit_candidates(batch_key, records, spec.window_cutoff_ts, spec.micro_batch_size)

    def run_diagnostics(self, candidates: Sequence[RecipeCandidate], cutoff_ts: int) -> dict[str, Any]:
        """Execute parity probe, memory probe, and fault replay diagnostics."""
        return {
            "parity": self._reconciler.run_parity_probe(candidates, cutoff_ts=cutoff_ts).to_dict(),
            "memory_probe": self._reconciler.run_memory_probe(small_items=60, large_items=240).to_dict(),
            "fault_replay": self._reconciler.run_fault_replay(candidates, cutoff_ts=cutoff_ts).to_dict(),
        }
