"""Six-schedule parity reconciliation, fault replay, and tracemalloc memory probe."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from castable_brick_rank.alumina_feat_align.service import AluminaFeatureAligner
from castable_brick_rank.formula_rank_step.contracts import RankOptimizerConfig, StaleEpochError
from castable_brick_rank.formula_rank_step.service import FormulaRankStepper
from castable_brick_rank.furnace_shard_fold.service import FurnaceShardFolder
from castable_brick_rank.lining_req_batch.contracts import CampaignWindowSpec, RecipeCandidate
from castable_brick_rank.lining_req_batch.service import LiningRequestBatcher
from castable_brick_rank.recipe_reconciler.contracts import (
    FaultReplayReport, MemoryProbeReport, ParityProbeReport, ScheduleOutcome,
)
from castable_brick_rank.refrac_ckpt_log.service import RefractoryCheckpointLog, compute_payload_digest
from castable_brick_rank.refrac_ckpt_log.contracts import RetractedBatchError
from castable_brick_rank.spall_drift_fence.service import SpallDriftFence

_ZONES = ("slag_line", "impact_pad", "hearth_bottom", "tuyere_ring")


def generate_synthetic_campaign(
    count: int, seed: int = 9820, cutoff_ts: int = 1740000000
) -> list[RecipeCandidate]:
    """Generate deterministic synthetic refractory castable and brick candidates."""
    rng = random.Random(seed)
    records: list[RecipeCandidate] = []
    for idx in range(count):
        zone = _ZONES[idx % len(_ZONES)]
        al_mg = round(7.5 + rng.uniform(0.0, 8.5), 4)
        shock = round(20.0 + rng.uniform(0.0, 32.0), 3)
        basicity = round(1.8 + rng.uniform(0.0, 1.9), 4)
        ccs = round(85.0 + rng.uniform(0.0, 65.0), 3)
        label = round(min(0.99, max(0.05, 0.25 + 0.02 * al_mg + 0.008 * shock + 0.002 * ccs)), 4)
        records.append(
            RecipeCandidate(
                recipe_id=f"REFRAC-{idx:05d}", furnace_id=f"LF-{(idx % 3) + 1:02d}",
                zone_id=zone, shard_id=f"shard-{zone}-{idx % 2}",
                campaign_ts=cutoff_ts - 3600 + (idx * 5) % 3500, seq_no=idx + 1,
                alumina_magnesia_ratio=al_mg, thermal_shock_cycles=shock,
                slag_basicity_index=basicity, cold_crushing_strength=ccs,
                spall_resistance_label=label, status="active", is_padding=False,
            )
        )
    return records


class RecipeParityReconciler:
    """Verifies exact parity across six schedules, fault replay, and linear memory."""

    def __init__(self, optimizer_config: RankOptimizerConfig | None = None) -> None:
        self._batcher = LiningRequestBatcher()
        self._aligner = AluminaFeatureAligner()
        self._folder = FurnaceShardFolder()
        self._opt_config = optimizer_config or RankOptimizerConfig()

    def _execute_schedule(
        self,
        schedule_name: str,
        candidates: Sequence[RecipeCandidate],
        cutoff_ts: int,
        micro_batch_size: int,
        by_shard: bool = False,
        reverse_shards: bool = False,
    ) -> ScheduleOutcome:
        spec = CampaignWindowSpec(window_cutoff_ts=cutoff_ts, micro_batch_size=max(1, micro_batch_size))
        ordered, _ = self._batcher.filter_and_order(candidates, spec)
        aligned_report = self._aligner.align_batch(ordered)
        aligned_by_key = {
            (v.zone_id, v.furnace_id, v.recipe_id, v.campaign_ts, v.seq_no): v
            for v in aligned_report.aligned_vectors
        }
        stepper = FormulaRankStepper(config=self._opt_config, epoch_id=0, campaign_step=0)
        ledgers = []

        if by_shard:
            shard_map, _ = self._batcher.partition_by_zone_shards(candidates, spec)
            groups = [(sid, shard_map[sid]) for sid in sorted(shard_map, reverse=reverse_shards)]
        else:
            slices = self._batcher.slice_micro_batches(candidates, spec)
            groups = [
                (f"{schedule_name}-slice-{s.slice_index}", s.active_items)
                for s in slices if s.active_items
            ]

        for group_id, items in groups:
            vecs = [aligned_by_key[(c.zone_id, c.furnace_id, c.recipe_id, c.campaign_ts, c.seq_no)] for c in items]
            ledger = self._folder.fold_shard(group_id, vecs, stepper.weights, epoch_id=stepper.epoch_id)
            ledgers.append(ledger)
            stepper.accumulate_ledger(ledger)

        merged = self._folder.merge_ledgers(ledgers, epoch_id=0)
        receipt = stepper.apply_accumulated_step(expected_epoch=0)
        ranked = self._folder.rank_candidates(aligned_report.aligned_vectors, receipt.next_weights)
        return ScheduleOutcome(
            schedule_name=schedule_name, active_items=merged.total_items,
            fixed_weight_sum=merged.fixed_weight_sum, fixed_score_sum=merged.fixed_score_sum,
            fixed_grad_sums=merged.fixed_grad_sums, next_weights=receipt.next_weights,
            ranked_recipe_ids=tuple(entry.recipe_id for entry in ranked),
            ranked_fixed_scores=tuple(entry.fixed_score for entry in ranked),
        )

    def run_parity_probe(
        self,
        candidates: Sequence[RecipeCandidate],
        cutoff_ts: int,
        micro_batch_size: int = 2,
        shuffle_seed: int = 42,
    ) -> ParityProbeReport:
        """Compare single, micro, full, shuffled, multi-zone, and padded schedules."""
        base_list = list(candidates)
        shuffled = list(base_list)
        random.Random(shuffle_seed).shuffle(shuffled)
        padded = self._batcher.build_padded_stream(base_list, padding_slots=4, discontinued_slots=3, cutoff_ts=cutoff_ts)
        padded.append(
            RecipeCandidate(
                "FUTURE-LEAK-PROBE", "LF-99", "slag_line", "shard-future",
                cutoff_ts + 7200, 999999, 99.0, 99.0, 9.9, 999.0, 1.0, "active", False,
            )
        )

        outcomes = {
            "full_batch": self._execute_schedule("full_batch", base_list, cutoff_ts, max(1, len(base_list))),
            "single_item": self._execute_schedule("single_item", base_list, cutoff_ts, 1),
            "micro_batch": self._execute_schedule("micro_batch", base_list, cutoff_ts, micro_batch_size),
            "shuffled": self._execute_schedule("shuffled", shuffled, cutoff_ts, micro_batch_size),
            "multi_zone_shard": self._execute_schedule(
                "multi_zone_shard", shuffled, cutoff_ts, micro_batch_size, by_shard=True, reverse_shards=True
            ),
            "padded_masked": self._execute_schedule("padded_masked", padded, cutoff_ts, micro_batch_size),
        }

        baseline = outcomes["full_batch"]
        mismatches: list[str] = []
        max_weight_drift, max_grad_diff, ranking_match = 0.0, 0, True

        for name, outcome in outcomes.items():
            if outcome.fixed_score_sum != baseline.fixed_score_sum:
                mismatches.append(f"{name}:fixed_score_sum")
            if outcome.fixed_weight_sum != baseline.fixed_weight_sum:
                mismatches.append(f"{name}:fixed_weight_sum")
            grad_diffs = [abs(a - b) for a, b in zip(outcome.fixed_grad_sums, baseline.fixed_grad_sums)]
            max_grad_diff = max(max_grad_diff, *grad_diffs)
            if any(d != 0 for d in grad_diffs):
                mismatches.append(f"{name}:fixed_grad_sums")
            drifts = [abs(a - b) for a, b in zip(outcome.next_weights, baseline.next_weights)]
            max_weight_drift = max(max_weight_drift, *drifts)
            if any(d > 0.0 for d in drifts):
                mismatches.append(f"{name}:next_weights")
            if outcome.ranked_recipe_ids != baseline.ranked_recipe_ids or outcome.ranked_fixed_scores != baseline.ranked_fixed_scores:
                ranking_match = False
                mismatches.append(f"{name}:ranking_order")

        return ParityProbeReport(
            baseline_schedule="full_batch", all_exact_match=not mismatches,
            max_weight_drift=max_weight_drift, max_fixed_grad_diff=max_grad_diff,
            ranking_order_match=ranking_match, outcomes=outcomes, mismatches=tuple(mismatches),
        )

    def run_memory_probe(self, small_items: int = 80, large_items: int = 320) -> MemoryProbeReport:
        """Measure peak heap growth via tracemalloc to confirm O(N) memory behavior."""
        if small_items <= 0 or large_items <= small_items:
            raise ValueError("require 0 < small_items < large_items")
        t0 = time.perf_counter()

        def _measure_peak_kb(n_items: int) -> float:
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            cands = generate_synthetic_campaign(n_items, seed=9820 + n_items)
            ordered, _ = self._batcher.filter_and_order(cands, CampaignWindowSpec(1740000000, 32))
            report = self._aligner.align_batch(ordered)
            ledger = self._folder.fold_shard("mem-probe", report.aligned_vectors)
            self._folder.merge_ledgers([ledger])
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            return peak_bytes / 1024.0

        peak_small, peak_large = _measure_peak_kb(small_items), _measure_peak_kb(large_items)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_ratio = large_items / float(small_items)
        scaling_ratio = peak_large / max(peak_small, 1.0)
        return MemoryProbeReport(
            small_items=small_items, large_items=large_items,
            peak_kb_small=peak_small, peak_kb_large=peak_large,
            bytes_per_item_large=(peak_large * 1024.0) / float(large_items),
            scaling_ratio=scaling_ratio, linear_bound_ok=scaling_ratio <= (n_ratio * 2.2 + 2.0),
            elapsed_ms=elapsed_ms,
        )

    def run_fault_replay(self, candidates: Sequence[RecipeCandidate], cutoff_ts: int) -> FaultReplayReport:
        """Replay duplicate commits, stale-epoch shards, late retraction, and rollback."""
        parity = self.run_parity_probe(candidates, cutoff_ts=cutoff_ts)
        ckpt_log = RefractoryCheckpointLog(
            ":memory:",
            initial_weights=self._opt_config.initial_weights,
            optimizer_config=self._opt_config,
        )
        try:
            stepper = FormulaRankStepper(config=self._opt_config, epoch_id=0, campaign_step=0)
            fence = SpallDriftFence(active_epoch=0)
            ordered, _ = self._batcher.filter_and_order(candidates, CampaignWindowSpec(cutoff_ts, 4))
            aligned = self._aligner.align_batch(ordered).aligned_vectors
            mid = max(1, len(aligned) // 2)
            part_a, part_b = aligned[:mid], (aligned[mid:] or aligned[:1])

            ledger_a = self._folder.fold_shard("shard-a", part_a, stepper.weights, epoch_id=0)
            verdict_a = fence.arbitrate_shards([ledger_a], expected_epoch=0)
            stepper.accumulate_verdict(verdict_a)
            step_a = stepper.apply_accumulated_step(expected_epoch=0)
            commit_a = ckpt_log.commit_batch("batch-A", 0, compute_payload_digest({"part": "A", "n": len(part_a)}), step_a, verdict_a.accepted_ledgers)
            fence.sync_epoch(commit_a.epoch_id)
            epoch_after_a = ckpt_log.get_active_epoch()

            ledger_b = self._folder.fold_shard("shard-b", part_b, stepper.weights, epoch_id=1)
            verdict_b = fence.arbitrate_shards([ledger_b], expected_epoch=1)
            stepper.accumulate_verdict(verdict_b)
            step_b = stepper.apply_accumulated_step(expected_epoch=1)
            digest_b = compute_payload_digest({"part": "B", "n": len(part_b)})
            commit_b = ckpt_log.commit_batch("batch-B", 1, digest_b, step_b, verdict_b.accepted_ledgers)
            fence.sync_epoch(commit_b.epoch_id)

            dup_b = ckpt_log.commit_batch("batch-B", 1, digest_b, step_b, verdict_b.accepted_ledgers)
            stale_ledger = self._folder.fold_shard("shard-stale", part_a, stepper.weights, epoch_id=0)
            stale_verdict = fence.arbitrate_shards([stale_ledger], expected_epoch=commit_b.epoch_id)
            retract_res = ckpt_log.retract_batch("batch-B", reason="late_kiln_correction")

            # Retraction must rebuild weights/step exactly like a clean rerun
            # containing only batch-A (the sole surviving effective commit).
            retraction_rebuild_matches_clean = (
                not retract_res.already_retracted
                and retract_res.rebuilt_campaign_step == step_a.campaign_step
                and tuple(retract_res.rebuilt_weights) == tuple(step_a.next_weights)
            )

            # Re-uploading the withdrawn batch under its original key must be
            # explicitly rejected instead of returning the old receipt.
            retracted_key_recommit_rejected = False
            try:
                ckpt_log.commit_batch("batch-B", 1, digest_b, step_b, verdict_b.accepted_ledgers)
            except RetractedBatchError:
                retracted_key_recommit_rejected = True

            rb = ckpt_log.rollback_to_epoch(commit_a.epoch_id, reason="fault_replay_rollback")
            stepper.reset_to_checkpoint(rb.new_fence_epoch, rb.restored_weights, rb.restored_campaign_step)
            fence.sync_epoch(rb.new_fence_epoch)

            rollback_isolated = False
            try:
                stepper.accumulate_ledger(ledger_b)
            except StaleEpochError:
                rollback_isolated = True

            return FaultReplayReport(
                parity_exact=parity.all_exact_match,
                duplicate_deduped=dup_b.duplicate and dup_b.epoch_id == commit_b.epoch_id,
                stale_shard_blocked=stale_verdict.rejected_stale_count == 1 and not stale_verdict.accepted_ledgers,
                retraction_zero_residual=(
                    not retract_res.already_retracted
                    and retract_res.remaining_fixed_score_sum == epoch_after_a.fixed_score_sum
                    and retract_res.remaining_fixed_grad_sums == epoch_after_a.fixed_grad_sums
                ),
                rollback_isolated_stale_stepper=rollback_isolated,
                active_epoch_after_replay=ckpt_log.get_active_epoch().epoch_id,
                holds_logged=len(stale_verdict.holds),
                parity_summary={
                    "all_exact_match": parity.all_exact_match, "max_weight_drift": parity.max_weight_drift,
                    "max_fixed_grad_diff": parity.max_fixed_grad_diff, "ranking_order_match": parity.ranking_order_match,
                },
                retraction_rebuild_matches_clean_rerun=retraction_rebuild_matches_clean,
                retracted_key_recommit_rejected=retracted_key_recommit_rejected,
            )
        finally:
            ckpt_log.close()
