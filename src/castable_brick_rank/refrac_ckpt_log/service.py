"""SQLite WAL checkpoint log with BEGIN IMMEDIATE locking, dedupe, and rollback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

from castable_brick_rank.formula_rank_step.contracts import (
    RankOptimizerConfig,
    RankStepReceipt,
)
from castable_brick_rank.formula_rank_step.service import FormulaRankStepper
from castable_brick_rank.furnace_shard_fold.contracts import DEFAULT_RANK_WEIGHTS, ShardFoldLedger
from castable_brick_rank.refrac_ckpt_log.contracts import (
    CommitLogReceipt, EpochCheckpoint, EpochConflictError,
    IdempotencyConflictError, RetractedBatchError, RetractionReceipt, RollbackReceipt,
)
from castable_brick_rank.spall_drift_fence.contracts import SpallHoldRecord

_DDL_EPOCHS = (
    "CREATE TABLE IF NOT EXISTS refrac_epochs ("
    "epoch_id INTEGER PRIMARY KEY, parent_epoch INTEGER, campaign_step INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, fixed_weight_sum INTEGER NOT NULL, fixed_score_sum INTEGER NOT NULL, "
    "fixed_grad_sums_json TEXT NOT NULL, status TEXT NOT NULL, note TEXT NOT NULL, created_at TEXT NOT NULL)"
)
_DDL_COMMITS = (
    "CREATE TABLE IF NOT EXISTS lining_commits ("
    "batch_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL, zone_id TEXT NOT NULL, shard_id TEXT NOT NULL, "
    "payload_digest TEXT NOT NULL, item_count INTEGER NOT NULL, ledger_json TEXT NOT NULL, "
    "retracted INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)"
)
_DDL_HOLDS = (
    "CREATE TABLE IF NOT EXISTS spall_holds ("
    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_id INTEGER NOT NULL, expected_epoch INTEGER NOT NULL, "
    "shard_id TEXT NOT NULL, zone_id TEXT NOT NULL, reason TEXT NOT NULL, "
    "grad_norm REAL NOT NULL, attenuation_factor REAL NOT NULL, created_at TEXT NOT NULL)"
)
_INS_EPOCH = (
    "INSERT INTO refrac_epochs (epoch_id, parent_epoch, campaign_step, weights_json, "
    "fixed_weight_sum, fixed_score_sum, fixed_grad_sums_json, status, note, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_INS_COMMIT = (
    "INSERT INTO lining_commits (batch_key, epoch_id, zone_id, shard_id, payload_digest, "
    "item_count, ledger_json, retracted, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)"
)
_INS_HOLD = (
    "INSERT INTO spall_holds (epoch_id, expected_epoch, shard_id, zone_id, reason, "
    "grad_norm, attenuation_factor, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class _ReplayState:
    """Canonical ranking state reconstructed by replaying effective commits."""

    weights: tuple[float, float, float, float]
    campaign_step: int
    item_count: int
    fixed_weight_sum: int
    fixed_score_sum: int
    fixed_grad_sums: tuple[int, int, int, int]
    replayed_commits: int


def compute_payload_digest(payload: Any) -> str:
    """Compute canonical SHA-256 hex digest for batch idempotency verification."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def _row_to_checkpoint(row: sqlite3.Row) -> EpochCheckpoint:
    return EpochCheckpoint(
        epoch_id=int(row["epoch_id"]),
        parent_epoch=int(row["parent_epoch"]) if row["parent_epoch"] is not None else None,
        campaign_step=int(row["campaign_step"]),
        weights=tuple(float(v) for v in json.loads(row["weights_json"])),  # type: ignore[arg-type]
        fixed_weight_sum=int(row["fixed_weight_sum"]),
        fixed_score_sum=int(row["fixed_score_sum"]),
        fixed_grad_sums=tuple(int(v) for v in json.loads(row["fixed_grad_sums_json"])),  # type: ignore[arg-type]
        status=str(row["status"]),
        note=str(row["note"]),
        created_at=str(row["created_at"]),
    )


class RefractoryCheckpointLog:
    """Durable SQLite WAL ledger for epochs, idempotent lining commits, and spall holds."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_weights: tuple[float, float, float, float] = DEFAULT_RANK_WEIGHTS,
        optimizer_config: RankOptimizerConfig | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._optimizer_config = optimizer_config or RankOptimizerConfig(initial_weights=initial_weights)
        # Serialize operations on the shared connection so concurrent threads
        # cannot interleave statements or observe a half-rebuilt recovery state.
        self._op_lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema(initial_weights)

    def _init_schema(self, initial_weights: tuple[float, float, float, float]) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            for ddl in (_DDL_EPOCHS, _DDL_COMMITS, _DDL_HOLDS):
                self._conn.execute(ddl)
            existing = self._conn.execute("SELECT COUNT(*) AS cnt FROM refrac_epochs").fetchone()
            if existing is not None and int(existing["cnt"]) == 0:
                self._conn.execute(
                    _INS_EPOCH,
                    (0, None, 0, json.dumps(list(initial_weights)), 0, 0, "[0,0,0,0]", "active", "genesis_epoch", _utc_now_iso()),
                )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._op_lock:
            self._conn.close()

    def _active_row(self) -> EpochCheckpoint:
        row = self._conn.execute(
            "SELECT * FROM refrac_epochs WHERE status = 'active' ORDER BY epoch_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise RuntimeError("no active epoch found in refrac_epochs")
        return _row_to_checkpoint(row)

    def _next_epoch_id(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(epoch_id), 0) AS max_id FROM refrac_epochs").fetchone()
        return int(row["max_id"]) + 1

    def _replay_effective_commits(self, epoch_upper_bound: int | None = None) -> _ReplayState:
        """Replay non-tombstoned commits through the deterministic rank stepper.

        Each committed batch is exactly one campaign step and its stored
        ``ledger_json`` already contains the exact 10^11 aggregates the
        original staged stepper consumed. Replaying those aggregates in commit
        order therefore reconstructs, bit-for-bit, the weights and campaign
        steps that a clean rerun over only the effective (non-retracted)
        batches would produce — independent of the original micro-batch size.

        Must be called while holding an open ``BEGIN IMMEDIATE`` transaction so
        the commit set cannot change underneath the replay. Rows are streamed
        and only the current aggregate is held in memory, keeping recovery at
        O(commits) time and O(1) extra ledger memory.
        """
        stepper = FormulaRankStepper(config=self._optimizer_config, epoch_id=0, campaign_step=0)
        sql = (
            "SELECT batch_key, epoch_id, item_count, ledger_json FROM lining_commits "
            "WHERE retracted = 0"
        )
        params: tuple[Any, ...] = ()
        if epoch_upper_bound is not None:
            sql += " AND epoch_id <= ?"
            params = (int(epoch_upper_bound),)
        sql += " ORDER BY epoch_id ASC, rowid ASC"

        total_items = 0
        total_weight = total_score = 0
        total_grads = [0, 0, 0, 0]
        replayed = 0
        cursor = self._conn.execute(sql, params)
        while True:
            row = cursor.fetchone()
            if row is None:
                break
            blob = json.loads(row["ledger_json"])
            grads = tuple(int(v) for v in blob["fixed_grad_sums"])  # type: ignore[arg-type]
            aggregate = ShardFoldLedger(
                shard_id=f"ledger-replay:{row['batch_key']}",
                zone_id="ledger_replay",
                epoch_id=stepper.epoch_id,
                item_count=int(row["item_count"]),
                fixed_weight_sum=int(blob["fixed_weight_sum"]),
                fixed_score_sum=int(blob["fixed_score_sum"]),
                fixed_loss_sum=0,
                fixed_grad_sums=grads,  # type: ignore[arg-type]
            )
            stepper.accumulate_ledger(aggregate)
            stepper.apply_accumulated_step()
            total_items += int(row["item_count"])
            total_weight += int(blob["fixed_weight_sum"])
            total_score += int(blob["fixed_score_sum"])
            for idx in range(4):
                total_grads[idx] += grads[idx]
            replayed += 1
        cursor.close()
        return _ReplayState(
            weights=stepper.weights,
            campaign_step=stepper.campaign_step,
            item_count=total_items,
            fixed_weight_sum=total_weight,
            fixed_score_sum=total_score,
            fixed_grad_sums=(total_grads[0], total_grads[1], total_grads[2], total_grads[3]),
            replayed_commits=replayed,
        )

    def get_active_epoch(self) -> EpochCheckpoint:
        """Fetch the latest active checkpoint epoch."""
        with self._op_lock:
            return self._active_row()

    def get_epoch(self, epoch_id: int) -> EpochCheckpoint | None:
        """Fetch a specific checkpoint row by epoch_id."""
        with self._op_lock:
            row = self._conn.execute("SELECT * FROM refrac_epochs WHERE epoch_id = ?", (int(epoch_id),)).fetchone()
            return _row_to_checkpoint(row) if row is not None else None

    def list_epochs(self, limit: int = 50) -> list[EpochCheckpoint]:
        """Return recent checkpoint epochs ordered descending by epoch_id."""
        with self._op_lock:
            rows = self._conn.execute("SELECT * FROM refrac_epochs ORDER BY epoch_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [_row_to_checkpoint(row) for row in rows]

    def list_spall_holds(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent quarantined or stale-rejected shard holds."""
        with self._op_lock:
            rows = self._conn.execute("SELECT * FROM spall_holds ORDER BY hold_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(row) for row in rows]

    def commit_batch(
        self,
        batch_key: str,
        expected_epoch: int,
        payload_digest: str,
        step_receipt: RankStepReceipt,
        shard_ledgers: Sequence[ShardFoldLedger],
        holds: Sequence[SpallHoldRecord] = (),
        note: str = "micro_batch_commit",
    ) -> CommitLogReceipt:
        """Persist an idempotent batch commit under BEGIN IMMEDIATE optimistic locking."""
        clean_key = batch_key.strip()
        if not clean_key:
            raise ValueError("batch_key must be non-empty")

        with self._op_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM lining_commits WHERE batch_key = ?", (clean_key,)).fetchone()
                if existing is not None:
                    if int(existing["retracted"]) == 1:
                        # A withdrawn/distorted batch is a permanent tombstone:
                        # re-uploading it under the original key must never be
                        # served the old idempotent receipt or re-enter ranking.
                        raise RetractedBatchError(clean_key)
                    if str(existing["payload_digest"]) != payload_digest:
                        raise IdempotencyConflictError(clean_key, str(existing["payload_digest"]), payload_digest)
                    ckpt = _row_to_checkpoint(
                        self._conn.execute("SELECT * FROM refrac_epochs WHERE epoch_id = ?", (int(existing["epoch_id"]),)).fetchone()
                    )
                    self._conn.execute("COMMIT")
                    return CommitLogReceipt(
                        batch_key=clean_key, epoch_id=ckpt.epoch_id, campaign_step=ckpt.campaign_step,
                        duplicate=True, weights=ckpt.weights, items_committed=int(existing["item_count"]),
                        holds_recorded=0, payload_digest=payload_digest,
                    )

                active = self._active_row()
                if active.epoch_id != int(expected_epoch):
                    raise EpochConflictError(int(expected_epoch), active.epoch_id)

                next_epoch_id = self._next_epoch_id()
                valid = [l for l in shard_ledgers if not l.retracted]
                add_items = sum(l.item_count for l in valid)
                add_weight = sum(l.fixed_weight_sum for l in valid)
                add_score = sum(l.fixed_score_sum for l in valid)
                add_grads = [sum(l.fixed_grad_sums[i] for l in valid) for i in range(4)]
                new_grads = [active.fixed_grad_sums[i] + add_grads[i] for i in range(4)]
                now_iso = _utc_now_iso()

                self._conn.execute(
                    _INS_EPOCH,
                    (
                        next_epoch_id, active.epoch_id, step_receipt.campaign_step,
                        json.dumps(list(step_receipt.next_weights)), active.fixed_weight_sum + add_weight,
                        active.fixed_score_sum + add_score, json.dumps(new_grads), "active", note, now_iso,
                    ),
                )
                agg_blob = {
                    "shards": [l.to_dict() for l in shard_ledgers],
                    "fixed_weight_sum": add_weight, "fixed_score_sum": add_score, "fixed_grad_sums": add_grads,
                }
                self._conn.execute(
                    _INS_COMMIT,
                    (
                        clean_key, next_epoch_id, shard_ledgers[0].zone_id if shard_ledgers else "none",
                        shard_ledgers[0].shard_id if shard_ledgers else "none", payload_digest,
                        add_items, json.dumps(agg_blob, separators=(",", ":")), now_iso,
                    ),
                )
                for hold in holds:
                    self._conn.execute(
                        _INS_HOLD,
                        (hold.epoch_id, hold.expected_epoch, hold.shard_id, hold.zone_id, hold.reason, hold.grad_norm, hold.attenuation_factor, now_iso),
                    )
                self._conn.execute("COMMIT")
                return CommitLogReceipt(
                    batch_key=clean_key, epoch_id=next_epoch_id, campaign_step=step_receipt.campaign_step,
                    duplicate=False, weights=step_receipt.next_weights, items_committed=add_items,
                    holds_recorded=len(holds), payload_digest=payload_digest,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_batch(self, batch_key: str, reason: str = "late_shard_retraction") -> RetractionReceipt:
        """Retract a committed batch and rebuild ranking state from survivors.

        The batch is marked as a permanent tombstone and a fresh epoch is
        appended whose weights and campaign step are the deterministic replay
        of every still-effective commit — identical to rerunning the campaign
        with only the valid batches (and invariant to the original micro-batch
        size). Exact integer residual sums are reported on the receipt.
        """
        clean_key = batch_key.strip()
        with self._op_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM lining_commits WHERE batch_key = ?", (clean_key,)).fetchone()
                if row is None:
                    raise KeyError(f"unknown batch_key: {clean_key}")
                active = self._active_row()
                if int(row["retracted"]) == 1:
                    self._conn.execute("COMMIT")
                    return RetractionReceipt(
                        clean_key, True, active.epoch_id, active.epoch_id, 0,
                        active.fixed_score_sum, active.fixed_grad_sums,
                        rebuilt_weights=active.weights, rebuilt_campaign_step=active.campaign_step,
                    )

                retracted_items = int(row["item_count"])
                self._conn.execute("UPDATE lining_commits SET retracted = 1 WHERE batch_key = ?", (clean_key,))

                # Rebuild from the surviving (non-tombstoned) commit sequence.
                rebuilt = self._replay_effective_commits()
                new_epoch_id = self._next_epoch_id()
                now_iso = _utc_now_iso()

                self._conn.execute(
                    _INS_EPOCH,
                    (
                        new_epoch_id, active.epoch_id, rebuilt.campaign_step,
                        json.dumps(list(rebuilt.weights)), rebuilt.fixed_weight_sum,
                        rebuilt.fixed_score_sum, json.dumps(list(rebuilt.fixed_grad_sums)),
                        "active", f"retract:{clean_key}:{reason}", now_iso,
                    ),
                )
                self._conn.execute("COMMIT")
                return RetractionReceipt(
                    clean_key, False, active.epoch_id, new_epoch_id, retracted_items,
                    rebuilt.fixed_score_sum, rebuilt.fixed_grad_sums,  # type: ignore[arg-type]
                    rebuilt_weights=rebuilt.weights, rebuilt_campaign_step=rebuilt.campaign_step,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_epoch(self, target_epoch: int, reason: str = "operator_rollback") -> RollbackReceipt:
        """Roll back to target_epoch and mint a fresh fencing epoch.

        History after the target is marked ``rolled_back`` and its commits are
        truncated with tombstones. The new fence checkpoint is then rebuilt by
        replaying the non-retracted commits at or before the target boundary.
        Existing retractions (e.g. a concurrently withdrawn distortion batch)
        stay tombstones, so the waste batch can never re-enter fine ranking,
        while every confirmed valid batch in the target version is restored
        with weights and campaign step identical to a clean rerun.
        """
        target_id = int(target_epoch)
        with self._op_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target_row = self._conn.execute("SELECT * FROM refrac_epochs WHERE epoch_id = ?", (target_id,)).fetchone()
                if target_row is None:
                    raise KeyError(f"target epoch does not exist: {target_id}")
                target = _row_to_checkpoint(target_row)
                sup_rows = self._conn.execute(
                    "SELECT epoch_id FROM refrac_epochs WHERE epoch_id > ? AND status = 'active' ORDER BY epoch_id",
                    (target_id,),
                ).fetchall()
                superseded = tuple(int(r["epoch_id"]) for r in sup_rows)

                self._conn.execute("UPDATE refrac_epochs SET status = 'rolled_back' WHERE epoch_id > ?", (target_id,))
                # Truncate commits belonging to the discarded forward branch.
                # The flag is monotonic: an already-retracted waste batch stays
                # excluded even when a concurrent retract raced this rollback.
                self._conn.execute("UPDATE lining_commits SET retracted = 1 WHERE epoch_id > ?", (target_id,))

                rebuilt = self._replay_effective_commits(epoch_upper_bound=target_id)
                fence_epoch = self._next_epoch_id()
                now_iso = _utc_now_iso()

                self._conn.execute(
                    _INS_EPOCH,
                    (
                        fence_epoch, target.epoch_id, rebuilt.campaign_step,
                        json.dumps(list(rebuilt.weights)), rebuilt.fixed_weight_sum,
                        rebuilt.fixed_score_sum, json.dumps(list(rebuilt.fixed_grad_sums)),
                        "active", f"rollback_to:{target.epoch_id}:{reason}", now_iso,
                    ),
                )
                self._conn.execute("COMMIT")
                return RollbackReceipt(
                    target.epoch_id, superseded, fence_epoch,
                    rebuilt.campaign_step, rebuilt.weights,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
