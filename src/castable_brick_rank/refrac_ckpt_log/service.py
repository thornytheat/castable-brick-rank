"""SQLite WAL checkpoint log with BEGIN IMMEDIATE locking, dedupe, and rollback."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Sequence

from castable_brick_rank.formula_rank_step.contracts import RankStepReceipt
from castable_brick_rank.furnace_shard_fold.contracts import DEFAULT_RANK_WEIGHTS, ShardFoldLedger
from castable_brick_rank.refrac_ckpt_log.contracts import (
    CommitLogReceipt, EpochCheckpoint, EpochConflictError,
    IdempotencyConflictError, RetractionReceipt, RollbackReceipt,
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
    ) -> None:
        self._db_path = str(db_path)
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

    def get_active_epoch(self) -> EpochCheckpoint:
        """Fetch the latest active checkpoint epoch."""
        return self._active_row()

    def get_epoch(self, epoch_id: int) -> EpochCheckpoint | None:
        """Fetch a specific checkpoint row by epoch_id."""
        row = self._conn.execute("SELECT * FROM refrac_epochs WHERE epoch_id = ?", (int(epoch_id),)).fetchone()
        return _row_to_checkpoint(row) if row is not None else None

    def list_epochs(self, limit: int = 50) -> list[EpochCheckpoint]:
        """Return recent checkpoint epochs ordered descending by epoch_id."""
        rows = self._conn.execute("SELECT * FROM refrac_epochs ORDER BY epoch_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [_row_to_checkpoint(row) for row in rows]

    def list_spall_holds(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent quarantined or stale-rejected shard holds."""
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

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute("SELECT * FROM lining_commits WHERE batch_key = ?", (clean_key,)).fetchone()
            if existing is not None:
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
        """Retract a committed batch by subtracting its exact 10^11 ledger and bumping epoch."""
        clean_key = batch_key.strip()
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
                )

            blob = json.loads(row["ledger_json"])
            rem_weight = max(0, active.fixed_weight_sum - int(blob["fixed_weight_sum"]))
            rem_score = active.fixed_score_sum - int(blob["fixed_score_sum"])
            rem_grads = tuple(active.fixed_grad_sums[i] - int(blob["fixed_grad_sums"][i]) for i in range(4))
            new_epoch_id = self._next_epoch_id()

            self._conn.execute("UPDATE lining_commits SET retracted = 1 WHERE batch_key = ?", (clean_key,))
            self._conn.execute(
                _INS_EPOCH,
                (
                    new_epoch_id, active.epoch_id, active.campaign_step, json.dumps(list(active.weights)),
                    rem_weight, rem_score, json.dumps(list(rem_grads)), "active", f"retract:{clean_key}:{reason}", _utc_now_iso(),
                ),
            )
            self._conn.execute("COMMIT")
            return RetractionReceipt(
                clean_key, False, active.epoch_id, new_epoch_id, int(row["item_count"]),
                rem_score, rem_grads,  # type: ignore[arg-type]
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_to_epoch(self, target_epoch: int, reason: str = "operator_rollback") -> RollbackReceipt:
        """Roll back to target_epoch and mint a fresh fencing epoch isolating stale workers."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            target_row = self._conn.execute("SELECT * FROM refrac_epochs WHERE epoch_id = ?", (int(target_epoch),)).fetchone()
            if target_row is None:
                raise KeyError(f"target epoch does not exist: {target_epoch}")
            target = _row_to_checkpoint(target_row)
            sup_rows = self._conn.execute(
                "SELECT epoch_id FROM refrac_epochs WHERE epoch_id > ? AND status = 'active' ORDER BY epoch_id",
                (int(target_epoch),),
            ).fetchall()
            superseded = tuple(int(r["epoch_id"]) for r in sup_rows)

            self._conn.execute("UPDATE refrac_epochs SET status = 'rolled_back' WHERE epoch_id > ?", (int(target_epoch),))
            self._conn.execute("UPDATE lining_commits SET retracted = 1 WHERE epoch_id > ?", (int(target_epoch),))
            fence_epoch = self._next_epoch_id()

            self._conn.execute(
                _INS_EPOCH,
                (
                    fence_epoch, target.epoch_id, target.campaign_step, json.dumps(list(target.weights)),
                    target.fixed_weight_sum, target.fixed_score_sum, json.dumps(list(target.fixed_grad_sums)),
                    "active", f"rollback_to:{target.epoch_id}:{reason}", _utc_now_iso(),
                ),
            )
            self._conn.execute("COMMIT")
            return RollbackReceipt(target.epoch_id, superseded, fence_epoch, target.campaign_step, target.weights)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
