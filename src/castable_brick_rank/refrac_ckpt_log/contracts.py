"""Contracts and error types for SQLite WAL refractory checkpoint ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class EpochConflictError(RuntimeError):
    """Raised on optimistic concurrency mismatch against the active epoch."""

    def __init__(self, expected_epoch: int, active_epoch: int) -> None:
        self.expected_epoch = expected_epoch
        self.active_epoch = active_epoch
        super().__init__(f"optimistic epoch conflict: expected {expected_epoch}, active is {active_epoch}")


class IdempotencyConflictError(RuntimeError):
    """Raised when an existing batch_key is replayed with a different payload digest."""

    def __init__(self, batch_key: str, existing_digest: str, incoming_digest: str) -> None:
        self.batch_key = batch_key
        self.existing_digest = existing_digest
        self.incoming_digest = incoming_digest
        super().__init__(f"idempotency conflict for batch_key={batch_key}: {incoming_digest} != {existing_digest}")


class RetractedBatchError(IdempotencyConflictError):
    """Raised when a batch_key whose commit was retracted is reused for upload.

    Retraction is a permanent tombstone in the ledger: a distorted or otherwise
    withdrawn batch must never re-enter fine ranking under its original key.
    Corrected data has to be submitted under a fresh ``batch_key``.

    It is a specialization of :class:`IdempotencyConflictError` so callers that
    only handle idempotency/conflict failures still catch it, while the HTTP
    layer can emit a stable ``retracted_batch_key`` error code.
    """

    code = "retracted_batch_key"

    def __init__(self, batch_key: str, reason: str = "batch_retracted") -> None:
        self.batch_key = batch_key
        self.reason = reason
        # The digest is not the conflict cause here, so bypass
        # IdempotencyConflictError.__init__ and initialize RuntimeError directly.
        RuntimeError.__init__(
            self,
            f"batch_key={batch_key!r} was already retracted ({reason}); "
            "re-upload under the same batch_key is rejected, please use a new batch_key",
        )


@dataclass(frozen=True)
class EpochCheckpoint:
    """Persisted refractory ranking epoch state in refrac_epochs."""

    epoch_id: int
    parent_epoch: int | None
    campaign_step: int
    weights: tuple[float, float, float, float]
    fixed_weight_sum: int
    fixed_score_sum: int
    fixed_grad_sums: tuple[int, int, int, int]
    status: str
    note: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize checkpoint row into JSON-compatible fields."""
        data = asdict(self)
        data["weights"] = list(self.weights)
        data["fixed_grad_sums"] = list(self.fixed_grad_sums)
        return data


@dataclass(frozen=True)
class CommitLogReceipt:
    """Result of committing or deduplicating a micro-batch ranking update."""

    batch_key: str
    epoch_id: int
    campaign_step: int
    duplicate: bool
    weights: tuple[float, float, float, float]
    items_committed: int
    holds_recorded: int
    payload_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize commit receipt."""
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class RetractionReceipt:
    """Result of retracting a late or corrupted furnace-zone shard commit."""

    batch_key: str
    already_retracted: bool
    prev_epoch: int
    new_epoch: int
    retracted_items: int
    remaining_fixed_score_sum: int
    remaining_fixed_grad_sums: tuple[int, int, int, int]
    rebuilt_weights: tuple[float, float, float, float] = ()
    rebuilt_campaign_step: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize retraction receipt."""
        data = asdict(self)
        data["remaining_fixed_grad_sums"] = list(self.remaining_fixed_grad_sums)
        data["rebuilt_weights"] = list(self.rebuilt_weights)
        return data


@dataclass(frozen=True)
class RollbackReceipt:
    """Result of rolling back to a prior epoch and minting a fresh fencing epoch."""

    target_epoch: int
    superseded_epochs: tuple[int, ...]
    new_fence_epoch: int
    restored_campaign_step: int
    restored_weights: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize rollback receipt."""
        data = asdict(self)
        data["superseded_epochs"] = list(self.superseded_epochs)
        data["restored_weights"] = list(self.restored_weights)
        return data
