"""Standard-library ThreadingHTTPServer API for refractory recipe ranking alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from castable_brick_rank.formula_rank_step.contracts import StaleEpochError
from castable_brick_rank.lining_req_batch.contracts import RecipeCandidate
from castable_brick_rank.pipeline import RefractoryRankingPipeline
from castable_brick_rank.refrac_ckpt_log.contracts import (
    EpochConflictError,
    IdempotencyConflictError,
    RetractedBatchError,
)

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active epoch check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP JSON endpoints"},
    {
        "method": "POST",
        "path": "/api/v1/refrac/commit",
        "summary": "Submit refractory candidate recipes for aligned micro-batch rank commit",
    },
    {
        "method": "GET",
        "path": "/api/v1/refrac/epochs",
        "summary": "List checkpoint epochs and quarantined spall holds",
    },
    {
        "method": "POST",
        "path": "/api/v1/refrac/rollback",
        "summary": "Roll back checkpoint state to a target epoch and fence stale accumulators",
    },
    {
        "method": "POST",
        "path": "/api/v1/refrac/retract",
        "summary": "Retract a committed furnace-zone batch with exact 10^11 subtraction",
    },
)


class RefractoryApiRouter:
    """Pure-Python request dispatcher testable without binding sockets."""

    def __init__(self, pipeline: RefractoryRankingPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path/body tuple and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                state = self._pipeline.get_active_state()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "castable_brick_rank",
                    "active_epoch": state["active_epoch"]["epoch_id"],
                    "fence_epoch": state["fence_epoch"],
                }

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(ROUTE_TABLE)}

            if verb == "GET" and path == "/api/v1/refrac/epochs":
                limit_raw = query.get("limit", ["25"])[0]
                limit = max(1, min(200, int(limit_raw)))
                return int(HTTPStatus.OK), self._pipeline.list_epochs(limit=limit)

            if verb == "POST" and path == "/api/v1/refrac/commit":
                payload = self._decode_json(body)
                return self._handle_commit(payload)

            if verb == "POST" and path == "/api/v1/refrac/rollback":
                payload = self._decode_json(body)
                if "target_epoch" not in payload:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "missing field: target_epoch"}
                target_epoch = int(payload["target_epoch"])
                reason = str(payload.get("reason", "api_rollback"))
                res = self._pipeline.rollback_to_epoch(target_epoch=target_epoch, reason=reason)
                return int(HTTPStatus.OK), res

            if verb == "POST" and path == "/api/v1/refrac/retract":
                payload = self._decode_json(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "missing field: batch_key"}
                reason = str(payload.get("reason", "api_retraction"))
                res = self._pipeline.retract_batch(batch_key=batch_key, reason=reason)
                return int(HTTPStatus.OK), res

            return int(HTTPStatus.NOT_FOUND), {"error": f"route not found: {verb} {path}"}
        except (ValueError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}
        except KeyError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc)}
        except RetractedBatchError as exc:
            return int(HTTPStatus.CONFLICT), {
                "error": str(exc),
                "error_code": RetractedBatchError.code,
                "batch_key": exc.batch_key,
            }
        except (EpochConflictError, IdempotencyConflictError, StaleEpochError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc)}

    def _decode_json(self, body: bytes) -> dict[str, Any]:
        """Parse UTF-8 JSON object from HTTP request payload."""
        if not body:
            return {}
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("request body must be a JSON object")
        return parsed

    def _handle_commit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate and execute POST /api/v1/refrac/commit."""
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            return int(HTTPStatus.BAD_REQUEST), {"error": "missing field: batch_key"}
        if "window_cutoff_ts" not in payload:
            return int(HTTPStatus.BAD_REQUEST), {"error": "missing field: window_cutoff_ts"}
        raw_records = payload.get("records")
        if not isinstance(raw_records, list):
            return int(HTTPStatus.BAD_REQUEST), {"error": "field 'records' must be a list"}

        candidates = [RecipeCandidate.from_dict(item) for item in raw_records]
        expected_raw = payload.get("expected_epoch")
        expected_epoch = int(expected_raw) if expected_raw is not None else None
        shard_epoch_raw = payload.get("shard_epoch_override")
        shard_epoch = int(shard_epoch_raw) if shard_epoch_raw is not None else None

        result = self._pipeline.commit_candidates(
            batch_key=batch_key,
            candidates=candidates,
            window_cutoff_ts=int(payload["window_cutoff_ts"]),
            micro_batch_size=int(payload.get("micro_batch_size", 4)),
            expected_epoch=expected_epoch,
            shard_epoch_override=shard_epoch,
        )
        return int(HTTPStatus.OK), result


def create_http_server(
    host: str,
    port: int,
    pipeline: RefractoryRankingPipeline,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer backed by RefractoryApiRouter."""
    router = RefractoryApiRouter(pipeline)

    class RefractoryRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, payload = router.dispatch("GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch("POST", self.path, raw_body)
            self._write_json(status, payload)

        def _write_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), RefractoryRequestHandler)
