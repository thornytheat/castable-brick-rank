"""Integration tests for HTTP router, lightweight localhost smoke test, and CLI."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from castable_brick_rank.cli import main as cli_main
from castable_brick_rank.http_api import RefractoryApiRouter, create_http_server
from castable_brick_rank.pipeline import RefractoryRankingPipeline
from castable_brick_rank.recipe_reconciler.service import generate_synthetic_campaign


class TestApiAndCli(unittest.TestCase):
    """Verify HTTP endpoints, conflict codes, localhost smoke, and CLI subcommands."""

    def setUp(self) -> None:
        self.pipeline = RefractoryRankingPipeline(":memory:")
        self.router = RefractoryApiRouter(self.pipeline)
        self.records = [c.to_dict() for c in generate_synthetic_campaign(8, seed=9820)]

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        status_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_epoch"], 0)

        status_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {route["path"] for route in body_r["routes"]}
        self.assertIn("/api/v1/refrac/commit", paths)
        self.assertIn("/api/v1/refrac/epochs", paths)
        self.assertIn("/api/v1/refrac/rollback", paths)
        self.assertIn("/api/v1/refrac/retract", paths)

    def test_commit_epochs_retract_and_rollback_workflow(self) -> None:
        payload_1 = json.dumps(
            {
                "batch_key": "api-batch-1",
                "window_cutoff_ts": 1740000000,
                "micro_batch_size": 2,
                "expected_epoch": 0,
                "records": self.records[:4],
            }
        ).encode("utf-8")
        st1, res1 = self.router.dispatch("POST", "/api/v1/refrac/commit", payload_1)
        self.assertEqual(st1, 200)
        self.assertEqual(res1["commit"]["epoch_id"], 1)

        payload_2 = json.dumps(
            {
                "batch_key": "api-batch-2",
                "window_cutoff_ts": 1740000000,
                "micro_batch_size": 2,
                "expected_epoch": 1,
                "records": self.records[4:],
            }
        ).encode("utf-8")
        st2, res2 = self.router.dispatch("POST", "/api/v1/refrac/commit", payload_2)
        self.assertEqual(st2, 200)
        self.assertEqual(res2["commit"]["epoch_id"], 2)

        st_ep, ep_body = self.router.dispatch("GET", "/api/v1/refrac/epochs?limit=10")
        self.assertEqual(st_ep, 200)
        self.assertEqual(ep_body["active_epoch"], 2)

        st_ret, ret_body = self.router.dispatch(
            "POST",
            "/api/v1/refrac/retract",
            json.dumps({"batch_key": "api-batch-2", "reason": "kiln_recheck"}).encode("utf-8"),
        )
        self.assertEqual(st_ret, 200)
        self.assertFalse(ret_body["retraction"]["already_retracted"])

        st_rb, rb_body = self.router.dispatch(
            "POST",
            "/api/v1/refrac/rollback",
            json.dumps({"target_epoch": 1, "reason": "revert_to_ep1"}).encode("utf-8"),
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_body["rollback"]["target_epoch"], 1)
        self.assertGreater(rb_body["rollback"]["new_fence_epoch"], 3)

    def test_commit_conflict_and_validation_errors(self) -> None:
        bad_st, _ = self.router.dispatch("POST", "/api/v1/refrac/commit", b"{}")
        self.assertEqual(bad_st, 400)

        conflict_payload = json.dumps(
            {
                "batch_key": "api-stale",
                "window_cutoff_ts": 1740000000,
                "expected_epoch": 99,
                "records": self.records[:2],
            }
        ).encode("utf-8")
        conflict_st, _ = self.router.dispatch("POST", "/api/v1/refrac/commit", conflict_payload)
        self.assertEqual(conflict_st, 409)

        not_found_st, _ = self.router.dispatch("GET", "/api/v1/refrac/unknown")
        self.assertEqual(not_found_st, 404)

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_and_fault_replay_json_output(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_json = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_json["parity_all_exact"])
        self.assertEqual(demo_json["max_fixed_grad_diff"], 0)

        buf_fr = io.StringIO()
        with redirect_stdout(buf_fr):
            rc_fr = cli_main(["fault-replay", "--items", "16"])
        self.assertEqual(rc_fr, 0)
        fr_json = json.loads(buf_fr.getvalue())
        self.assertTrue(fr_json["fault_replay"]["all_passed"])
        self.assertTrue(fr_json["memory_probe"]["linear_bound_ok"])

    def test_cli_bench_json_output(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "40", "--batches", "4"])
        self.assertEqual(rc, 0)
        bench_json = json.loads(buf.getvalue())
        self.assertEqual(bench_json["items"], 40)
        self.assertGreater(bench_json["throughput_items_per_sec"], 0.0)
        self.assertGreaterEqual(bench_json["p95_ms"], 0.0)
        self.assertGreater(bench_json["peak_memory_kb"], 0.0)


if __name__ == "__main__":
    unittest.main()
