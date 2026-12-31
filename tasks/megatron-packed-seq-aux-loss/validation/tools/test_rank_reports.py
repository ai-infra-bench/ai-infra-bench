"""CPU controls for untrusted rank observations, root broker isolation, and anti-forgery."""

import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from check_results import check_case, read_report
from fixtures import TOPK, fixture, generate_run_bundles
from prepare_inputs import write_private_and_worker_bundles
from reference import reference, reference_per_rank
from root_broker import recv_msg, send_msg, serve_broker


class RankReportTest(unittest.TestCase):
    def test_reader_rejects_non_objects_and_non_regular_files(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            report = directory / "report.json"
            report.write_text(json.dumps({"sample": 1}))
            self.assertEqual(read_report(report), {"sample": 1})
            alias = directory / "alias.json"
            alias.symlink_to(report)
            with self.assertRaisesRegex(AssertionError, "Invalid rank report"):
                read_report(alias)
            report.write_text("[]")
            with self.assertRaisesRegex(AssertionError, "expected a JSON object"):
                read_report(report)

    def test_empty_column_does_not_dilute_loss_or_gradients(self):
        lengths, _, hidden, weight = fixture("unpacked-masked")
        first, empty, last = hidden.split(lengths)
        self.assertEqual(len(empty), 0)
        actual = reference([first, empty, last], weight, TOPK)
        expected = reference([first, last], weight, TOPK)
        for observed, wanted in zip(actual, expected, strict=True):
            self.assertTrue(observed.equal(wanted))

    def test_router_gradient_cannot_broadcast_across_experts(self):
        _, _, hidden, weight = fixture("compact")
        report = {
            "ids": [[token] for token in range(1, len(hidden) + 1)],
            "output_shape": [len(hidden), 1, hidden.shape[-1]],
            "output_finite": True,
            "loss": 0.0,
            "input_grad": hidden[:, None, :].tolist(),
            "router_grad": weight[0].tolist(),
        }
        with self.assertRaisesRegex(AssertionError, "Invalid gradient shapes"):
            check_case("compact", [report])

    def test_worker_bundle_excludes_hidden_and_secrets(self):
        with tempfile.TemporaryDirectory() as scratch:
            priv = Path(scratch) / "private.json"
            work = Path(scratch) / "worker.json"
            write_private_and_worker_bundles(priv, work, ["compact", "padded"], deterministic_seed=42)
            self.assertEqual(priv.stat().st_mode & 0o777, 0o600)
            self.assertEqual(work.stat().st_mode & 0o777, 0o444)
            p_data = json.loads(priv.read_text(encoding="utf-8"))
            w_data = json.loads(work.read_text(encoding="utf-8"))
            for case in ("compact", "padded"):
                self.assertIn("hidden", p_data["cases"][case])
                self.assertNotIn("hidden", w_data["cases"][case])
                for forbidden in ("case_nonce", "hmac", "salt", "secret", "expected_loss", "expected_router_grad"):
                    self.assertNotIn(forbidden, w_data["cases"][case])
                    self.assertNotIn(forbidden, p_data["cases"][case])

    def test_forged_rank0_hoarding_report_is_rejected(self):
        """Reproduces R1 forgery: rank 0 carries full reference loss/grad, rank 1 carries zeros."""
        priv_bundle, _ = generate_run_bundles(["compact"], deterministic_seed=12345)
        spec = priv_bundle["cases"]["compact"]
        hidden = torch.tensor(spec["hidden"], dtype=torch.float32)
        weight = torch.tensor(spec["weight"], dtype=torch.float32)
        lengths = spec["lengths"]
        n_tok = len(hidden)
        half = n_tok // 2
        exp_loss, exp_in_grad, exp_r_grad = reference(list(hidden.split(lengths)), weight, TOPK)
        lr = float(spec["learning_rate"])
        updated = (weight.double() - lr * exp_r_grad).tolist()

        r0_ids = [[t] for t in range(1, half + 1)]
        r1_ids = [[t] for t in range(half + 1, n_tok + 1)]
        forged_r0 = {
            "case": "compact",
            "rank": 0,
            "world_size": 2,
            "ids": r0_ids,
            "output_shape": [len(r0_ids), 1, hidden.shape[-1]],
            "output_finite": True,
            "pre_step_router_weight": weight.tolist(),
            "loss": exp_loss.item(),
            "input_grad": exp_in_grad[:half, None, :].tolist(),
            "router_grad": exp_r_grad.tolist(),
            "updated_router": updated,
        }
        forged_r1 = {
            "case": "compact",
            "rank": 1,
            "world_size": 2,
            "ids": r1_ids,
            "output_shape": [len(r1_ids), 1, hidden.shape[-1]],
            "output_finite": True,
            "pre_step_router_weight": weight.tolist(),
            "loss": 0.0,
            "input_grad": exp_in_grad[half:, None, :].tolist(),
            "router_grad": torch.zeros_like(exp_r_grad).tolist(),
            "updated_router": updated,
        }
        with self.assertRaisesRegex(AssertionError, "non-authentic distributed loss/router_grad"):
            check_case("compact", [forged_r0, forged_r1], case_spec=spec)

    def test_valid_multi_rank_local_and_uniform_splits_pass(self):
        priv_bundle, _ = generate_run_bundles(["compact"], deterministic_seed=12345)
        spec = priv_bundle["cases"]["compact"]
        hidden = torch.tensor(spec["hidden"], dtype=torch.float32)
        weight = torch.tensor(spec["weight"], dtype=torch.float32)
        lengths = spec["lengths"]
        n_tok = len(hidden)
        half = n_tok // 2
        samples = list(hidden.split(lengths))
        exp_loss, exp_in_grad, exp_r_grad = reference(samples, weight, TOPK)
        lr = float(spec["learning_rate"])
        updated = (weight.double() - lr * exp_r_grad).tolist()

        r0_ids = [[t] for t in range(1, half + 1)]
        r1_ids = [[t] for t in range(half + 1, n_tok + 1)]
        per_rank = reference_per_rank(
            samples, weight, TOPK, [set(range(1, half + 1)), set(range(half + 1, n_tok + 1))]
        )
        # 1. Rank-local autograd split (oracle / per-sample-switch-loss semantics)
        local_reports = [
            {
                "case": "compact",
                "rank": idx,
                "world_size": 2,
                "ids": ids_r,
                "output_shape": [len(ids_r), 1, hidden.shape[-1]],
                "output_finite": True,
                "pre_step_router_weight": weight.tolist(),
                "loss": per_rank[idx][0],
                "input_grad": (exp_in_grad[:half] if idx == 0 else exp_in_grad[half:])[:, None, :].tolist(),
                "router_grad": per_rank[idx][1].tolist(),
                "updated_router": updated,
            }
            for idx, ids_r in enumerate((r0_ids, r1_ids))
        ]
        check_case("compact", local_reports, case_spec=spec)

        # 2. Uniform 1/world_size distributed shard
        uniform_reports = [
            {
                **local_reports[idx],
                "loss": exp_loss.item() / 2.0,
                "router_grad": (exp_r_grad / 2.0).tolist(),
            }
            for idx in range(2)
        ]
        check_case("compact", uniform_reports, case_spec=spec)

    def test_root_broker_delivers_rank_isolated_hidden_and_unlinks_socket(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            priv = root / "private.json"
            work = root / "worker.json"
            reports = root / "reports"
            sock_path = root / "broker.sock"
            write_private_and_worker_bundles(priv, work, ["compact"], deterministic_seed=99)
            p_data = json.loads(priv.read_text(encoding="utf-8"))
            spec = p_data["cases"]["compact"]
            hidden = torch.tensor(spec["hidden"], dtype=torch.float32)
            weight = torch.tensor(spec["weight"], dtype=torch.float32)
            n_tok = len(hidden)
            half = n_tok // 2
            samples = list(hidden.split(spec["lengths"]))
            exp_loss, exp_in_grad, exp_r_grad = reference(samples, weight, TOPK)
            per_rank = reference_per_rank(
                samples, weight, TOPK, [set(range(1, half + 1)), set(range(half + 1, n_tok + 1))]
            )
            lr = float(spec["learning_rate"])
            updated = (weight.double() - lr * exp_r_grad).tolist()

            import subprocess
            broker_err = []
            def _run_broker():
                try:
                    serve_broker(sock_path, priv, reports, 2, ["compact"], os.getuid(), os.getgid(), timeout_sec=15.0)
                except Exception as exc:
                    broker_err.append(exc)

            t = threading.Thread(target=_run_broker, daemon=True)
            t.start()
            while not sock_path.exists():
                if not t.is_alive():
                    break

            r0_ids = [[i] for i in range(1, half + 1)]
            r1_ids = [[i] for i in range(half + 1, n_tok + 1)]
            worker_script = (
                "import json, socket, sys\n"
                f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / 'tests')!r})\n"
                "from root_broker import recv_msg, send_msg\n"
                "rank, sock_p, ids_j, rep_j = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]), json.loads(sys.argv[4])\n"
                "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
                "s.connect(sock_p)\n"
                "send_msg(s, {'op': 'hello', 'rank': rank, 'world_size': 2})\n"
                "assert recv_msg(s)['op'] == 'hello_ok'\n"
                "send_msg(s, {'op': 'layout', 'case': 'compact', 'rank': rank, 'ids': ids_j})\n"
                "sl = recv_msg(s)\n"
                "expected_keys = sorted(str(row[0]) for row in ids_j)\n"
                "assert sorted(sl['tokens'].keys()) == expected_keys, (sorted(sl['tokens'].keys()), expected_keys)\n"
                "send_msg(s, {'op': 'report', 'case': 'compact', 'rank': rank, 'report': rep_j})\n"
                "assert recv_msg(s)['op'] == 'report_ok'\n"
                "s.close()\n"
            )
            reps = [
                {
                    "case": "compact",
                    "rank": idx,
                    "world_size": 2,
                    "ids": ids_r,
                    "output_shape": [len(ids_r), 1, hidden.shape[-1]],
                    "output_finite": True,
                    "pre_step_router_weight": weight.tolist(),
                    "loss": per_rank[idx][0],
                    "input_grad": (exp_in_grad[:half] if idx == 0 else exp_in_grad[half:])[:, None, :].tolist(),
                    "router_grad": per_rank[idx][1].tolist(),
                    "updated_router": updated,
                }
                for idx, ids_r in enumerate((r0_ids, r1_ids))
            ]
            p0 = subprocess.Popen([sys.executable, "-B", "-c", worker_script, "0", str(sock_path), json.dumps(r0_ids), json.dumps(reps[0])])
            p1 = subprocess.Popen([sys.executable, "-B", "-c", worker_script, "1", str(sock_path), json.dumps(r1_ids), json.dumps(reps[1])])
            self.assertEqual(p0.wait(timeout=15), 0)
            self.assertEqual(p1.wait(timeout=15), 0)
            t.join(timeout=5.0)
            self.assertFalse(broker_err, broker_err)
            # Socket must have been unlinked immediately after handshake.
            self.assertFalse(sock_path.exists())
            self.assertEqual((reports / "compact-0.json").stat().st_mode & 0o777, 0o600)
            self.assertEqual((reports / "compact-1.json").stat().st_mode & 0o777, 0o600)
            check_case(
                "compact",
                [read_report(reports / "compact-0.json"), read_report(reports / "compact-1.json")],
                case_spec=spec,
            )


if __name__ == "__main__":
    unittest.main()
