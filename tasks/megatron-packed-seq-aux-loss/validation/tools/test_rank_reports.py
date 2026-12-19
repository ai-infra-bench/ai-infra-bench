"""CPU controls for validation of untrusted rank observations."""

import json
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from check_results import check_case, read_report
from fixtures import TOPK, fixture
from reference import reference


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


if __name__ == "__main__":
    unittest.main()
