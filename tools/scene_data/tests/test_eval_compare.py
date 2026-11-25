"""eval_compare: final-round normalisation, mask score extraction and argument parsing."""
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

from tools.scene_data import eval_compare as ec


class EvalCompareTests(unittest.TestCase):
    def test_final_round_does_not_touch_original(self):
        packet = dict(repair_attempt=0, max_repairs=1, parent_decision={"decision": "revise"})
        out = ec.final_round(packet)
        self.assertEqual((out["repair_attempt"], out["parent_decision"]), (1, None))
        self.assertEqual(packet["repair_attempt"], 0)

    def test_mask_scores(self):
        root = Path(os.environ.get("SCENEGEN_ROOT", "/tmp"))
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            model = Path(tmp)
            (model / "review").mkdir()
            (model / "review" / "review.json").write_text(json.dumps(
                {"after": {"per_entity": {"a": {"iou": 0.8}, "b": {"iou": 0.4}, "c": {"coverage": 1}}}}))
            if not model.resolve().is_relative_to(root.resolve()):
                self.skipTest("temp dir outside SCENEGEN_ROOT")
            s = ec.mask_scores(model)
            self.assertEqual(s["per_entity"], {"a": 0.8, "b": 0.4})
            self.assertAlmostEqual(s["mean_iou"], 0.6)
            self.assertEqual(s["min_iou"], 0.4)

    def test_evaluate_stops_after_permanent_request_error(self):
        model = Path("/debug/model")
        error = dict(decision="error", status_code=400)
        with patch.object(ec, "inside", return_value=model), patch.object(ec, "reference"), \
                patch.object(ec, "review_once", return_value=error) as review:
            result = ec.evaluate(model, Path("/debug/out"), SimpleNamespace(repeats=3))
        self.assertEqual(review.call_count, 1)
        self.assertEqual(result["valid_reviews"], 0)
        self.assertIsNone(result["accept_rate"])

    def test_parse_cases(self):
        cases = ec.parse_cases(["--case=suv", "manual=/a", "auto=/b", "--case=bmx", "auto=/c"])
        self.assertEqual(list(cases), ["suv", "bmx"])
        self.assertEqual(cases["suv"]["auto"], Path("/b"))
        with self.assertRaises(ValueError):
            ec.parse_cases(["manual=/a"])


if __name__ == "__main__":
    unittest.main()
