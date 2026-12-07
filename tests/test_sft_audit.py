"""Protect evaluation against accidental score inflation."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from audit_saved_predictions import metrics, parse_fenced, risk_macro_f1


class AuditTests(unittest.TestCase):
    def test_only_complete_single_fence_is_removed(self):
        self.assertEqual(parse_fenced('```json\n{"behavior":"texting"}\n```'),
                         ({"behavior": "texting"}, "single_fence"))
        for raw in ('Explanation\n```json\n{}\n```', '```json\n{"a":\n```',
                    '{}\n{}', '```json\n{}\n```\n```json\n{}\n```', '[]'):
            self.assertEqual(parse_fenced(raw), (None, "invalid"))

    def test_plain_json_and_wrong_values_are_not_corrected(self):
        value, kind = parse_fenced('{"behavior":"wrong"}')
        self.assertEqual((value, kind), ({"behavior": "wrong"}, "plain_json"))

    def test_invalid_rows_remain_in_denominator(self):
        truth = dict(behavior="calling", driver_state="phone_use", risk_level="high",
                     scene="x", intent="x", reason="x", suggested_action="x",
                     tool_call=dict(name="alert_driver", arguments={}))
        result = metrics([dict(truth=truth), dict(truth=truth)], [truth, None])
        self.assertEqual(result["behavior_accuracy"], 0.5)
        self.assertEqual(result["task_success_rate"], 0.5)
        self.assertEqual(result["schema_valid_rate"], 0.5)

    def test_invalid_risk_counts_as_false_negative(self):
        self.assertAlmostEqual(risk_macro_f1(["medium", "high"], ["medium", "__invalid__"]), 0.5)


if __name__ == "__main__":
    unittest.main()
