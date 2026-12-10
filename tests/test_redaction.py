import unittest

from pii_redaction.data import deduplicate_records
from pii_redaction.metrics import direct_redaction_metrics, span_metrics
from pii_redaction.redaction import parse_span_response, redact_spans


class RedactionTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "text": "Email ana@example.test today",
            "spans": [
                {
                    "text": "ana@example.test",
                    "category": "EMAIL",
                    "start": 6,
                    "end": 22,
                }
            ],
        }

    def test_json_spans_are_validated_and_removed_right_to_left(self):
        response = '[{"text":"ana@example.test","category":"EMAIL","start":6,"end":22}]'
        spans, error = parse_span_response(response)
        self.assertIsNone(error)
        self.assertEqual(span_metrics(self.record, spans)[0]["f1"], 1.0)
        self.assertEqual(redact_spans(self.record["text"], spans), "Email [EMAIL] today")

    def test_invalid_json_and_offsets_are_reported(self):
        spans, error = parse_span_response("not json")
        self.assertIsNotNone(error)
        self.assertEqual(spans, [])
        bad = [{"text": "wrong", "category": "EMAIL", "start": 6, "end": 22}]
        _, _, errors = span_metrics(self.record, bad)
        self.assertEqual(errors, ["span_0_text_offset_mismatch"])

    def test_duplicate_predicted_spans_count_as_false_positives(self):
        span = self.record["spans"][0]
        score, _, _ = span_metrics(self.record, [span, span])
        self.assertEqual(score["precision"], 0.5)
        self.assertEqual(score["recall"], 1.0)

    def test_direct_redaction_metrics_distinguish_leakage_and_over_redaction(self):
        metrics = direct_redaction_metrics(
            self.record, "Email [EMAIL] today"
        )
        self.assertEqual(metrics["redaction_char"]["recall"], 1.0)
        self.assertEqual(metrics["pii_span_leakage_rate"], 0.0)
        self.assertEqual(metrics["non_pii_character_preservation"], 1.0)
        over_redacted = direct_redaction_metrics(self.record, "[EMAIL]")
        self.assertGreater(over_redacted["redaction_char"]["precision"], 0.0)
        self.assertLess(over_redacted["redaction_char"]["precision"], 1.0)

    def test_duplicate_inputs_do_not_leak_across_splits(self):
        record = {
            "language": "en",
            "text": self.record["text"],
            "redacted_text": "Email [EMAIL] today",
            "spans": self.record["spans"],
        }
        duplicate_in_other_language = {**record, "language": "fr"}
        self.assertEqual(
            deduplicate_records([record, duplicate_in_other_language]), [record]
        )

    def test_conflicting_duplicate_annotations_fail_explicitly(self):
        first = {
            "language": "en",
            "text": self.record["text"],
            "redacted_text": "Email [EMAIL] today",
            "spans": self.record["spans"],
        }
        second = {**first, "redacted_text": "Email [REDACTED] today"}
        with self.assertRaisesRegex(ValueError, "conflicting redaction annotations"):
            deduplicate_records([first, second])


if __name__ == "__main__":
    unittest.main()

