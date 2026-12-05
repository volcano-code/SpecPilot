import tempfile
import unittest
from pathlib import Path

from specpilot.trace import (
    check_prompt_overlap, generate_trace, load_trace, validate_trace, write_trace,
)


class TraceTests(unittest.TestCase):
    def test_schedule_reproducible_and_independent_of_completion(self):
        a = generate_trace("step", 12, 2, 17)
        self.assertEqual(a, generate_trace("step", 12, 2, 17))
        self.assertAlmostEqual(a[1]["arrival_s"] - a[0]["arrival_s"], .5)
        self.assertAlmostEqual(a[8]["arrival_s"] - a[7]["arrival_s"], 1 / 6)
        self.assertTrue(all(r["metadata"]["source"] == "fixture" for r in a))

    def test_burst_arrivals_preserved(self):
        a = generate_trace("burst", 9, 2)
        self.assertEqual([r["arrival_s"] for r in a], [0, 0, 0, 0, 2, 2, 2, 2, 4])

    def test_invalid_requests_fail_before_network(self):
        base = generate_trace(count=2)
        for field, value in [("arrival_s", float("nan")), ("max_tokens", True),
                             ("temperature", -1), ("prompt", "")]:
            row = {**base[0], field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_trace([row])
        with self.assertRaises(ValueError):
            validate_trace([base[0], base[0]])
        with self.assertRaises(ValueError):
            validate_trace(list(reversed(base)))

    def test_round_trip_and_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            train = generate_trace(count=2, split="train")
            test = [dict(row, request_id=f"test-{i}", split="test") for i, row in enumerate(train)]
            pa, pb = Path(tmp) / "train.jsonl", Path(tmp) / "test.jsonl"
            write_trace(pa, train)
            write_trace(pb, test)
            self.assertEqual(train, load_trace(pa))
            with self.assertRaisesRegex(ValueError, "leakage"):
                check_prompt_overlap([pa, pb])

    def test_import_sampling_does_not_silently_repeat(self):
        with self.assertRaisesRegex(ValueError, "repetition"):
            generate_trace(count=2, prompts=[{"prompt": "Only one"}])

    def test_non_finite_metadata_rejected(self):
        row = generate_trace(count=1)[0]
        row["metadata"]["bad"] = float("inf")
        with self.assertRaises(ValueError):
            validate_trace([row])


if __name__ == "__main__":
    unittest.main()

