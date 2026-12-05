import json
import os
import unittest

import jdogo
from jdogo._optimizer import optimize, OptimizeResult, approx_tokens, count_tokens, get_bpe_encoding

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
MEASURED = get_bpe_encoding("gpt-4o") is not None


class TestOptimizerReceipt(unittest.TestCase):

    def test_receipt_fields(self):
        data = [{"id": i, "name": f"item_{i}"} for i in range(20)]
        res = optimize(data)
        self.assertIsInstance(res, OptimizeResult)
        text, receipt = res
        self.assertEqual(set(receipt), {"chosen", "reason", "tokenizer", "candidates", "instructionTokens",
                                        "savedTokens", "savedPercent", "fallback", "encodeMs", "rejected"})
        self.assertEqual(receipt["chosen"], "jdogo")
        self.assertEqual(receipt["reason"], "fewest tokens")
        self.assertEqual([c["format"] for c in receipt["candidates"]], ["jdogo", "json"])
        jd, js = (c["tokens"] for c in receipt["candidates"])
        self.assertEqual(receipt["savedTokens"], js - jd - receipt["instructionTokens"])
        self.assertGreater(receipt["instructionTokens"], 0)
        self.assertIsNone(receipt["fallback"])
        self.assertEqual(jdogo.decode(text), data)

    def test_saving_is_net_of_the_instruction(self):
        # JDogo text is smaller, but not by enough to pay for the instruction.
        text, r = optimize([{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}])
        self.assertEqual(r["chosen"], "json")
        self.assertEqual(r["reason"], "instruction costs more than it saves")
        self.assertEqual(json.loads(text), [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}])

    def test_uneven_rows_never_lose_columns(self):
        data = [{"a": 1}, {"b": 2, "c": 3}, {"a": 4, "d": [1]}] * 4
        text, r = optimize(data)
        self.assertEqual(jdogo.decode(text), data)
        self.assertNotIn("toon", [c["format"] for c in r["candidates"]])

    def test_one_item_is_measured_not_assumed_tiny(self):
        # One item, but it holds a table: JDogo wins on the measurement.
        data = [{"rows": [{"id": i, "status": "ACTIVE", "zone": "eu-west-1"} for i in range(30)]}]
        text, r = optimize(data)
        self.assertEqual(r["chosen"], "jdogo")
        self.assertEqual(jdogo.decode(text), data)

    def test_value_that_jdogo_cannot_represent_falls_back(self):
        with self.assertRaises(ValueError):
            optimize(float("nan"))

    def test_modes(self):
        rows = [{"id": i, "city": "Berlin"} for i in range(30)]
        self.assertEqual(optimize(rows, mode="typed").receipt["candidates"][0]["format"], "jdogo-typed")
        self.assertEqual(jdogo.decode(optimize(rows, mode="readable").text), rows)
        with self.assertRaises(ValueError):
            optimize(rows, mode="v1")

    def test_tokenizer_label(self):
        label = optimize([1, 2, 3]).receipt["tokenizer"]
        self.assertEqual(label, "o200k_base (measured)" if MEASURED else "estimated (within about 15%)")
        if MEASURED:
            self.assertEqual(optimize([1], model_name="gpt-4").receipt["tokenizer"], "cl100k_base (measured)")
            self.assertEqual(optimize([1], model_name="gpt-4.1").receipt["tokenizer"], "o200k_base (measured)")

    def test_estimate_is_close_to_o200k(self):
        if not MEASURED:
            self.skipTest("tiktoken not installed")
        rows = [{"id": 1000 + i, "name": f"Person {i}", "email": f"p{i}@example.com", "ok": i % 2 == 0} for i in range(40)]
        for text in (json.dumps(rows, separators=(",", ":")), jdogo.encode(rows)):
            real = count_tokens(text)
            self.assertLess(abs(approx_tokens(text) - real), 0.2 * real, text[:40])

    def test_shared_vectors(self):
        with open(os.path.join(ROOT, "spec", "fixtures", "optimizer_receipt_vectors.json"), encoding="utf-8") as f:
            cases = json.load(f)["cases"]
        for case in cases:
            with self.subTest(case["name"]):
                res = optimize(case["data"])
                self.assertEqual(jdogo.decode(res.text), case["data"])
                if MEASURED or not case["near_line"]:
                    self.assertEqual(res.receipt["chosen"], case["expected_chosen"])
                    self.assertEqual(res.receipt["reason"], case["expected_reason"])
                if MEASURED:
                    t = case["tokens_o200k"]
                    self.assertEqual([c["tokens"] for c in res.receipt["candidates"]], [t["jdogo"], t["json"]])
                    self.assertEqual(res.receipt["instructionTokens"], t["instruction"])


if __name__ == "__main__":
    unittest.main()


class TestReceiptRejectedAndBudget(unittest.TestCase):
    """3.0: the receipt says which formats were not offered and why, and reports a token budget, as Java does."""

    ROWS = [{"id": i, "city": "Berlin"} for i in range(30)]

    def test_rejected_is_always_present(self):
        r = optimize(self.ROWS).receipt
        self.assertEqual(r["rejected"], [])
        self.assertNotIn("budgetTokens", r)
        self.assertNotIn("overBudget", r)

    def test_encode_error_is_rejected(self):
        import jdogo._doc as doc
        original = doc.encode
        def boom(*a, **k):
            raise ValueError("boom")
        doc.encode = boom
        try:
            res = optimize(self.ROWS)
        finally:
            doc.encode = original
        self.assertEqual(res.receipt["rejected"], [{"format": "jdogo", "reason": "encode error"}])
        self.assertEqual((res.receipt["chosen"], res.receipt["fallback"]), ("json", "json"))

    def test_text_that_does_not_round_trip_is_rejected(self):
        import jdogo._doc as doc
        original = doc.encode
        doc.encode = lambda *a, **k: "[]"
        try:
            res = optimize(self.ROWS)
        finally:
            doc.encode = original
        self.assertEqual(res.receipt["rejected"], [{"format": "jdogo", "reason": "does not round-trip"}])
        self.assertEqual(json.loads(res.text), self.ROWS)

    def test_token_budget(self):
        over = optimize(self.ROWS, token_budget=10).receipt
        self.assertEqual((over["budgetTokens"], over["overBudget"]), (10, True))
        within = optimize(self.ROWS, token_budget=100_000).receipt
        self.assertFalse(within["overBudget"])
        self.assertEqual(optimize(self.ROWS, token_budget=10).text, optimize(self.ROWS).text)  # the choice is the same
        for bad in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                optimize(self.ROWS, token_budget=bad)
