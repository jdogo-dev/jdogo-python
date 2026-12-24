import decimal
import json
import math
import os
import unittest
from jdogo._compute import run_compute, generate_schema_card, parse_compute_answer

class TestComputeConformance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.vectors_path = os.path.join(repo_root, "spec", "fixtures", "compute_vectors.json")
        with open(cls.vectors_path, "r", encoding="utf-8") as f:
            cls.vectors = json.load(f)

    def test_vectors_count(self):
        self.assertGreaterEqual(len(self.vectors), 60, "Must have at least 60 vectors")

    def test_all_compute_vectors(self):
        for v in self.vectors:
            name = v["name"]
            v_type = v["type"]
            with self.subTest(name=name, type=v_type):
                if v_type == "eval":
                    expr = v["expression"]
                    data = v["data"]
                    exp = v["expected"]
                    res = run_compute(expr, data, with_refs=bool(v.get("with_refs")))
                    self.assertEqual(res["ok"], exp["ok"], f"[{name}] ok mismatch on {expr}")
                    if exp["ok"]:
                        if "exact_value" in exp:
                            # the result must equal these decimal digits exactly (an int, a float or digits in a string)
                            got = res["value"]
                            got_dec = decimal.Decimal(got) if isinstance(got, (int, str)) else decimal.Decimal(repr(got))
                            self.assertEqual(got_dec, decimal.Decimal(exp["exact_value"]), f"[{name}] exact value on {expr}: got {got!r}")
                        elif exp["value"] is None:
                            self.assertIsNone(res["value"], f"[{name}] value mismatch on {expr}")
                        elif isinstance(exp["value"], (int, float)):
                            self.assertAlmostEqual(res["value"], exp["value"], places=5, msg=f"[{name}] value mismatch on {expr}")
                        else:
                            self.assertEqual(res["value"], exp["value"], f"[{name}] value mismatch on {expr}")
                        if "matched_rows" in exp:
                            self.assertEqual(res.get("matched_rows"), exp["matched_rows"], f"[{name}] matched_rows mismatch")
                        if "row_refs" in exp:
                            self.assertEqual(res.get("row_refs"), exp["row_refs"], f"[{name}] row_refs mismatch")
                        if "row_refs_capped" in exp:
                            self.assertEqual(res.get("row_refs_capped"), exp["row_refs_capped"], f"[{name}] row_refs_capped mismatch")
                    else:
                        self.assertIsNotNone(res["error"], f"[{name}] expected error on {expr}")
                        if exp.get("error_contains"):
                            self.assertIn(exp["error_contains"].lower(), res["error"].lower(), f"[{name}] error message mismatch")
                elif v_type == "check":
                    from jdogo._compute import verify_result
                    status = verify_result(v["expression"], v["data"], v["value"])
                    self.assertTrue(status.startswith(v["expected"]["check_status"]), f"[{name}] check gave {status!r}")
                elif v_type == "schema_card":
                    data = v["data"]
                    exp_card = v["expected_card"]
                    actual_card = generate_schema_card(data)
                    self.assertEqual(actual_card, exp_card, f"[{name}] Schema card must be byte-identical")
                elif v_type == "compute_question":
                    from jdogo._compute import _question_for_compute
                    self.assertEqual(_question_for_compute(v["question"]), v["expected_question"], f"[{name}] question cleanup")
                elif v_type == "parse_answer":
                    text = v["text"]
                    exp_expr = v["expected_expression"]
                    actual_expr = parse_compute_answer(text)
                    self.assertEqual(actual_expr, exp_expr, f"[{name}] Answer parsing mismatch on '{text}'")

    def test_instruction_matches_spec_fixture(self):
        """The routing instruction is byte-identical in every SDK: each checks its own constant against the spec."""
        from jdogo._compute import COMPUTE_ROUTING_INSTRUCTION
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "spec", "fixtures", "instruction_vectors.json")
        with open(path, encoding="utf-8") as f:
            cases = {c["constant"]: c["text"] for c in json.load(f)["cases"]}
        self.assertEqual(COMPUTE_ROUTING_INSTRUCTION, cases["COMPUTE_ROUTING_INSTRUCTION"])
        from jdogo._compute import COMPUTE_INSTRUCTION
        self.assertEqual(COMPUTE_INSTRUCTION, cases["COMPUTE_INSTRUCTION"])
        from jdogo.experimental.context import CONTEXT_MODEL_INSTRUCTION
        self.assertEqual(CONTEXT_MODEL_INSTRUCTION, cases["CONTEXT_MODEL_INSTRUCTION"])

    def test_is_need_rows(self):
        from jdogo._compute import is_need_rows
        self.assertTrue(is_need_rows("NEED_ROWS"))
        self.assertTrue(is_need_rows("NEED_ROWS."))
        self.assertTrue(is_need_rows("`NEED_ROWS`"))
        self.assertTrue(is_need_rows("The answer is NEED_ROWS for this dataset"))
        self.assertTrue(is_need_rows("need_rows"))
        self.assertFalse(is_need_rows("count where status = 'ACTIVE'"))
        self.assertFalse(is_need_rows(None))
        self.assertFalse(is_need_rows(""))

    def test_compute_limits(self):
        # 1. 10,000 character expression rejected quickly
        long_expr = "count where " + " and ".join(["active = true"] * 600)  # > 10,000 chars
        self.assertGreater(len(long_expr), 10000)
        res_long = run_compute(long_expr, [{"active": True}])
        self.assertFalse(res_long["ok"])
        self.assertEqual(res_long["error"], "Expression too long")

        # 2. Deeply nested expression rejected quickly
        deep_expr = "count where " + "(" * 33 + "active = true" + ")" * 33
        res_deep = run_compute(deep_expr, [{"active": True}])
        self.assertFalse(res_deep["ok"])
        self.assertEqual(res_deep["error"], "Expression nested too deeply")

        # 3. Dataset > 1,000,000 rows fails with clear error
        huge_data = [{"active": True}] * 1_000_001
        res_huge = run_compute("count", huge_data)
        self.assertFalse(res_huge["ok"])
        self.assertEqual(res_huge["error"], "Dataset exceeds maximum limit of 1,000,000 rows")

        # 4. A filtered aggregate over 1,000,000 rows finishes within a fixed time
        #    (about 3.5 s on a developer machine; the bound leaves room for slow CI runners)
        import time
        million_data = [{"active": True, "qty": i % 7} for i in range(1_000_000)]
        t0 = time.perf_counter()
        res_million = run_compute("sum(qty) where active = true", million_data)
        elapsed = time.perf_counter() - t0
        self.assertTrue(res_million["ok"])
        self.assertEqual(res_million["value"], sum(i % 7 for i in range(1_000_000)))
        self.assertLess(elapsed, 15.0, f"1M-row filtered sum took {elapsed:.1f}s")

if __name__ == "__main__":
    unittest.main()

