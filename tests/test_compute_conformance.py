import json
import math
import os
import unittest
from jdogo.compute import run_compute, generate_schema_card, parse_compute_answer

class TestComputeConformance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        cls.vectors_path = os.path.join(repo_root, "compute_vectors.json")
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
                    res = run_compute(expr, data)
                    self.assertEqual(res["ok"], exp["ok"], f"[{name}] ok mismatch on {expr}")
                    if exp["ok"]:
                        if exp["value"] is None:
                            self.assertIsNone(res["value"], f"[{name}] value mismatch on {expr}")
                        else:
                            self.assertAlmostEqual(res["value"], exp["value"], places=5, msg=f"[{name}] value mismatch on {expr}")
                    else:
                        self.assertIsNotNone(res["error"], f"[{name}] expected error on {expr}")
                        if exp.get("error_contains"):
                            self.assertIn(exp["error_contains"].lower(), res["error"].lower(), f"[{name}] error message mismatch")
                elif v_type == "schema_card":
                    data = v["data"]
                    exp_card = v["expected_card"]
                    actual_card = generate_schema_card(data)
                    self.assertEqual(actual_card, exp_card, f"[{name}] Schema card must be byte-identical")
                elif v_type == "parse_answer":
                    text = v["text"]
                    exp_expr = v["expected_expression"]
                    actual_expr = parse_compute_answer(text)
                    self.assertEqual(actual_expr, exp_expr, f"[{name}] Answer parsing mismatch on '{text}'")

if __name__ == "__main__":
    unittest.main()
