"""Exact sums, and a rounded or out-of-range total never passes the check (same rules as jdogo-js 3.0.3).

The shared cases are in spec/fixtures/compute_vectors.json; these need values JSON cannot hold."""
import math
import unittest

from jdogo._compute import run_compute, verify_result


def rows(values):
    return [{"v": v} for v in values]


class ExactSums(unittest.TestCase):
    def test_not_finite_values_fail(self):
        for bad in (math.inf, -math.inf, math.nan):
            for agg in ("sum", "avg", "min", "max", "median"):
                res = run_compute(f"{agg}(v)", rows([1.0, bad]))
                self.assertFalse(res["ok"], f"{agg} with {bad}")
                self.assertIn("out of range", res["error"])
            self.assertTrue(verify_result("sum(v)", rows([1.0, bad]), 1.0).startswith("not checked: value out of range"))

    def test_big_python_ints_stay_exact(self):
        data = rows([2**64, 2**64, -1])
        res = run_compute("sum(v)", data)
        self.assertEqual(res["value"], 2**65 - 1)
        self.assertEqual(verify_result("sum(v)", data, res["value"]), "passed")
        self.assertTrue(verify_result("sum(v)", data, float(2**65)).startswith("mismatch"))

    def test_types_kept_when_a_number_holds_the_total(self):
        self.assertEqual(run_compute("sum(v)", rows([1, 2, 3]))["value"], 6)
        self.assertIsInstance(run_compute("sum(v)", rows([1, 2, 3]))["value"], int)
        self.assertEqual(run_compute("sum(v)", rows([1.5, 2.5]))["value"], 4.0)
        self.assertIsInstance(run_compute("sum(v)", rows([1.5, 2.5]))["value"], float)
        self.assertEqual(run_compute("sum(v)", rows([0.25, 0.5]))["value"], 0.75)
        self.assertEqual(run_compute("sum(v)", rows([]))["value"], 0)


if __name__ == "__main__":
    unittest.main()


class TestExactGroupBy(unittest.TestCase):
    def test_groups_rank_by_exact_totals(self):
        # the built-in sum() of floats is only compensated from Python 3.12; this failed on 3.9 to 3.11
        data = [{"team": "A", "v": 100000000000000}, {"team": "A", "v": 0.001},
                {"team": "A", "v": -100000000000000}, {"team": "B", "v": 0.0005}]
        self.assertEqual(run_compute("top group by team with sum(v)", data)["value"], "A")
        self.assertEqual(run_compute("bottom group by team with sum(v)", data)["value"], "B")
        self.assertEqual(run_compute("rank group by team with sum(v)", data)["value"], ["A", "B"])
        self.assertEqual(run_compute("top group by team with avg(v)", data)["value"], "B")
