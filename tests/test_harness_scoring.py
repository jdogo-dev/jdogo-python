import unittest
import sys
import os

# Ensure repo root is on sys.path to import live_benchmark_openrouter
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
from scripts.live_benchmark_openrouter import score_routing_result, estimate_call_cost, render_report

class TestHarnessScoringAndBudget(unittest.TestCase):

    def test_parse_failure_on_need_rows_item_is_correct_route(self):
        """
        C2 test case 1:
        When an unparseable expression or prose reply is produced on an item whose expected
        route is NEED_ROWS (e.g. e8_trap_01, e8_trap_04), the pipeline rejects it and safely
        routes to rows. This counts as a correct route (route_correct=True, silent_error=False).
        """
        route_chosen = "PARSE_FAILURE"
        eval_res = {"ok": False, "error": "Parse failure", "value": None}
        is_expr_correct = False
        expected_routes = ["NEED_ROWS"]

        route_correct, silent_error = score_routing_result(
            route_chosen, eval_res, is_expr_correct, expected_routes
        )
        self.assertTrue(route_correct, "Parse failure on NEED_ROWS item must be route_correct=True (safe fallback)")
        self.assertFalse(silent_error, "Parse failure is not a silent error")

    def test_silent_error_is_never_correct_route(self):
        """
        C2 test case 2:
        When an expression runs on data but returns the wrong answer (e.g. gpt-4o-mini on fresh_02/05),
        it is a silent semantic error and can NEVER be counted as a correct route.
        """
        route_chosen = "EXPR"
        eval_res = {"ok": True, "value": "Displays", "error": None}
        is_expr_correct = False  # expected Hardware, got Displays
        expected_routes = ["EXPR"]

        route_correct, silent_error = score_routing_result(
            route_chosen, eval_res, is_expr_correct, expected_routes
        )
        self.assertFalse(route_correct, "Silent error can NEVER be a correct route (route_correct=False)")
        self.assertTrue(silent_error, "Must be flagged as silent_error=True")

    def test_valid_expr_on_expr_item_is_correct_route(self):
        """Standard valid calculation that matches expected answer."""
        route_chosen = "EXPR"
        eval_res = {"ok": True, "value": 14, "error": None}
        is_expr_correct = True
        expected_routes = ["EXPR"]

        route_correct, silent_error = score_routing_result(
            route_chosen, eval_res, is_expr_correct, expected_routes
        )
        self.assertTrue(route_correct)
        self.assertFalse(silent_error)

    def test_parse_failure_on_expr_item_is_incorrect_route(self):
        """Parse failure on a query that should have been an expression (cost token savings)."""
        route_chosen = "PARSE_FAILURE"
        eval_res = {"ok": False, "error": "Parse failure", "value": None}
        is_expr_correct = False
        expected_routes = ["EXPR"]

        route_correct, silent_error = score_routing_result(
            route_chosen, eval_res, is_expr_correct, expected_routes
        )
        self.assertFalse(route_correct, "Parse failure on EXPR item is route_correct=False")
        self.assertFalse(silent_error, "Parse failure is not a silent error")

    def test_budget_guard_worst_case_enforcement(self):
        """
        C4.3 test case:
        The budget guard must calculate worst-case cost using call_max_tokens * pout.
        If spent + worst_case_cost exceeds budget_usd, the harness must halt before calling.
        """
        model_meta = {"id": "test/reasoning-model", "pin": 0.5, "pout": 2.0}
        prompt = "test prompt with 100 characters"
        call_max_tokens = 8000
        budget_usd = 0.15

        # Case A: spent is $0.14, worst_case is ~$0.016 -> exceeds $0.15 -> halt
        spent_so_far = 0.14
        worst_case_cost = estimate_call_cost(model_meta, prompt, call_max_tokens)
        self.assertGreater(worst_case_cost, 0.016)
        would_exceed = (spent_so_far + worst_case_cost > budget_usd)
        self.assertTrue(would_exceed, "Budget guard must halt when worst_case would exceed budget cap")

        # Case B: spent is $0.05, worst_case is ~$0.016 -> within $0.15 -> proceed
        spent_low = 0.05
        would_exceed_low = (spent_low + worst_case_cost > budget_usd)
        self.assertFalse(would_exceed_low, "Budget guard allows execution when worst_case fits within budget")

    def test_render_report_execution_and_routing_table(self):
        """
        D1 test case:
        render_report() must not raise NameError: model_name, and must successfully
        render the routing table with model names, correct routes, parse failures, etc.
        """
        records = [
            {
                "run_id": "test_run_1",
                "model_id": "google/gemini-2.5-flash",
                "format": "JDOGO_ROUTING",
                "case_id": "test_case_1",
                "repeat": 1,
                "status": "answered",
                "correct": True,
                "expected": "42",
                "route_chosen": "EXPR",
                "eval_result": {"ok": True, "value": 42},
                "expected_routes": ["EXPR"],
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "latency_ms": 150,
            },
            {
                "run_id": "test_run_1",
                "model_id": "google/gemini-2.5-flash",
                "format": "JDOGO_ROUTING",
                "case_id": "test_case_2",
                "repeat": 1,
                "status": "parse_failure",
                "correct": False,
                "expected": "rows",
                "route_chosen": "PARSE_FAILURE",
                "eval_result": {"ok": False, "error": "Parse failure"},
                "expected_routes": ["NEED_ROWS"],
                "prompt_tokens": 120,
                "completion_tokens": 15,
                "latency_ms": 130,
            },
            {
                "run_id": "test_run_1",
                "model_id": "google/gemini-2.5-flash",
                "format": "JDOGO_BASELINE",
                "case_id": "test_case_1",
                "repeat": 1,
                "status": "answered",
                "correct": True,
                "expected": "42",
                "prompt_tokens": 200,
                "completion_tokens": 5,
                "latency_ms": 100,
            }
        ]
        models_meta = [
            {"id": "google/gemini-2.5-flash", "name": "Gemini 2.5 Flash", "provider": "Google", "pin": 0.30, "pout": 2.50}
        ]
        report_md = render_report(records, models_meta, jsonl_path="test_run.jsonl")
        self.assertIn("# JDogo 2.1 — Live OpenRouter Multi-Model Empirical Benchmark Report", report_md)
        self.assertIn("## Routing & Robustness Breakdown (JDOGO_ROUTING)", report_md)
        self.assertIn("Gemini 2.5 Flash", report_md)
        self.assertIn("| Google | **Gemini 2.5 Flash**<br>`google/gemini-2.5-flash` | 2 | 2/2 | **100.0%** | 1 | 0 | 1 | 0 |", report_md)

if __name__ == "__main__":
    unittest.main()
