import unittest
from jdogo import ask, AskResult

from jdogo.compute import format_routing_prompt

SAMPLE_DATA = [
    {"dept": "Engineering", "salary": 150000, "active": True},
    {"dept": "Engineering", "salary": 90000, "active": True},
    {"dept": "Legal", "salary": 180000, "active": False},
    {"dept": "Sales", "salary": 120000, "active": True},
]

class TestAsk(unittest.TestCase):

    def test_ask_compute_route(self):
        calls = []
        def mock_llm(prompt):
            calls.append(prompt)
            return {
                "content": "count where dept = \"Engineering\"",
                "tokens": {"prompt_tokens": 120, "completion_tokens": 8, "total_tokens": 128}
            }

        res = ask("How many engineers?", SAMPLE_DATA, mock_llm)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], format_routing_prompt("How many engineers?", SAMPLE_DATA))
        self.assertEqual(res.route, "compute")
        self.assertEqual(res.answer, 2.0)
        self.assertFalse(res.fallback_used)
        self.assertEqual(res.expression, 'count where dept = "Engineering"')
        self.assertIsNotNone(res.tokens)
        self.assertEqual(res.tokens["total_tokens"], 128)

    def test_ask_need_rows_route(self):
        prompts = []
        def mock_llm(prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                return {"content": "NEED_ROWS", "tokens": {"prompt_tokens": 100, "total_tokens": 102}}
            return {"content": "Engineering has 2 active members.", "tokens": {"prompt_tokens": 500, "total_tokens": 520}}

        res = ask("Which department has the most active users?", SAMPLE_DATA, mock_llm)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[0], format_routing_prompt("Which department has the most active users?", SAMPLE_DATA))
        self.assertIn("Data (4 rows):", prompts[1])
        self.assertEqual(res.route, "rows")
        self.assertEqual(res.answer, "Engineering has 2 active members.")
        self.assertTrue(res.fallback_used)
        self.assertEqual(res.fallback_reason, "need_rows")
        self.assertEqual(res.tokens["total_tokens"], 622)

    def test_ask_unparseable_falls_back(self):
        prompts = []
        def mock_llm(prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                # Prose that strict parser rejects
                return "We need to count the rows."
            return "Total is 4."

        res = ask("Count users", SAMPLE_DATA, mock_llm)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(res.route, "rows")
        self.assertTrue(res.fallback_used)
        self.assertEqual(res.fallback_reason, "unparseable")
        self.assertEqual(res.answer, "Total is 4.")

    def test_ask_execution_error_falls_back(self):
        prompts = []
        def mock_llm(prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                # Column does not exist
                return 'count where nonexistent = "foo"'
            return "Fallback answer 42"

        res = ask("Count unknown", SAMPLE_DATA, mock_llm)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(res.route, "rows")
        self.assertTrue(res.fallback_used)
        self.assertEqual(res.fallback_reason, "execution_error")
        self.assertEqual(res.answer, "Fallback answer 42")

    def test_ask_fallback_disabled(self):
        prompts = []
        def mock_llm(prompt):
            prompts.append(prompt)
            return "NEED_ROWS"

        res = ask("Need rows question", SAMPLE_DATA, mock_llm, fallback_enabled=False)
        self.assertEqual(len(prompts), 1)
        self.assertIsNone(res.answer)
        self.assertFalse(res.fallback_used)
        self.assertEqual(res.fallback_reason, "need_rows")

    def test_ask_group_by_falls_back_by_default(self):
        prompts = []
        def mock_llm(prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                return "group by dept with count"
            return "Engineering has 2 members."

        res = ask("Which department has the most users?", SAMPLE_DATA, mock_llm)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(res.route, "rows")
        self.assertTrue(res.fallback_used)
        self.assertEqual(res.fallback_reason, "group_by_disabled")
        self.assertEqual(res.answer, "Engineering has 2 members.")

    def test_ask_extended_forms_fall_back_by_default(self):
        # Ranked groups, group filters, ratio, percent and median are not validated live yet: off unless allowed.
        for reply in ["rank group by dept with count", "bottom 2 group by dept with sum(salary)",
                      "group by dept with count having > 1", "percent(count where active = true)",
                      "ratio(count where active = true, count)", "median(salary)"]:
            with self.subTest(reply=reply):
                calls = []

                def mock_llm(prompt, reply=reply):
                    calls.append(prompt)
                    return reply if len(calls) == 1 else "answer from rows"

                res = ask("question", SAMPLE_DATA, mock_llm)
                self.assertEqual(res.route, "rows")
                self.assertEqual(res.fallback_reason, "group_by_disabled")
                allowed = ask("question", SAMPLE_DATA, lambda prompt, reply=reply: reply, allow_group_by=True)
                self.assertEqual(allowed.route, "compute", reply)

    def test_ask_group_by_runs_when_allowed(self):
        prompts = []
        def mock_llm(prompt):
            prompts.append(prompt)
            return "group by dept with count"

        res = ask("Which department has the most users?", SAMPLE_DATA, mock_llm, allow_group_by=True)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(res.route, "compute")
        self.assertFalse(res.fallback_used)
        self.assertIsNone(res.fallback_reason)
        self.assertEqual(res.answer, "Engineering")

    def test_ask_prompt_byte_identical_to_stored_e8_item(self):
        import json, os
        items_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "review", "routing", "items_e8.json")
        if not os.path.exists(items_path):
            self.skipTest("items_e8.json not found")
        with open(items_path, "r", encoding="utf-8") as f:
            items = json.load(f)["test_cases"]
        
        # Test across first 5 items (including calcs and different datasets)
        for it in items[:5]:
            sent_prompts = []
            def mock_llm(p):
                sent_prompts.append(p)
                return "NEED_ROWS"
            ask(it["question"], it["data"], mock_llm, fallback_enabled=False)
            self.assertEqual(sent_prompts[0], format_routing_prompt(it["question"], it["data"]), f"Byte mismatch on {it['id']}")

    def test_ask_grounded_compute_row_refs_and_check(self):
        data_with_ids = [
            {"id": "USR-101", "dept": "Engineering", "salary": 150000, "active": True},
            {"id": "USR-102", "dept": "Engineering", "salary": 90000, "active": True},
            {"id": "USR-103", "dept": "Legal", "salary": 180000, "active": False},
            {"id": "USR-104", "dept": "Sales", "salary": 120000, "active": True},
        ]
        res = ask("How many engineers?", data_with_ids, lambda p: 'count where dept = "Engineering"')
        self.assertEqual(res.route, "compute")
        self.assertEqual(res.answer, 2.0)
        self.assertEqual(res.matched_rows, 2)
        self.assertEqual(res.row_refs, ["USR-101", "USR-102"])
        self.assertEqual(res.check, "passed")

        # Fallback index when no id column exists
        data_no_ids = [
            {"dept": "Engineering", "salary": 150000},
            {"dept": "Legal", "salary": 180000},
            {"dept": "Engineering", "salary": 90000},
        ]
        res2 = ask("How many engineers?", data_no_ids, lambda p: 'count where dept = "Engineering"')
        self.assertEqual(res2.route, "compute")
        self.assertEqual(res2.answer, 2.0)
        self.assertEqual(res2.matched_rows, 2)
        self.assertEqual(res2.row_refs, [0, 2])
        self.assertEqual(res2.check, "passed")

if __name__ == "__main__":
    unittest.main()
