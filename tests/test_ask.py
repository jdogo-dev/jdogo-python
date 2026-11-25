import unittest
from jdogo import ask, AskResult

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
        self.assertIn("Schema:", calls[0])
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
        self.assertIn("Schema:", prompts[0])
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

if __name__ == "__main__":
    unittest.main()
