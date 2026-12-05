import json
import unittest
from types import SimpleNamespace as NS

import jdogo
from jdogo.experimental import providers as pv

ROWS = [{"id": i, "sku": f"SKU-{i}", "status": "open"} for i in range(1, 6)]


def search(status):
    return [r for r in ROWS if r["status"] == status]


def broken():
    raise RuntimeError("db down")


class OpenAI(unittest.TestCase):
    def test_sdk_objects(self):
        msg = NS(tool_calls=[NS(id="call_1", function=NS(name="search", arguments='{"status":"open"}'))])
        out = pv.run_openai_tool_calls(msg, {"search": search})
        self.assertEqual(out[0]["role"], "tool")
        self.assertEqual(out[0]["tool_call_id"], "call_1")
        self.assertEqual(jdogo.decode(out[0]["content"]), ROWS)
        self.assertLess(len(out[0]["content"]), len(json.dumps(ROWS)))

    def test_dicts_and_errors(self):
        msg = {"tool_calls": [{"id": "a", "function": {"name": "broken", "arguments": "{}"}},
                              {"id": "b", "function": {"name": "nope", "arguments": "{}"}}]}
        out = pv.run_openai_tool_calls(msg, {"broken": broken})
        self.assertIn("db down", out[0]["content"])
        self.assertIn("No tool named", out[1]["content"])
        self.assertEqual(pv.run_openai_tool_calls({"content": "hi"}, {}), [])


class Anthropic(unittest.TestCase):
    def test_tool_use_blocks(self):
        content = [NS(type="text", text="Let me look."),
                   NS(type="tool_use", id="toolu_1", name="search", input={"status": "open"}),
                   {"type": "tool_use", "id": "toolu_2", "name": "broken", "input": {}}]
        msg = pv.run_anthropic_tool_uses(content, {"search": search, "broken": broken})
        self.assertEqual(msg["role"], "user")
        ok, bad = msg["content"]
        self.assertEqual(ok["type"], "tool_result")
        self.assertEqual(ok["tool_use_id"], "toolu_1")
        self.assertEqual(jdogo.decode(ok["content"]), ROWS)
        self.assertNotIn("is_error", ok)
        self.assertTrue(bad["is_error"])

    def test_small_values_stay_short(self):
        self.assertEqual(pv.compact_result("plain text"), "plain text")
        self.assertLessEqual(len(pv.compact_result({"ok": True})), len('{"ok":true}'))


if __name__ == "__main__":
    unittest.main()
