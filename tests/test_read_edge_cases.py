"""The default reader (loads) on the shared edge cases (read_edge_cases.json): 1.x text, escapes, every document
kind, CRLF line endings and malformed input. Java, TypeScript, Go, Dart and Swift read them to the same values."""
import json
import os
import unittest

from jdogo import decode as loads

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "spec", "fixtures", "read_edge_cases.json")


def same_order(a, b):
    """Object keys in the same order, at every level (== on dicts ignores order)."""
    if isinstance(a, dict):
        return list(a) == list(b) and all(same_order(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return all(same_order(x, y) for x, y in zip(a, b))
    return True


class ReadEdgeCasesTest(unittest.TestCase):
    def test_shared_read_edge_cases(self):
        with open(FIXTURE, encoding="utf-8") as f:
            cases = json.load(f)["cases"]
        self.assertGreaterEqual(len(cases), 60)
        for c in cases:
            with self.subTest(c["name"]):
                if c.get("error"):
                    with self.assertRaises(ValueError):
                        loads(c["text"])
                else:
                    got = loads(c["text"])
                    self.assertEqual(c["expected"], got)
                    self.assertTrue(same_order(c["expected"], got), "key order")


if __name__ == "__main__":
    unittest.main()
