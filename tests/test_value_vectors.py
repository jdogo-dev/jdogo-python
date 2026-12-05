"""Standalone values and JSON whitespace, shared with Java and TypeScript (value_vectors.json)."""
import json
import os
import unittest

from jdogo._doc import decode, write_inline

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # repository root
V = json.load(open(os.path.join(ROOT, "spec", "fixtures", "value_vectors.json"), encoding="utf-8"))


class ValueVectors(unittest.TestCase):
    def test_standalone_values(self):
        for c in V["standalone"]:
            with self.subTest(c["name"]):
                self.assertEqual(write_inline(c["value"], False, True), c["standalone"])
                self.assertEqual(decode(c["standalone"]), c["value"])

    def test_whitespace_decoding(self):
        for c in V["decode"]:
            with self.subTest(c["name"]):
                self.assertEqual(decode(c["text"]), c["expected"])


if __name__ == "__main__":
    unittest.main()
