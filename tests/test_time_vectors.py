"""Spec 2.2 time columns, shared with Java and TypeScript (time_vectors.json)."""
import json
import os
import unittest

import jdogo

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # repository root
V = json.load(open(os.path.join(ROOT, "spec", "fixtures", "time_vectors.json"), encoding="utf-8"))


class TimeVectors(unittest.TestCase):
    def test_encode(self):
        for c in V["encode"]:
            with self.subTest(c["name"]):
                self.assertEqual(jdogo.dumps(c["value"], time_deltas=c["options"]["time_deltas"]), c["expected"])
                self.assertEqual(jdogo.loads(c["expected"]), c["value"])

    def test_decode(self):
        for c in V["decode"]:
            with self.subTest(c["name"]):
                self.assertEqual(jdogo.loads(c["text"]), c["expected"])

    def test_invalid(self):
        for c in V["invalid"]:
            with self.subTest(c["name"]):
                with self.assertRaises(ValueError) as cm:
                    jdogo.loads(c["text"], format="doc")
                if "error" in c:
                    self.assertIn(c["error"], str(cm.exception))


if __name__ == "__main__":
    unittest.main()
