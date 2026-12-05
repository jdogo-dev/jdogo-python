"""The default reader (loads), shared with TypeScript parse and the Java mapper (read_vectors.json)."""
import json
import os
import unittest

import jdogo

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # repository root
V = json.load(open(os.path.join(ROOT, "spec", "fixtures", "read_vectors.json"), encoding="utf-8"))


class ReadVectors(unittest.TestCase):
    def test_loads(self):
        for c in V["cases"]:
            with self.subTest(c["name"]):
                if c["expected"] == "error":
                    with self.assertRaises(ValueError):
                        jdogo.decode(c["text"])
                else:
                    self.assertEqual(jdogo.decode(c["text"]), c["expected"])


if __name__ == "__main__":
    unittest.main()
