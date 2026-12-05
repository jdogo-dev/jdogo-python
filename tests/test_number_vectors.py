"""Number edge cases shared with Java and TypeScript (number_vectors.json)."""
import json
import os
import unittest

from jdogo import _doc as doc

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # repository root
V = json.load(open(os.path.join(ROOT, "spec", "fixtures", "number_vectors.json"), encoding="utf-8"))


def special(v):
    if isinstance(v, dict) and set(v) == {"$num"}:
        return float(v["$num"].replace("Infinity", "inf"))
    if isinstance(v, dict):
        return {k: special(x) for k, x in v.items()}
    if isinstance(v, list):
        return [special(x) for x in v]
    return v


class NumberVectors(unittest.TestCase):
    def test_encode(self):
        for c in V["encode"]:
            with self.subTest(c["name"]):
                self.assertEqual(doc.encode(special(c["value"])), c["expected"])

    def test_decode(self):
        for c in V["decode"]:
            with self.subTest(c["name"]):
                if "error" in c:
                    with self.assertRaisesRegex(ValueError, c["error"]):
                        doc.decode(c["text"])
                    continue
                v = doc.decode(c["text"])
                if "exact" in c:
                    self.assertEqual(str(v), c["exact"])
                else:
                    self.assertEqual(v, c["equals"])


if __name__ == "__main__":
    unittest.main()
