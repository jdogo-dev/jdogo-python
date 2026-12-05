"""Spec 2.3 section 7 (round_trip_vectors.json): values every SDK writes byte for byte and reads back."""
import json
import os
import unittest

from jdogo import decode as loads
from jdogo._doc import encode, write_inline
from jdogo._legible import encode_legible_keys

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "spec", "fixtures", "round_trip_vectors.json")
WRITERS = {"compact": encode, "readable": encode_legible_keys, "value": lambda v: write_inline(v, False, True)}


def same_order(a, b):
    """Object keys in the same order, at every level (== on dicts ignores order)."""
    if isinstance(a, dict):
        return list(a) == list(b) and all(same_order(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return all(same_order(x, y) for x, y in zip(a, b))
    return True


class RoundTripVectors(unittest.TestCase):
    def setUp(self):
        with open(FIXTURE, encoding="utf-8") as f:
            self.v = json.load(f)

    def test_writes_and_reads_back(self):
        for c in self.v["encode"]:
            with self.subTest(c["name"]):
                text = WRITERS[c["mode"]](c["value"])
                self.assertEqual(c["expected"], text)
                back = loads(text)
                self.assertEqual(c["value"], back)
                self.assertTrue(same_order(c["value"], back), "key order")

    def test_reads(self):
        for c in self.v["decode"]:
            with self.subTest(c["name"]):
                self.assertEqual(c["expected"], loads(c["text"]))


if __name__ == "__main__":
    unittest.main()
