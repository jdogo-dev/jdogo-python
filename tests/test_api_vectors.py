"""The shared 3.0 API vectors (spec fixtures/api_vectors.json): the same encode and decode results in every SDK."""
import json
import os
import unittest

import jdogo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTORS = os.path.join(ROOT, "spec", "fixtures", "api_vectors.json")
ERRORS = {"decode": jdogo.DecodeError, "limit": jdogo.LimitError, "argument": ValueError}


def exact(v):
    """JSON text that tells 1 from 1.0 and True from 1, and keeps key order."""
    return json.dumps(v, ensure_ascii=False)


def value_of(case):
    if "nest" in case:
        v = 1
        for _ in range(case["nest"]):
            v = [v]
        return v
    return case["value"]


class TestApiVectors(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(VECTORS, encoding="utf-8") as f:
            cls.v = json.load(f)

    def test_encode(self):
        for c in self.v["encode"]:
            with self.subTest(c["name"]):
                got = jdogo.encode(c["value"], mode=c["mode"], time_deltas=c["timeDeltas"])
                self.assertEqual(got, c["expected"])
                self.assertEqual(exact(jdogo.decode(got)), exact(c["value"]))

    def test_encode_errors(self):
        for c in self.v["encodeErrors"]:
            with self.subTest(c["name"]):
                with self.assertRaises(ERRORS[c["error"]]):
                    jdogo.encode(value_of(c), mode=c["mode"], time_deltas=c["timeDeltas"])

    def test_decode(self):
        for c in self.v["decode"]:
            with self.subTest(c["name"]):
                self.assertEqual(exact(jdogo.decode(c["text"])), exact(c["expected"]))

    def test_decode_errors(self):
        for c in self.v["decodeErrors"]:
            with self.subTest(c["name"]):
                with self.assertRaises(ERRORS[c["error"]]) as cm:
                    jdogo.decode(c["text"])
                self.assertIsInstance(cm.exception, jdogo.JDogoError)

    def test_every_section_has_cases(self):
        self.assertEqual({k: len(self.v[k]) > 0 for k in ("encode", "encodeErrors", "decode", "decodeErrors")},
                         dict.fromkeys(("encode", "encodeErrors", "decode", "decodeErrors"), True))


if __name__ == "__main__":
    unittest.main()
