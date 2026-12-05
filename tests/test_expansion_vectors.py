"""Spec 2.3.2 section 8: the expansion limit, from spec/fixtures/expansion_vectors.json."""
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import jdogo  # noqa: E402
from jdogo.stream import StreamReader, iter_decode  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = json.load(open(os.path.join(ROOT, "spec", "fixtures", "expansion_vectors.json"), encoding="utf-8"))


def text_of(case):
    rep = case.get("repeat")
    return case["text"] + ("\n" + rep["line"]) * rep["count"] if rep else case["text"]


class ExpansionVectors(unittest.TestCase):
    def test_every_case(self):
        self.assertGreaterEqual(len(V["cases"]), 30)
        for case in V["cases"]:
            limit = case.get("options", {}).get("maxExpansion", jdogo.MAX_EXPANSION)
            with self.subTest(case["name"]):
                if "expected" in case:
                    self.assertEqual(jdogo.decode(text_of(case), max_expansion=limit), case["expected"])
                else:
                    with self.assertRaises(jdogo.LimitError) as cm:
                        jdogo.decode(text_of(case), max_expansion=limit)
                    self.assertIn("expansion", str(cm.exception))

    def test_raising_the_limit_reads_the_bomb(self):
        case = next(c for c in V["cases"] if c["name"] == "constant_bomb_default_limit")
        rows = jdogo.decode(text_of(case), max_expansion=60_000_000)
        self.assertEqual(len(rows), 50_001)

    def test_streaming_readers_count_per_row(self):
        # 200,000 rows copying 1,000 characters each: 200 million in total, but 1,000 per row.
        text = "@b,a=" + "x" * 1000 + "\n1" * 200_000
        self.assertEqual(sum(1 for _ in StreamReader(io.StringIO(text))), 200_000)
        self.assertEqual(sum(1 for _ in iter_decode(text)), 200_000)
        with self.assertRaises(jdogo.LimitError):
            next(iter(StreamReader(io.StringIO(text), max_expansion=999)))

    def test_stream_reader_errors_are_jdogo_errors(self):
        with self.assertRaises(jdogo.DecodeError):
            list(StreamReader(io.StringIO("no header")))
        with self.assertRaises(jdogo.LimitError):
            list(StreamReader(io.StringIO("@a\n1\n2\n3"), max_collection=2))


class PublicLimits(unittest.TestCase):
    def test_collection_limit_can_be_raised(self):
        text = "@a" + "\n1" * 150_000
        with self.assertRaises(jdogo.LimitError):
            jdogo.decode(text)
        self.assertEqual(len(jdogo.decode(text, max_collection=200_000)), 150_000)

    def test_depth_limit_can_be_lowered(self):
        with self.assertRaises(jdogo.LimitError):
            jdogo.decode("[[[1]]]", max_depth=2)
        self.assertEqual(jdogo.decode("[[[1]]]", max_depth=3), [[[1]]])

    def test_limit_errors_are_not_retried_as_1x_text(self):
        with self.assertRaises(jdogo.LimitError):
            jdogo.decode("@a,b\n1|x\n" + "2|y\n" * 10, max_collection=3)


if __name__ == "__main__":
    unittest.main()
