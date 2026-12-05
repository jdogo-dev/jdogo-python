import json
import os
import unittest

from jdogo import doc
from jdogo.legible import encode_legible_keys, encode_legible_keys_dense, format_prompt, instruction_for, is_wide_sparse

VECTORS = os.path.join(os.path.dirname(__file__), "..", "spec", "fixtures", "conformance_encode_vectors.json")


def _norm(v):
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


class TestLegibleEncoderParity(unittest.TestCase):
    """The Python AUTO table encoder must write exactly what Java's DocCodec.encodeLegibleKeys writes."""

    @classmethod
    def setUpClass(cls):
        with open(VECTORS, encoding="utf-8") as f:
            cls.vectors = json.load(f)

    def test_vectors_are_byte_identical_to_java(self):
        self.assertGreaterEqual(len(self.vectors), 200)
        checked = 0
        for vec in self.vectors:
            for var in vec["variants"]:
                q = var["question"]
                tag = vec["id"] + ("" if q is None else " / " + q)
                keys = encode_legible_keys(vec["data"], q)
                self.assertEqual(var["legible_keys"], keys, tag)
                self.assertEqual(var["dense"], encode_legible_keys_dense(vec["data"], q), tag)
                self.assertEqual(var["instruction"], instruction_for(keys), tag)
                checked += 1
        self.assertGreaterEqual(checked, 240)

    def test_compact_bytes_match_every_sdk(self):
        # Spec 2.3: the same JSON gives the same compact bytes in Java, Python and TypeScript.
        for vec in self.vectors:
            self.assertEqual(vec["compact"], doc.encode(vec["data"]), vec["id"])

    def test_output_decodes_with_the_python_decoder(self):
        # Every Java AUTO payload (all 200+ shapes, incl. timestamps, URLs and nested lists) must decode.
        for vec in self.vectors:
            keys = vec["variants"][0]["legible_keys"]
            # Numbers compare by value: the key-preserving encoder writes 5.0 as 5.
            self.assertEqual(_norm(vec["data"]), _norm(doc.decode(keys)), vec["id"])

    def test_record_lines_keep_the_leading_zero(self):
        # Two rows of one constant column give record lines; ".5" there would read back as text.
        rows = [{"A": 0.5}, {"A": 0.5}]
        self.assertEqual("@:A\n0.5\n0.5", encode_legible_keys(rows))
        self.assertEqual(rows, doc.decode(encode_legible_keys(rows)))
        rows = [{"A": -0.25, "b": 1}, {"A": -0.25}]
        self.assertEqual(rows, doc.decode(encode_legible_keys(rows)))

    def test_sparse_rows_use_hybrid_unless_dense(self):
        rows = [{"id": i, "type": "t%d" % (i % 3), ("f%d" % (i % 9)): i} for i in range(30)]
        self.assertTrue(is_wide_sparse(rows))
        self.assertTrue(encode_legible_keys(rows).startswith("@:id,type\n"))
        self.assertFalse(encode_legible_keys_dense(rows).startswith("@:"))

    def test_format_prompt_layout(self):
        rows = [{"tx_id": "TX_%d" % i, "amount": i + 0.5} for i in range(1, 30)]
        p = format_prompt(rows, "Total?")
        self.assertTrue(p.startswith("Data is a CSV table of 29 rows"))
        # Tables of 20+ rows are numbered by default (spec 2.3 rule 3.4); number_rows=False turns it off
        self.assertIn("\n\nData (29 rows):\n@tx_id,amount\n1. TX_1,1.5\n", p)
        self.assertIn("Rows are numbered 1., 2., ... to help counting", p)
        off = format_prompt(rows, "Total?", number_rows=False)
        self.assertIn("\n\nData (29 rows):\n@tx_id,amount\nTX_1,1.5\n", off)
        self.assertNotIn("Rows are numbered", off)
        short = format_prompt(rows[:5], "Total?")
        self.assertIn("\n\nData (5 rows):\n@tx_id,amount\nTX_1,1.5\n", short)
        self.assertTrue(p.endswith("\n\nQuestion: Total?"))


if __name__ == "__main__":
    unittest.main()
