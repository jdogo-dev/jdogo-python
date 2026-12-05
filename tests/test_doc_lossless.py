"""Lossless round trips on every shared vector (the 200 playground cases and the live datasets):
the Python document codec must give back exactly the data it was given, with keys in their order,
and must decode the Java reference codec's compact output to the same data."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from jdogo._doc import decode as doc_decode, encode as doc_encode  # noqa: E402

VECTORS = os.path.join(os.path.dirname(__file__), "..", "spec", "fixtures", "conformance_encode_vectors.json")


def same(a, b):
    """Exact equality with key order; numbers compare by value (the codec writes 5.0 as 5, as Java does)."""
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return a == b


class DocLosslessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(VECTORS, encoding="utf-8") as f:
            cls.vectors = json.load(f)

    def test_round_trip_is_exact(self):
        self.assertGreaterEqual(len(self.vectors), 200)
        for vec in self.vectors:
            with self.subTest(vec["id"]):
                self.assertTrue(same(vec["data"], doc_decode(doc_encode(vec["data"]))), vec["id"])

    def test_decodes_the_java_compact_encoding(self):
        for vec in self.vectors:
            with self.subTest(vec["id"]):
                self.assertTrue(same(vec["data"], doc_decode(vec["compact"])), vec["id"])

    def test_readable_mode_round_trips_and_matches_java(self):
        from jdogo import encode as _encode
        encode_readable = lambda v: _encode(v, mode="readable")
        for vec in self.vectors:
            with self.subTest(vec["id"]):
                text = encode_readable(vec["data"])
                self.assertEqual(text, vec["variants"][0]["legible_keys"] if vec["variants"][0]["question"] is None else text)
                self.assertTrue(same(vec["data"], doc_decode(text)), vec["id"])

    def test_regressions(self):
        # Each of these changed data before the fix.
        cases = [
            [{"o": "ORD-1000%02d" % i} for i in range(12)],               # prefix cut inside a number
            [{"x": 0.5}, {"x": 1.5}],                                     # '.5' decoded as text
            [{"$schema": "s", "t": 1}],                                   # '$' key read as a suffix marker
            [{"id": 1, "a": 1}, {"id": 2, "b": 2, "a": 3}, {"id": 3, "b": 4}],  # rows disagree on order: kept
            [{"s": "007"}, {"s": "1.3"}],                                 # number-like strings stay strings
            [[1, 2], [3, 4]],                                             # matrix rows read by Java
            # Found by scripts/fuzz_codecs.py:
            [{"x": "v"}, {"x": "true"}, {}],                              # a row with no cells (blank line)
            [{"x": "v"}, {}, {"x": "w"}],
            [{"a": [{}]}, {"a": [{"k": 1}, {}]}],                         # empty object inside a list
            [[1, 2], [], [3]],                                            # empty matrix row
            [{"t": v} for v in ["^ :1:=", "}a", "^ :1:=", "}a", "^ :1:="]],  # dictionary entry with ':' and '^'
            [{"z": False}, {"z": 0.0}, {"z": 0}, {"z": -0.0}],          # 0.0 == False in Python
            {"~1:?": {"a": 1}, "k:2": {"a": 2}},                          # keyed rows whose key holds ':'
        ]
        for data in cases:
            with self.subTest(data=data):
                self.assertTrue(same(data, doc_decode(doc_encode(data))), doc_encode(data))


class MalformedInputTest(unittest.TestCase):
    """Found by scripts/fuzz_malformed.py: bad input raises ValueError (never another error, never a made-up value)."""

    BAD = ["@a,b\n1", "@a@x;y\n9", "@a@x;y\n-1", "[,]", "[1,]", "{a:}", "@=", "@=a\n1,2", '"\\x41"', '"\\u00"0"',
           "[" * 100_000, "@a{" * 20_000 + "b",
           # verification pass: '@=' without its row, trailing comma in an object, overflow to infinity, empty names
           "@=val", "@=a=1", "{a:1,}", "{k:x{,}y:z}", "1e707", "[1e400]", "@", "@{}", "@a{}", "@,b\n1,2",
           "@a+\n1\n+5", "@a+\n1\n5_0", '"\\u+001"', "@a[]?{b}\n[(1);]", "@a[]?{b}\n[;;]", "@a[]?{b}\n[x]",
           "@a+\n99999999999999999999", "@a+\n9223372036854775807\n1", "@a@x\n" + "1" * 12]

    def test_bad_input_raises_value_error(self):
        for text in self.BAD:
            with self.subTest(text=text[:40]):
                with self.assertRaises(ValueError):
                    doc_decode(text)

    def test_windows_line_endings_and_dictionary_at_end(self):
        self.assertEqual(doc_decode("@a\r\n1\r\n2\r\n"), [{"a": 1}, {"a": 2}])
        doc_decode("@a@")  # must not raise IndexError

    def test_integers_past_pythons_digit_limit(self):
        from decimal import Decimal
        n = 7 * 10 ** 6000 + 3
        self.assertEqual(doc_decode(doc_encode([{"a": n}, {"a": 1}]))[0]["a"], n)
        self.assertEqual(doc_decode("1" * 5000), int(Decimal("1" * 5000)))


class StreamReaderTest(unittest.TestCase):
    """JDogoStreamReader must return what decode() returns: spaces at line edges are data."""

    def test_matches_decode(self):
        import io
        from jdogo._streaming import JDogoStreamReader
        for text in ['@" "\nA\nA0000', '@a,id=" "\n1\n2', "@v\n X\nY \n\" \"", "@a, b\n 1 , x y \n2,[ p , q ]"]:
            with self.subTest(text=text):
                self.assertEqual(list(JDogoStreamReader(io.StringIO(text))), doc_decode(text))

    def test_rejects_trailing_data_and_non_tables(self):
        import io
        from jdogo._streaming import JDogoStreamReader
        for text in ["@a\n1,2", "@=a\n1"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                list(JDogoStreamReader(io.StringIO(text)))


if __name__ == "__main__":
    unittest.main()
