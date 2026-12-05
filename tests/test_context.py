"""Context sync: the shared vectors from the Java module, plus tamper and edge cases."""
import json
import os
import re
import unittest

from jdogo.experimental import context as cx
from jdogo._doc import decode

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # repository root
VECTORS = json.load(open(os.path.join(ROOT, "spec", "fixtures", "context_vectors.json"), encoding="utf-8"))
KEY = VECTORS["hmacKeyUtf8"].encode("utf-8")


class SharedVectors(unittest.TestCase):
    def test_byte_for_byte_with_java(self):
        for c in VECTORS["cases"]:
            with self.subTest(c["name"]):
                v1 = cx.ContextSnapshot("ctx-" + c["name"], "acme", 1, 1_700_000_000_000, decode(c["state"]))
                self.assertEqual(v1.to_wire(), c["snapshot"])
                d = cx.diff(v1, decode(c["next"]))
                self.assertEqual(d.to_wire(), c["delta"])
                self.assertEqual(cx.encode_value(cx.apply(v1, d).state), c["applied"])
                self.assertEqual(cx.encode_envelope(d, "billing-svc", KEY), c["envelope"])
                self.assertEqual(cx.format_for_model([v1, d]), c["modelView"])

    def test_reads_what_java_wrote(self):
        for c in VECTORS["cases"]:
            with self.subTest(c["name"]):
                snap = cx.ContextSnapshot.from_wire(c["snapshot"])
                self.assertEqual(cx.encode_value(snap.state), c["state"])
                delta = cx.ContextDelta.from_wire(c["delta"])
                self.assertEqual(cx.encode_value(cx.apply(snap, delta).state), c["applied"])
                env = cx.decode_envelope(c["envelope"])
                self.assertTrue(cx.verify_signature(env, KEY))


class Safety(unittest.TestCase):
    def setUp(self):
        self.v1 = cx.create_snapshot("t1", "c1", {"balance": 100, "owner": "ana"}, timestamp=1)

    def test_types_survive(self):
        s = cx.create_snapshot("t1", "c1", {"n": 1, "s": "1", "l": [1, "x"], "m": {"a": None}, "e": "@end"}, timestamp=1)
        self.assertEqual(cx.ContextSnapshot.from_wire(s.to_wire()).state, s.state)

    def test_altered_or_cut_short(self):
        wire = self.v1.to_wire()
        with self.assertRaisesRegex(ValueError, "hash"):
            cx.ContextSnapshot.from_wire(wire.replace("balance=100", "balance=999"))
        with self.assertRaisesRegex(ValueError, "@end"):
            cx.ContextSnapshot.from_wire(wire[: wire.rindex("@end")])

    def test_stripped_or_moved_signature_fails(self):
        d = cx.diff(self.v1, {"balance": 50, "owner": "ana"})
        signed = cx.encode_envelope(d, "svc", KEY)
        self.assertTrue(cx.verify_signature(cx.decode_envelope(signed), KEY))
        self.assertFalse(cx.verify_signature(cx.decode_envelope(signed), b"x" * 32))
        stripped = re.sub(r"(?m)^@signature .*\n", "", signed)
        self.assertTrue(cx.verify_digest(cx.decode_envelope(stripped)))
        self.assertFalse(cx.verify_signature(cx.decode_envelope(stripped), KEY))
        moved = signed.replace("@context c1 @tenant t1", "@context c2 @tenant t1", 1)
        self.assertFalse(cx.verify_signature(cx.decode_envelope(moved), KEY))
        weak = signed.replace("@digest SHA-256:", "@digest MD5:")
        self.assertFalse(cx.verify_digest(cx.decode_envelope(weak)))

    def test_wrong_base_and_ids(self):
        d = cx.diff(self.v1, {"balance": 1})
        v2 = cx.apply(self.v1, d)
        with self.assertRaisesRegex(ValueError, "base version"):
            cx.apply(v2, d)
        other = cx.create_snapshot("t1", "c2", {"balance": 100, "owner": "ana"}, timestamp=1)
        with self.assertRaisesRegex(ValueError, "another context"):
            cx.apply(other, d)
        with self.assertRaises(ValueError):
            cx.create_snapshot("t1 @version 9", "c1", {})

    def test_paths(self):
        self.assertEqual(cx.split_path('a."b.c".d'), ["a", "b.c", "d"])
        self.assertEqual(cx.join_path(["a", "b.c", "x=y"]), 'a."b.c"."x=y"')
        for bad in ["a..b", "a.", ""]:
            with self.assertRaises(ValueError):
                cx.split_path(bad)

    def test_sse(self):
        frame = cx.sse_event(cx.diff(self.v1, {"balance": 1, "owner": "ana"}))
        self.assertTrue(frame.startswith("event: DELTA_PUBLISHED\nid: t1:c1:2\ndata: !JDOGO/2 @mode DELTA"))
        self.assertTrue(frame.endswith("data: @end\n\n"))


if __name__ == "__main__":
    unittest.main()
