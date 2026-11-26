"""Repeat rule, same in all SDKs: booleans are always written out (",true" is one token, ",^," two or
three); repeated decimals, 2-digit integers and multi-character strings still use the ditto mark '^'."""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from jdogo import doc_decode, doc_encode  # noqa: E402


class RepeatRuleTest(unittest.TestCase):
    def test_booleans_never_use_the_ditto_mark(self):
        rows = [{"id": 1, "a": True, "b": False}, {"id": 2, "a": True, "b": False}, {"id": 3, "a": False, "b": True}]
        enc = doc_encode(rows)
        self.assertNotIn("^", enc)
        self.assertEqual(doc_decode(enc), rows)

    def test_longer_repeated_values_still_use_it(self):
        rows = [{"city": "Paris", "p": 3.5, "m": 42}, {"city": "Paris", "p": 3.5, "m": 42}, {"city": "Oslo", "p": 2.25, "m": 9}]
        enc = doc_encode(rows)
        self.assertEqual(enc.split("\n")[2], "^,^,^")
        self.assertEqual(doc_decode(enc), rows)


class JsonIsJDogoTest(unittest.TestCase):
    """Minified JSON is valid JDogo: every JSON document decodes to the same value."""

    def test_json_decodes_unchanged(self):
        import json
        for text in ['{"a":1,"b":[true,false,null],"c":{"d":"x, y"}}', '[{"id":1,"name":"Ana"},{"id":2,"name":"Bo"}]',
                     '[]', '{}', '"plain string"', '[1.5,-0.25,12345678901234567890]']:
            self.assertEqual(doc_decode(text), json.loads(text), text)


if __name__ == "__main__":
    unittest.main()
