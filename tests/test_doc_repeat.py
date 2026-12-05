"""Repeat rule, same in all SDKs: booleans are always written out (",true" is one token, ",^," two or
three); repeated decimals, 2-digit integers and multi-character strings still use the ditto mark '^'."""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from jdogo._doc import decode as doc_decode, encode as doc_encode  # noqa: E402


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

    def test_single_emoji_counts_utf16_units(self):
        # "😀" is one code point but two UTF-16 units; the rule counts UTF-16 units (spec 2.3 rule 2.5),
        # so a repeat is written as '^', byte-identical with Java and TypeScript.
        rows = [{"id": 1, "e": "😀"}, {"id": 2, "e": "😀"}, {"id": 3, "e": "x"}]
        enc = doc_encode(rows)
        self.assertEqual(enc, "@id,e\n1,😀\n2,^\n3,x")
        self.assertEqual(doc_decode(enc), rows)


class JavaColumnChoiceTest(unittest.TestCase):
    """Column choices that must match the Java codec byte for byte (expected strings are Java's own output)."""

    def check(self, col, expected):
        rows = [{"c": c} for c in col]
        enc = doc_encode(rows)
        self.assertEqual(enc, expected)
        self.assertEqual(doc_decode(enc), rows)

    def test_astral_letter_is_not_a_prefix_letter(self):
        # Java tests one UTF-16 unit at a time, and half of a surrogate pair is never a letter.
        self.check(["𝐀1", "𝐀2", "𝐀3"], "@c\n𝐀1\n𝐀2\n𝐀3")

    def test_prefix_letter_takes_any_decimal_digit(self):
        # Character.isDigit accepts every Nd digit (Arabic-Indic here), so 'ab' is a prefix.
        self.check(["ab٣", "ab٤", "ab٥"], "@c^ab\n٣\n٤\n٥")

    def test_superscript_is_not_a_digit(self):
        self.check(["xé²1", "xé²2", "xé²3"], "@c\nxé²1\nxé²2\nxé²3")

    def test_no_break_space_is_not_whitespace(self):
        # Java's Character.isWhitespace leaves out U+00A0, U+2007 and U+202F (Python's isspace() does not).
        self.check(["é-", "é-", "é- "], '@c^é-\n""\n""\n ')

    def test_whitespace_value_costs_one_token(self):
        rows = [{"id": 0, "c": " é_"}, {"id": 1, "c": " é_"}, {"id": 2, "c": " "}, {"id": 3, "c": " "}]
        enc = doc_encode(rows)
        self.assertEqual(enc, '@id,c@" é_";" "\n0,0\n1,0\n2,1\n3,1')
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
