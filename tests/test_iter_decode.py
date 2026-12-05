import unittest
from jdogo._doc import encode as doc_encode, decode as doc_decode, iter_decode
from jdogo.prompt import is_plain_table, format_prompt

class TestIterDecodeAndPlainTable(unittest.TestCase):
    def test_iter_decode_standard_table(self):
        data = [
            {"id": 1, "name": "Alice", "score": 95.5},
            {"id": 2, "name": "Bob", "score": 88.0},
            {"id": 3, "name": "Charlie", "score": 72.3},
        ]
        encoded = doc_encode(data)
        decoded_full = doc_decode(encoded)
        streamed = list(iter_decode(encoded))
        self.assertEqual(decoded_full, streamed)
        self.assertEqual(len(streamed), 3)
        self.assertEqual(streamed[0]["name"], "Alice")
        self.assertEqual(streamed[1]["name"], "Bob")

    def test_iter_decode_hybrid_table(self):
        encoded = "@:id,type\n101,A color=red\n102,B\n103,A note=urgent status=OK"
        streamed = list(iter_decode(encoded))
        full = doc_decode(encoded)
        self.assertEqual(streamed, full)
        self.assertEqual(len(streamed), 3)
        self.assertEqual(streamed[0]["color"], "red")
        self.assertEqual(streamed[2]["status"], "OK")

    def test_is_plain_table(self):
        plain = "@id,name,role\n1,Alice,Admin\n2,Bob,User\n"
        self.assertTrue(is_plain_table(plain))

        # Has null ~
        not_plain_null = "@id,name,role\n1,Alice,~\n2,Bob,User\n"
        self.assertFalse(is_plain_table(not_plain_null))

        # Has prefix/suffix in header
        not_plain_affix = "@id,name$@corp.com,role\n1,Alice,Admin\n"
        self.assertFalse(is_plain_table(not_plain_affix))

        # Missing cells
        not_plain_uneven = "@id,name,role\n1,Alice\n2,Bob,User\n"
        self.assertFalse(is_plain_table(not_plain_uneven))

    def test_format_prompt_plain_csv(self):
        data = [{"id": 1, "val": 10}, {"id": 2, "val": 20}]
        prompt_default = format_prompt(data, "Find max val")
        self.assertIn("Data", prompt_default)
        prompt_plain = format_prompt(data, "Find max val", plain_csv=True)
        # Should be formatted without JDogo instructions
        self.assertIn("Data:\nid,val\n1,10\n2,20", prompt_plain)

if __name__ == "__main__":
    unittest.main()
