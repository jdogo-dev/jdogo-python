import unittest
import jdogo
import jdogo._doc

class TestJDogoDocCodec(unittest.TestCase):

    def test_scalars_and_empties(self):
        scalars = [
            None,
            "",
            " ",
            "x",
            "42",
            42,
            3.5,
            True,
            False,
            "null",
            "true",
            "~",
            "@x",
            "a,b;c",
            'q"uote',
            "line\nbreak"
        ]
        for s in scalars:
            enc = jdogo._doc.encode(s)
            dec = jdogo._doc.decode(enc)
            self.assertEqual(dec, s, f"Failed on scalar: {s!r} vs {dec!r}")

    def test_empty_collections(self):
        self.assertEqual(jdogo._doc.decode(jdogo._doc.encode([])), [])
        self.assertEqual(jdogo._doc.decode(jdogo._doc.encode({})), {})
        self.assertEqual(jdogo._doc.decode(jdogo._doc.encode([[]])), [[]])

    def test_flat_table(self):
        data = [
            {"id": 1, "name": "Alice", "active": True},
            {"id": 2, "name": "Bob", "active": False}
        ]
        enc = jdogo._doc.encode(data)
        self.assertTrue(enc.startswith("@id"))
        self.assertEqual(jdogo._doc.decode(enc), data)

    def test_nested_objects(self):
        data = [
            {"id": 101, "name": "Alice", "addr": {"city": "Berlin", "zip": "10115"}},
            {"id": 102, "name": "Bob", "addr": {"city": "Munich", "zip": "80331"}}
        ]
        enc = jdogo._doc.encode(data)
        self.assertIn("addr{city,zip}", enc)
        self.assertEqual(jdogo._doc.decode(enc), data)

    def test_array_of_objects(self):
        data = [
            {"pt": "P1", "conds": [{"code": "E11", "onset": 2010}, {"code": "I10", "onset": 2015}]},
            {"pt": "P2", "conds": [{"code": "J45", "onset": 2018}]}
        ]
        enc = jdogo._doc.encode(data)
        self.assertIn("conds[]{code,onset", enc)
        self.assertEqual(jdogo._doc.decode(enc), data)

    def test_matrix(self):
        matrix = [
            [1.0, 2.5, 3.1],
            [4.0, 5.5, 6.1]
        ]
        enc = jdogo._doc.encode(matrix)
        self.assertTrue(enc.startswith("@[]"))
        self.assertEqual(jdogo._doc.decode(enc), matrix)

    def test_single_object(self):
        obj = {"id": 1, "user": "admin", "role": "super"}
        enc = jdogo._doc.encode(obj)
        self.assertEqual(jdogo._doc.decode(enc), obj)
        explicit = "@=id,user,role\n1,admin,super"
        self.assertEqual(jdogo._doc.decode(explicit), {"id": 1, "user": "admin", "role": "super"})

    def test_keyed_map(self):
        keyed = {
            "alice": {"score": 95, "level": 3},
            "bob": {"score": 88, "level": 2}
        }
        enc = jdogo._doc.encode(keyed)
        self.assertTrue(enc.startswith("@{}"))
        self.assertEqual(jdogo._doc.decode(enc), keyed)

    def test_unified_loads_backwards_compat(self):
        # 2.0 doc format
        data = [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]
        enc = jdogo._doc.encode(data)
        self.assertEqual(jdogo.decode(enc), data)
        # 1.0 pipe format
    def test_repeat_syntax(self):
        doc = "@id,city,state\n1,Austin,TX\n2,^,^\n3,Dallas,^\n"
        decoded = jdogo._doc.decode(doc)
        self.assertEqual(decoded, [
            {"id": 1, "city": "Austin", "state": "TX"},
            {"id": 2, "city": "Austin", "state": "TX"},
            {"id": 3, "city": "Dallas", "state": "TX"}
        ])
        # Test encode round-trip with repeats
        data = [
            {"id": 10, "dept": "Engineering", "city": "Austin"},
            {"id": 20, "dept": "Engineering", "city": "Austin"},
            {"id": 30, "dept": "Marketing", "city": "Austin"}
        ]
        enc = jdogo._doc.encode(data)
        self.assertIn("^", enc)
        self.assertEqual(jdogo._doc.decode(enc), data)

    def test_security_decoder_cases(self):
        # 1. Lone surrogate
        s = jdogo._doc.decode('"\\ud800"')
        self.assertEqual(s, '\ud800')

        # 2. Invalid UTF-8: the decoder takes text, and the one place the SDK turns bytes into text (the HTTP
        #    middleware) decodes strictly, so invalid or overlong sequences fail instead of becoming U+FFFD
        from jdogo._middleware import parse_jdogo_body
        for bad in (b'"\xc0\xaf"', b'"\xff"', b'"\xed\xa0\x80"', b'"a\xe2\x82"'):
            with self.assertRaises(ValueError):
                parse_jdogo_body(bad, "application/jdogo")
        self.assertEqual(parse_jdogo_body('"é😀"'.encode("utf-8"), "application/jdogo"), "é😀")
        with self.assertRaises(TypeError):
            jdogo._doc.decode(b"@a\n1")  # bytes are not text: decode them first

        # 3. \u0000 in string and key
        sn = jdogo._doc.decode('"\\u0000"')
        self.assertEqual(sn, '\0')
        kn = jdogo._doc.decode('{"\\u0000":1}')
        self.assertEqual(kn['\0'], 1)

        # 4. 10 MB string
        big = '"' + ('a' * 10_000_000) + '"'
        s10 = jdogo._doc.decode(big)
        self.assertEqual(len(s10), 10_000_000)

        # 5. 64 and 65 levels of nesting
        d64 = ('[' * 64) + '1' + (']' * 64)
        d65 = ('[' * 65) + '1' + (']' * 65)
        self.assertIsNotNone(jdogo._doc.decode(d64))
        with self.assertRaises(ValueError) as ctx:
            jdogo._doc.decode(d65)
        self.assertIn("depth", str(ctx.exception).lower())

if __name__ == "__main__":
    unittest.main()

