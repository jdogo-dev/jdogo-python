import unittest
import jdogo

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
            enc = jdogo.doc_encode(s)
            dec = jdogo.doc_decode(enc)
            self.assertEqual(dec, s, f"Failed on scalar: {s!r} vs {dec!r}")

    def test_empty_collections(self):
        self.assertEqual(jdogo.doc_decode(jdogo.doc_encode([])), [])
        self.assertEqual(jdogo.doc_decode(jdogo.doc_encode({})), {})
        self.assertEqual(jdogo.doc_decode(jdogo.doc_encode([[]])), [[]])

    def test_flat_table(self):
        data = [
            {"id": 1, "name": "Alice", "active": True},
            {"id": 2, "name": "Bob", "active": False}
        ]
        enc = jdogo.doc_encode(data)
        self.assertTrue(enc.startswith("@id"))
        self.assertEqual(jdogo.doc_decode(enc), data)

    def test_nested_objects(self):
        data = [
            {"id": 101, "name": "Alice", "addr": {"city": "Berlin", "zip": "10115"}},
            {"id": 102, "name": "Bob", "addr": {"city": "Munich", "zip": "80331"}}
        ]
        enc = jdogo.doc_encode(data)
        self.assertIn("addr{city,zip}", enc)
        self.assertEqual(jdogo.doc_decode(enc), data)

    def test_array_of_objects(self):
        data = [
            {"pt": "P1", "conds": [{"code": "E11", "onset": 2010}, {"code": "I10", "onset": 2015}]},
            {"pt": "P2", "conds": [{"code": "J45", "onset": 2018}]}
        ]
        enc = jdogo.doc_encode(data)
        self.assertIn("conds[]{code,onset", enc)
        self.assertEqual(jdogo.doc_decode(enc), data)

    def test_matrix(self):
        matrix = [
            [1.0, 2.5, 3.1],
            [4.0, 5.5, 6.1]
        ]
        enc = jdogo.doc_encode(matrix)
        self.assertTrue(enc.startswith("@[]"))
        self.assertEqual(jdogo.doc_decode(enc), matrix)

    def test_single_object(self):
        obj = {"id": 1, "user": "admin", "role": "super"}
        enc = jdogo.doc_encode(obj)
        self.assertEqual(jdogo.doc_decode(enc), obj)
        explicit = "@=id,user,role\n1,admin,super"
        self.assertEqual(jdogo.doc_decode(explicit), {"id": 1, "user": "admin", "role": "super"})

    def test_keyed_map(self):
        keyed = {
            "alice": {"score": 95, "level": 3},
            "bob": {"score": 88, "level": 2}
        }
        enc = jdogo.doc_encode(keyed)
        self.assertTrue(enc.startswith("@{}"))
        self.assertEqual(jdogo.doc_decode(enc), keyed)

    def test_unified_loads_backwards_compat(self):
        # 2.0 doc format
        data = [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]
        enc = jdogo.doc_encode(data)
        self.assertEqual(jdogo.loads(enc), data)
        # 1.0 pipe format
    def test_repeat_syntax(self):
        doc = "@id,city,state\n1,Austin,TX\n2,^,^\n3,Dallas,^\n"
        decoded = jdogo.doc_decode(doc)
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
        enc = jdogo.doc_encode(data)
        self.assertIn("^", enc)
        self.assertEqual(jdogo.doc_decode(enc), data)

if __name__ == "__main__":
    unittest.main()
