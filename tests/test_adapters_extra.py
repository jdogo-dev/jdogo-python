import unittest
from jdogo._adapters import jdogo_tool, from_dataframe
from jdogo._doc import decode

class MockDataFrame:
    def __init__(self, data):
        self._data = data
    def to_dict(self, orient=None):
        return self._data

class TestAdaptersExtra(unittest.TestCase):
    def test_jdogo_tool_decorator(self):
        @jdogo_tool
        def query_database(user_id: int):
            return [
                {"id": user_id, "name": "Alice", "active": True},
                {"id": user_id + 1, "name": "Bob", "active": False}
            ]

        res = query_database(100)
        self.assertIsInstance(res, str)
        self.assertTrue(res.startswith("@id"))
        self.assertIn("name", res)
        self.assertIn("active", res)
        decoded = decode(res)
        self.assertEqual(len(decoded), 2)
        self.assertEqual(decoded[0]["id"], 100)
        self.assertEqual(decoded[0]["name"], "Alice")
        self.assertEqual(decoded[1]["id"], 101)
        self.assertEqual(decoded[1]["name"], "Bob")

    def test_dataframe_bridge(self):
        mock_df = MockDataFrame([
            {"col1": "A", "val": 10},
            {"col1": "B", "val": 20}
        ])
        wire = from_dataframe(mock_df)
        self.assertTrue(wire.startswith("@col1"))
        self.assertIn("val", wire)
        decoded = decode(wire)
        self.assertEqual(len(decoded), 2)
        self.assertEqual(decoded[0]["col1"], "A")
        self.assertEqual(decoded[0]["val"], 10)
        self.assertEqual(decoded[1]["col1"], "B")
        self.assertEqual(decoded[1]["val"], 20)

if __name__ == "__main__":
    unittest.main()
