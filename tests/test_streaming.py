import unittest
import io
from jdogo.streaming import JDogoStreamReader, JDogoStreamWriter

class TestStreaming(unittest.TestCase):
    def test_stream_write_and_read(self):
        buf = io.StringIO()
        writer = JDogoStreamWriter(buf)
        writer.write_header("id", "name", "score", "active")
        writer.write_row({"id": 1, "name": "Alice", "score": 95.5, "active": True})
        writer.write_row({"id": 2, "name": "Bob", "score": 88.0, "active": False})
        writer.write_row({"id": 3, "name": "Bob", "score": 88.0, "active": False})

        wire = buf.getvalue()
        self.assertTrue(wire.startswith("@id,name,score,active\n"))
        self.assertIn("^", wire)

        reader = JDogoStreamReader(io.StringIO(wire))
        rows = list(reader)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["name"], "Alice")
        self.assertEqual(rows[1]["name"], "Bob")
        self.assertEqual(rows[2]["name"], "Bob")

if __name__ == "__main__":
    unittest.main()
