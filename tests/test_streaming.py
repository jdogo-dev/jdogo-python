import unittest
import io
from jdogo._streaming import JDogoStreamReader, JDogoStreamWriter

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

    def test_writer_uses_the_codec_cell_rules(self):
        # Number-like strings, "", "null", line breaks, NaN, keys with ',' and repeated booleans all
        # come back exactly; the older writer turned "007" into 7 and broke rows at line breaks.
        from jdogo._doc import decode
        rows = [{"a,b": "007", "n": "", "t": True, "x": "a\nb", "k": 1.5},
                {"a,b": "007", "n": "null", "t": True, "x": "ok", "k": 0.0},
                {"a,b": "007", "t": True, "k": -0.0}]
        buf = io.StringIO()
        w = JDogoStreamWriter(buf)
        w.write_header("a,b", "n", "t", "x", "k")
        for r in rows:
            w.write_row(r)
        wire = buf.getvalue()
        self.assertNotIn(",^,", wire.split("\n")[2][:8])  # no ditto for booleans
        expected = [{k: r[k] for k in ("a,b", "n", "t", "x", "k") if k in r} for r in rows]
        self.assertEqual(decode(wire), expected)
        self.assertEqual(list(JDogoStreamReader(io.StringIO(wire))), expected)

    def test_writer_refuses_rows_it_cannot_write(self):
        w = JDogoStreamWriter(io.StringIO())
        w.write_header("a")
        with self.assertRaises(ValueError):
            w.write_row({"a": 1, "b": 2})  # 'b' is not a column: refused, not dropped
        with self.assertRaises(ValueError):
            w.write_row({})  # would be a blank line, which readers skip

if __name__ == "__main__":
    unittest.main()
