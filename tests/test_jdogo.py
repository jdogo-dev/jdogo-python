"""
Tests for JDogo Python SDK.
"""

import unittest
import jdogo
import jdogo.compute
import jdogo._doc
import jdogo.integrations
import jdogo.prompt

class TestJDogoPython(unittest.TestCase):

    def test_compact_roundtrip_list_of_dicts(self):
        data = [
            {"id": 1, "name": "Alice", "score": 95.5, "active": True},
            {"id": 2, "name": "Bob", "score": 88.0, "active": False},
            {"id": 3, "name": "Charlie", "score": 72.3, "active": True}
        ]
        compact_str = jdogo.encode(data)
        # encode writes the document format, the same text as Java's DocCodec
        self.assertEqual(compact_str, jdogo._doc.encode(data))
        self.assertTrue(compact_str.startswith("@id,name,score,active\n"), compact_str)  # steps only from 4 rows, as Java
        self.assertEqual(jdogo.decode(compact_str), data)
        self.assertEqual(jdogo.decode(compact_str)[1]["score"], 88.0)
        # Text written by the 1.x format still loads (spec 2.1 rule 10.3); nothing writes it any more
        v1 = "@id,name,score,active\n1|Alice|95.5|true\n2|Bob|88.0|false\n3|Charlie|72.3|true"
        self.assertEqual(jdogo.decode(v1)[2]["name"], "Charlie")
        with self.assertRaises(ValueError):
            jdogo.encode(data, mode="v1")
        
        decoded = jdogo.decode(compact_str)
        self.assertEqual(len(decoded), 3)
        self.assertEqual(decoded[0]["name"], "Alice")
        self.assertEqual(decoded[0]["id"], 1)
        self.assertEqual(decoded[0]["active"], True)
        self.assertEqual(decoded[1]["name"], "Bob")
        self.assertEqual(decoded[1]["active"], False)

    def test_compact_escaping(self):
        data = [
            {"title": "Pipe | Test", "desc": "Line1\nLine2", "tags": "a,b,c"}
        ]
        compact_str = jdogo.encode(data)
        self.assertIn("Line1\\nLine2", compact_str)
        self.assertEqual(jdogo.decode(compact_str), data)
        
        decoded = jdogo.decode(compact_str)
        item = decoded if isinstance(decoded, dict) else decoded[0]
        self.assertEqual(item["title"], "Pipe | Test")
        self.assertEqual(item["desc"], "Line1\nLine2")

    def test_empty_and_nulls(self):
        self.assertEqual(jdogo.encode([]), "[]")
        self.assertEqual(jdogo.decode("[]"), [])
        self.assertEqual(jdogo.decode("@empty[]"), [])  # 1.x text
        self.assertIsNone(jdogo.decode(jdogo.encode(None)))
        self.assertIsNone(jdogo.decode("null"))
        self.assertIsNone(jdogo.decode("~"))

    def test_typed_roundtrip(self):
        data = [
            {"id": 100, "name": "Eve", "balance": 1250.75}
        ]
        typed_str = jdogo.encode(data, mode="typed")
        self.assertTrue(typed_str.startswith("!JDOGO/2 @doc\n"))  # the same envelope as the Java SDK
        # The older '@mode TYPED' layout is still read
        old = "!JDOGO/2 @mode TYPED\n@fields id:int32,name:string,balance:float64\n100|Eve|1250.75\n101|Bo|2.5"
        self.assertEqual(jdogo.decode(old), data + [{"id": 101, "name": "Bo", "balance": 2.5}])
        
        decoded = jdogo.decode(typed_str)
        item = decoded if isinstance(decoded, dict) else decoded[0]
        self.assertEqual(item["name"], "Eve")
        self.assertEqual(item["id"], 100)
        self.assertEqual(item["balance"], 1250.75)

    def test_top_level_is_the_stable_core(self):
        """3.0: the package root exposes the five calls, file helpers, result and error types only."""
        public = {n for n in dir(jdogo) if not n.startswith("_")}
        modules = {"stream", "dataframe", "integrations", "compute", "prompt", "experimental", "cli"}
        self.assertEqual(set(jdogo.__all__), public - modules)
        self.assertEqual(set(jdogo.__all__), {
            "encode", "decode", "optimize", "ask", "on_receipt", "dump", "load",
            "OptimizeResult", "Receipt", "AskResult", "JDogoError", "DecodeError", "EncodeError", "LimitError",
            "MAX_DEPTH", "MAX_COLLECTION", "MAX_EXPANSION", "json_default"})

    def test_module_surfaces(self):
        import jdogo.stream, jdogo.dataframe, jdogo.integrations, jdogo.compute, jdogo.prompt, jdogo.experimental
        for mod in (jdogo.stream, jdogo.dataframe, jdogo.integrations, jdogo.compute, jdogo.prompt, jdogo.experimental):
            for name in mod.__all__:
                self.assertTrue(hasattr(mod, name), f"{mod.__name__}.{name}")

    def test_errors(self):
        with self.assertRaises(jdogo.DecodeError):
            jdogo.decode("{bad")
        with self.assertRaises(ValueError):  # every JDogo error is a ValueError
            jdogo.decode("{bad")
        deep = "leaf"
        for _ in range(70):
            deep = [deep]
        with self.assertRaises(jdogo.LimitError):
            jdogo.encode(deep)
        with self.assertRaises(ValueError):
            jdogo.encode([1], mode="readable", time_deltas=True)

    def test_tool_helpers_write_2x(self):
        rows = [{"id": i, "task": "analyze"} for i in range(3)]
        @jdogo.integrations.jdogo_tool
        def tool():
            return rows
        body = jdogo.encode(rows)
        self.assertEqual(tool(), body)

        @jdogo.integrations.jdogo_tool(include_instruction=True)
        def tool_with_instruction():
            return rows
        self.assertEqual(tool_with_instruction(), jdogo.prompt.instruction_for(body) + "\n" + body)
        prompt = jdogo.compute.format_query_prompt("How many?", rows, mode="compact")
        self.assertIn(body, prompt)

    def test_file_dump_load(self):
        import io
        data = [{"a": 1, "b": "test"}]
        buf = io.StringIO()
        jdogo.dump(data, buf)
        buf.seek(0)
        loaded = jdogo.load(buf)
        item = loaded if isinstance(loaded, dict) else loaded[0]
        self.assertEqual(item["b"], "test")

    def test_security_max_depth_exceeded(self):
        curr = ["leaf"]
        for _ in range(70):
            curr = [curr]
        with self.assertRaises(ValueError) as ctx:
            jdogo.encode(curr)
        self.assertIn("Maximum nesting depth exceeded", str(ctx.exception))

    def test_dumps_never_writes_text_loads_refuses(self):
        curr = "leaf"
        for _ in range(64):
            curr = [curr]
        self.assertEqual(jdogo.decode(jdogo.encode(curr)), curr)
        with self.assertRaises(ValueError):
            jdogo.encode([curr])
        with self.assertRaises(ValueError):
            jdogo.encode({}, mode="nope")
        with self.assertRaises(ValueError):
            jdogo._doc.decode("@id,n\n1|a")

    def test_dumps_loads_round_trip_all_conformance_vectors(self):
        import json, os
        path = os.path.join(os.path.dirname(__file__), "..", "spec", "fixtures", "conformance_encode_vectors.json")
        with open(path) as f:
            vectors = json.load(f)
        for v in vectors:
            self.assertEqual(jdogo.decode(jdogo.encode(v["data"])), v["data"], v["id"])

    def test_security_max_payload_exceeded(self):
        from jdogo._v1 import decode
        big_text = "@id,name\n" + ("1|Alice\n" * 1000)
        with self.assertRaises(ValueError) as ctx:
            decode(big_text, max_payload_bytes=100)
        self.assertIn("Payload size exceeds", str(ctx.exception))

    def test_security_max_collection_exceeded(self):
        from jdogo._v1 import decode
        rows = "@id,name\n" + "\n".join(f"{i}|name" for i in range(10))
        with self.assertRaises(ValueError) as ctx:
            decode(rows, max_collection_size=5)
        self.assertIn("Collection size exceeds maximum allowed rows", str(ctx.exception))

    def test_affixes_with_marker_characters_round_trip(self):
        # A prefix holding '$' was written unquoted and decoded as 'alphaUS-PAY-' (silent data change)
        import jdogo
        for vals in (["$US-PAY-alpha", "$US-PAY-beta", "$US-PAY-gamma"],
                     ["PAY+X-alpha", "PAY+X-beta", "PAY+X-gamma"],
                     ["alpha$x/END", "beta$x/END", "gamma$x/END"],
                     ["alpha^x/END", "beta^x/END", "gamma^x/END"],
                     # middles that look like a null or a repeat mark
                     ["PAY-X-~", "PAY-X-~2", "PAY-X-^", "PAY-X-^", "PAY-X-alpha"],
                     ["~@company.internal", "^@company.internal", "~1@company.internal", "x@company.internal"]):
            rows = [{"a": v} for v in vals]
            self.assertEqual(jdogo.decode(jdogo.encode(rows)), rows, vals)

    def test_shared_suffix_is_hoisted(self):
        import jdogo
        rows = [{"email": f"user{i}@company.internal"} for i in range(6)]
        text = jdogo.encode(rows)
        self.assertIn("$@company.internal", text.split("\n")[0], text)  # Java also lifts the 'user' prefix
        self.assertEqual(jdogo.decode(text), rows)

    def test_constant_lists_are_hoisted_and_rows_stay_independent(self):
        import jdogo
        rows = [{"id": i, "actions": ["s3:Get", "s3:Put"]} for i in range(4)]
        text = jdogo.encode(rows)
        self.assertIn("actions=[s3:Get,s3:Put]", text.splitlines()[0])
        back = jdogo.decode(text)
        self.assertEqual(back, rows)
        back[0]["actions"].append("x")
        self.assertEqual(back[1]["actions"], ["s3:Get", "s3:Put"])

if __name__ == '__main__':
    unittest.main()


class TestEncodeTakesJsonValues(unittest.TestCase):
    """3.0: encode() and optimize() take the JSON data model and refuse anything they would have to change."""

    def test_refused(self):
        import datetime, decimal
        for value in [{1, 2}, frozenset([1]), datetime.date(2026, 1, 2), datetime.datetime(2026, 1, 2),
                      decimal.Decimal("1.10"), b"ab", bytearray(b"x"), 1j, object(), {1: "a"}, {None: 1}, {(1,): 2}]:
            with self.subTest(value=repr(value)):
                with self.assertRaises(jdogo.EncodeError):
                    jdogo.encode(value)
                with self.assertRaises(jdogo.EncodeError):
                    jdogo.optimize(value)

    def test_error_says_where(self):
        with self.assertRaises(jdogo.EncodeError) as ctx:
            jdogo.encode([{"a": [1, {"b": {1}}]}])
        self.assertIn("set at $[0]['a'][1]['b']", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)  # every JDogo error is a ValueError

    def test_tuples_are_lists(self):
        self.assertEqual(jdogo.encode((1, 2)), jdogo.encode([1, 2]))
        self.assertEqual(jdogo.decode(jdogo.encode({"t": (1, (2, 3))})), {"t": [1, [2, 3]]})

    def test_json_values_unchanged(self):
        value = {"s": "x", "i": 2 ** 70, "f": 1.5, "b": True, "n": None, "l": [1, {"k": []}]}
        self.assertEqual(jdogo.decode(jdogo.encode(value)), value)
        self.assertEqual(jdogo.encode(float("nan")), "null")  # as JSON.stringify writes it
