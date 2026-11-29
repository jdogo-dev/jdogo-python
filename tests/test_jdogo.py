"""
Tests for JDogo Python SDK.
"""

import unittest
import jdogo

class TestJDogoPython(unittest.TestCase):

    def test_compact_roundtrip_list_of_dicts(self):
        data = [
            {"id": 1, "name": "Alice", "score": 95.5, "active": True},
            {"id": 2, "name": "Bob", "score": 88.0, "active": False},
            {"id": 3, "name": "Charlie", "score": 72.3, "active": True}
        ]
        compact_str = jdogo.dumps(data)
        # dumps writes the document format, the same text as doc_encode and Java's DocCodec
        self.assertEqual(compact_str, jdogo.doc_encode(data))
        self.assertTrue(compact_str.startswith("@id,name,score,active\n"), compact_str)  # steps only from 4 rows, as Java
        self.assertEqual(jdogo.loads(compact_str), data)
        self.assertEqual(jdogo.loads(compact_str)[1]["score"], 88.0)
        # Text written by the 1.x format still loads
        v1 = jdogo.dumps(data, mode="v1")
        self.assertIn("1|Alice|95.5|true", v1)
        self.assertEqual(jdogo.loads(v1)[2]["name"], "Charlie")
        
        decoded = jdogo.loads(compact_str)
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
        compact_str = jdogo.dumps(data)
        self.assertIn("Line1\\nLine2", compact_str)
        self.assertEqual(jdogo.loads(compact_str), data)
        self.assertIn("Pipe \\| Test", jdogo.dumps(data, mode="v1"))
        
        decoded = jdogo.loads(compact_str)
        item = decoded if isinstance(decoded, dict) else decoded[0]
        self.assertEqual(item["title"], "Pipe | Test")
        self.assertEqual(item["desc"], "Line1\nLine2")

    def test_empty_and_nulls(self):
        self.assertEqual(jdogo.dumps([]), "[]")
        self.assertEqual(jdogo.loads("[]"), [])
        self.assertEqual(jdogo.loads("@empty[]"), [])  # 1.x text
        self.assertEqual(jdogo.dumps([], mode="v1"), "@empty[]")
        self.assertIsNone(jdogo.loads(jdogo.dumps(None)))
        self.assertIsNone(jdogo.loads("null"))
        self.assertIsNone(jdogo.loads("~"))

    def test_typed_roundtrip(self):
        data = [
            {"id": 100, "name": "Eve", "balance": 1250.75}
        ]
        typed_str = jdogo.dumps(data, mode="typed")
        self.assertTrue(typed_str.startswith("!JDOGO/2 @doc\n"))  # the same envelope as the Java SDK
        # The older '@mode TYPED' layout is still read
        old = "!JDOGO/2 @mode TYPED\n@fields id:int32,name:string,balance:float64\n100|Eve|1250.75\n101|Bo|2.5"
        self.assertEqual(jdogo.loads(old), data + [{"id": 101, "name": "Bo", "balance": 2.5}])
        
        decoded = jdogo.loads(typed_str)
        item = decoded if isinstance(decoded, dict) else decoded[0]
        self.assertEqual(item["name"], "Eve")
        self.assertEqual(item["id"], 100)
        self.assertEqual(item["balance"], 1250.75)

    def test_optimizer_savings(self):
        data = [
            {"user_id": i, "username": f"user_{i}", "email": f"user_{i}@example.com", "role": "admin"}
            for i in range(10)
        ]
        savings = jdogo.calculate_savings(data)
        self.assertGreater(savings["token_reduction_pct"], 10.0)
        self.assertGreater(savings["byte_reduction_pct"], 10.0)
        self.assertEqual(jdogo.loads(savings["jdogo_payload"]), data)   # the 2.x document, lossless
        self.assertNotIn("|", savings["jdogo_payload"])

    def test_optimize_prompt(self):
        data = [{"id": 1, "task": "analyze metrics"}]
        template = "Please execute the following tasks: {{data}}"
        result = jdogo.optimize_prompt(template, data)
        payload = jdogo.dumps(data)
        # The 2.x document, with the instruction that describes it (not the 1.x pipe-format one)
        self.assertTrue(result.startswith(jdogo.instruction_for(payload)))
        self.assertIn(payload, result)
        self.assertNotIn(jdogo.JDOGO_LLM_INSTRUCTION, result)
        # mode="v1" still gives the old format with its own instruction
        old = jdogo.optimize_prompt(template, data, mode="v1")
        self.assertIn(jdogo.JDOGO_LLM_INSTRUCTION, old)
        self.assertIn("1|analyze metrics", old)

    def test_tool_helpers_write_2x(self):
        rows = [{"id": i, "task": "analyze"} for i in range(3)]
        call = jdogo.wrap_tool_call("search", rows)
        self.assertEqual(jdogo.loads(call.split("\n", 1)[1]), rows)

        @jdogo.jdogo_tool
        def tool():
            return rows
        body = jdogo.dumps(rows)
        self.assertEqual(tool(), body)

        @jdogo.jdogo_tool(include_instruction=True)
        def tool_with_instruction():
            return rows
        self.assertEqual(tool_with_instruction(), jdogo.instruction_for(body) + "\n" + body)
        prompt = jdogo.format_query_prompt("How many?", rows, mode="compact")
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
            jdogo.dumps(curr)
        self.assertIn("Maximum recursion depth exceeded", str(ctx.exception))

    def test_dumps_never_writes_text_loads_refuses(self):
        curr = "leaf"
        for _ in range(64):
            curr = [curr]
        self.assertEqual(jdogo.loads(jdogo.dumps(curr)), curr)
        with self.assertRaises(ValueError):
            jdogo.dumps([curr])
        with self.assertRaises(ValueError):
            jdogo.dumps({}, mode="nope")
        with self.assertRaises(ValueError):
            jdogo.loads("@id,n\n1|a", format="doc")

    def test_dumps_loads_round_trip_all_conformance_vectors(self):
        import json, os
        path = os.path.join(os.path.dirname(__file__), "..", "spec", "fixtures", "conformance_encode_vectors.json")
        with open(path) as f:
            vectors = json.load(f)
        for v in vectors:
            self.assertEqual(jdogo.loads(jdogo.dumps(v["data"])), v["data"], v["id"])

    def test_security_max_payload_exceeded(self):
        from jdogo.compact import decode
        big_text = "@id,name\n" + ("1|Alice\n" * 1000)
        with self.assertRaises(ValueError) as ctx:
            decode(big_text, max_payload_bytes=100)
        self.assertIn("Payload size exceeds", str(ctx.exception))

    def test_security_max_collection_exceeded(self):
        from jdogo.compact import decode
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
            self.assertEqual(jdogo.loads(jdogo.dumps(rows)), rows, vals)

    def test_shared_suffix_is_hoisted(self):
        import jdogo
        rows = [{"email": f"user{i}@company.internal"} for i in range(6)]
        text = jdogo.dumps(rows)
        self.assertIn("$@company.internal", text.split("\n")[0], text)  # Java also lifts the 'user' prefix
        self.assertEqual(jdogo.loads(text), rows)

    def test_constant_lists_are_hoisted_and_rows_stay_independent(self):
        import jdogo
        rows = [{"id": i, "actions": ["s3:Get", "s3:Put"]} for i in range(4)]
        text = jdogo.dumps(rows)
        self.assertIn("actions=[s3:Get,s3:Put]", text.splitlines()[0])
        back = jdogo.loads(text)
        self.assertEqual(back, rows)
        back[0]["actions"].append("x")
        self.assertEqual(back[1]["actions"], ["s3:Get", "s3:Put"])

if __name__ == '__main__':
    unittest.main()
