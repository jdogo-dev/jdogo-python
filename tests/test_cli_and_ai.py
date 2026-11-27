import unittest
import io
import sys
import json
import os
import tempfile
from jdogo.cli import build_parser
from jdogo.ai import (
    get_system_prompt_header, wrap_tool_output, compress_context,
    format_query_prompt, parse_grounded_answer
)

class TestCliAndAi(unittest.TestCase):

    def test_system_prompt_header(self):
        header = get_system_prompt_header()
        self.assertIn("FORMAT SPECIFICATION: JDOGO", header)
        self.assertIn("@col1,col2,col3", header)

    def test_wrap_tool_output(self):
        data = [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]
        # Default: the prompt layout measured in live runs, with its instruction
        out = wrap_tool_output(data)
        self.assertIn("@id,name", out)
        self.assertIn("1,Alice", out)
        self.assertIn("Data (2 rows):", out)
        # The old pipe format only when asked for
        out_v1 = wrap_tool_output(data, mode="v1")
        self.assertIn("1|Alice", out_v1)
        self.assertIn("2|Bob", out_v1)

        out_auto = wrap_tool_output(data, mode="auto")
        self.assertIn("@id,name", out_auto)
        self.assertIn("1,Alice", out_auto)
        self.assertIn("2,Bob", out_auto)

    def test_wrap_tool_output_truncation(self):
        data = [{"id": i, "desc": f"Large description number {i} with more text"} for i in range(100)]
        out = wrap_tool_output(data, max_tokens=20)
        self.assertIn("TRUNCATED", out)

        out_auto = wrap_tool_output(data, max_tokens=20, mode="auto")
        self.assertIn("TRUNCATED", out_auto)
        self.assertIn("@id,desc", out_auto)

    def test_compress_context(self):
        docs = [{"title": "Doc1", "snippet": "Alpha"}, {"title": "Doc2", "snippet": "Beta"}]
        ctx = compress_context(docs)
        self.assertIn("Doc1,Alpha", ctx)
        self.assertIn("Data (2 rows):", ctx)
        ctx_doc = compress_context(docs, mode="compact")
        self.assertIn("[CONTEXT DATA]:", ctx_doc)
        self.assertIn("Doc1,Alpha", ctx_doc)
        self.assertIn("Doc1|Alpha", compress_context(docs, mode="v1"))

        ctx_auto = compress_context(docs, mode="auto")
        self.assertIn("Data (2 rows):", ctx_auto)
        self.assertIn("@title,snippet", ctx_auto)
        self.assertIn("Doc1,Alpha", ctx_auto)

    def test_format_query_prompt(self):
        data = [{"id": 1, "name": "Alice", "active": True}, {"id": 2, "name": "Bob", "active": False}]
        q_count = "How many active users are there? Respond with only the count."

        # Default call (grounded=False)
        default_prompt = format_query_prompt(q_count, data)
        self.assertIn("Respond with only the count", default_prompt)

        # Grounded call
        grounded_prompt = format_query_prompt(q_count, data, mode="auto", grounded=True)
        self.assertIn("Data (2 rows):", grounded_prompt)
        self.assertIn("@id,name,active", grounded_prompt)
        self.assertIn("First list the id of every matching row, separated by commas. Then write a final line exactly: Count: <number>", grounded_prompt)
        self.assertNotIn("Respond with only the count", grounded_prompt)

        # Byte-identical data block
        data_ungrounded = default_prompt[:default_prompt.index("\n\nQuestion:")]
        data_grounded = grounded_prompt[:grounded_prompt.index("\n\nQuestion:")]
        self.assertEqual(data_ungrounded, data_grounded)

        # Edge-case questions
        self.assertIn("Count: <number>", format_query_prompt("How many orders were paid?", data, grounded=True))
        self.assertIn("Count: <number>", format_query_prompt("How many users are valid?", data, grounded=True))
        self.assertIn("Count: <number>", format_query_prompt("Count the FAILED transactions.", data, grounded=True))
        self.assertIn("Count: <number>", format_query_prompt("Number of items in Hardware?", data, grounded=True))
        self.assertNotIn("Count: <number>", format_query_prompt("What is the phone number of user 1?", data, grounded=True))
        self.assertNotIn("Count: <number>", format_query_prompt("What is the order number of the last row?", data, grounded=True))
        self.assertNotIn("Count: <number>", format_query_prompt("Which users are in Legal?", data, grounded=True))
        self.assertNotIn("Count: <number>", format_query_prompt("List the ids of users in Legal.", data, grounded=True))

        # Ground max rows
        large_users = [{"id": i + 1, "name": f"User_{i}"} for i in range(201)]
        self.assertNotIn("Count: <number>", format_query_prompt(q_count, large_users, grounded=True))

        # Table without id
        no_id_data = [{"name": "Alpha", "val": 1}, {"name": "Beta", "val": 2}]
        self.assertNotIn("Count: <number>", format_query_prompt(q_count, no_id_data, grounded=True))

        # Explicit id_column
        custom_id_data = [{"sku": "SKU-1", "val": 1}, {"sku": "SKU-2", "val": 2}]
        self.assertIn("First list the sku of every matching row", format_query_prompt(q_count, custom_id_data, grounded=True, id_column="sku"))
        with self.assertRaises(ValueError):
            format_query_prompt(q_count, custom_id_data, grounded=True, id_column="missing")

        # Parser tests
        p1 = parse_grounded_answer("**Count: 7**")
        self.assertEqual(p1["count"], 7)

        p2 = parse_grounded_answer("TX_1, TX_2\nCount: 2")
        self.assertEqual(p2["ids"], ["TX_1", "TX_2"])
        self.assertTrue(p2["consistent"])

        p3 = parse_grounded_answer("TX_1, TX_2\nCount: 3")
        self.assertEqual(p3["count"], 3)
        self.assertFalse(p3["consistent"])

        p4 = parse_grounded_answer("I think 5")
        self.assertIsNone(p4["count"])

        p5 = parse_grounded_answer("Matching IDs: TX_1, TX_2\n\nCount: 2")
        self.assertEqual(p5["ids"], ["TX_1", "TX_2"])
        self.assertTrue(p5["consistent"])

        # Fix 1: Question-aware encoding byte-for-byte parity with format_prompt
        from jdogo.legible import encode_legible_keys, format_prompt
        people = [
            {"id": i, "email": f"person{chr(ord('a') + i % 26)}{i}@acme.io"}
            for i in range(1, 31)
        ]
        q_quoted = "Find the person where email is persone4@acme.io. What is their id?"
        self.assertNotEqual(encode_legible_keys(people), encode_legible_keys(people, q_quoted))
        self.assertEqual(format_query_prompt(q_quoted, people, grounded=False), format_prompt(people, q_quoted))

    def test_grounding_conformance_vectors(self):
        vectors_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "grounding_vectors.json")
        if not os.path.exists(vectors_path):
            vectors_path = "grounding_vectors.json"
        self.assertTrue(os.path.exists(vectors_path), f"grounding_vectors.json not found at {vectors_path}")
        with open(vectors_path, "r", encoding="utf-8") as f:
            vectors = json.load(f)
        self.assertGreater(len(vectors), 0)

        for vec in vectors:
            name = vec.get("name")
            if "answer_text" in vec:
                res = parse_grounded_answer(vec["answer_text"])
                expected = vec["parsed"]
                self.assertEqual(res["count"], expected["count"], f"{name} count")
                self.assertEqual(res["ids"], expected["ids"], f"{name} ids")
                self.assertEqual(res["consistent"], expected["consistent"], f"{name} consistent")
            elif "error" in vec:
                opts = vec.get("options", {})
                with self.assertRaises(ValueError, msg=f"{name} should raise ValueError"):
                    format_query_prompt(
                        vec["question"],
                        vec["data"],
                        grounded=opts.get("grounded", False),
                        id_column=opts.get("id_column"),
                        ground_max_rows=opts.get("ground_max_rows", 200),
                    )
            else:
                opts = vec.get("options", {})
                prompt = format_query_prompt(
                    vec["question"],
                    vec["data"],
                    grounded=opts.get("grounded", False),
                    id_column=opts.get("id_column"),
                    ground_max_rows=opts.get("ground_max_rows", 200),
                )
                self.assertEqual(prompt, vec["prompt"], f"{name} prompt mismatch")

    def test_cli_compact_and_decode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_file = os.path.join(tmpdir, "data.json")
            data = [{"city": "Tokyo", "pop": 14000000}, {"city": "Cairo", "pop": 10000000}]
            with open(in_file, "w", encoding="utf-8") as f:
                json.dump(data, f)

            out_file = os.path.join(tmpdir, "data.jdogo")
            parser = build_parser()

            # Compact
            args = parser.parse_args(["compact", in_file, "-o", out_file])
            self.assertEqual(args.func(args), 0)

            with open(out_file, "r", encoding="utf-8") as f:
                jdogo_content = f.read()
            self.assertIn("@city,pop", jdogo_content)
            self.assertIn("Tokyo,14000000", jdogo_content)  # 2.x document

            # Decode
            dec_file = os.path.join(tmpdir, "decoded.json")
            args_dec = parser.parse_args(["decode", out_file, "-o", dec_file])
            self.assertEqual(args_dec.func(args_dec), 0)

            with open(dec_file, "r", encoding="utf-8") as f:
                decoded_data = json.load(f)
            self.assertEqual(decoded_data, data)

    def test_cli_stats(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_file = os.path.join(tmpdir, "stats.json")
            data = [{"model": f"v-{i}", "val": i * 10} for i in range(20)]
            with open(in_file, "w", encoding="utf-8") as f:
                json.dump(data, f)

            parser = build_parser()
            args = parser.parse_args(["stats", in_file])
            
            saved_stdout = sys.stdout
            try:
                sys.stdout = io.StringIO()
                self.assertEqual(args.func(args), 0)
                out = sys.stdout.getvalue()
                self.assertIn("JDOGO EFFICIENCY & SAVINGS REPORT", out)
                self.assertIn("PROJECTED ANNUAL LLM INFERENCE COST REDUCTION", out)
            finally:
                sys.stdout = saved_stdout

    def test_cli_diff(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = os.path.join(tmpdir, "f1.json")
            f2 = os.path.join(tmpdir, "f2.json")
            f3 = os.path.join(tmpdir, "f3.json")

            data1 = [{"k": 1, "v": "a"}]
            data2 = [{"k": 1, "v": "a"}]
            data3 = [{"k": 2, "v": "b"}]

            with open(f1, "w", encoding="utf-8") as f:
                json.dump(data1, f)
            with open(f2, "w", encoding="utf-8") as f:
                json.dump(data2, f)
            with open(f3, "w", encoding="utf-8") as f:
                json.dump(data3, f)

            parser = build_parser()
            args_same = parser.parse_args(["diff", f1, f2])
            self.assertEqual(args_same.func(args_same), 0)

            args_diff = parser.parse_args(["diff", f1, f3])
            self.assertEqual(args_diff.func(args_diff), 1)

    def test_cli_gbnf(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_file = os.path.join(tmpdir, "schema.json")
            data = [{"title": "War and Peace", "pages": 1225}]
            with open(in_file, "w", encoding="utf-8") as f:
                json.dump(data, f)

            out_grammar = os.path.join(tmpdir, "grammar.gbnf")
            parser = build_parser()
            args = parser.parse_args(["gbnf", in_file, "-o", out_grammar])
            self.assertEqual(args.func(args), 0)

            with open(out_grammar, "r", encoding="utf-8") as f:
                gbnf = f.read()
            self.assertIn("root ::=", gbnf)
            self.assertIn("@title,pages", gbnf)

    def test_cli_schemacard_and_eval(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_file = os.path.join(tmpdir, "table.json")
            data = [
                {"dept": "Engineering", "salary": 150000, "active": True},
                {"dept": "Sales", "salary": 90000, "active": False},
                {"dept": "Engineering", "salary": 120000, "active": True}
            ]
            with open(in_file, "w", encoding="utf-8") as f:
                json.dump(data, f)

            parser = build_parser()

            # Test schemacard
            args_card = parser.parse_args(["schemacard", in_file])
            saved_stdout = sys.stdout
            try:
                sys.stdout = io.StringIO()
                self.assertEqual(args_card.func(args_card), 0)
                out = sys.stdout.getvalue()
                self.assertIn("Table: 3 rows", out)
                self.assertIn("dept", out)
                self.assertIn("salary", out)
            finally:
                sys.stdout = saved_stdout

            # Test eval
            args_eval = parser.parse_args(["eval", "sum(salary) where active = true", in_file])
            saved_stdout = sys.stdout
            try:
                sys.stdout = io.StringIO()
                self.assertEqual(args_eval.func(args_eval), 0)
                out = sys.stdout.getvalue().strip()
                self.assertEqual(float(out), 270000.0)
            finally:
                sys.stdout = saved_stdout

if __name__ == "__main__":
    unittest.main()
