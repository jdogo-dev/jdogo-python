import unittest
import io
import sys
import json
import os
import tempfile
from jdogo.cli import build_parser
from jdogo.ai import get_system_prompt_header, wrap_tool_output, compress_context

class TestCliAndAi(unittest.TestCase):

    def test_system_prompt_header(self):
        header = get_system_prompt_header()
        self.assertIn("FORMAT SPECIFICATION: JDOGO", header)
        self.assertIn("@col1,col2,col3", header)

    def test_wrap_tool_output(self):
        data = [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]
        out = wrap_tool_output(data)
        self.assertIn("@id,name", out)
        self.assertIn("1|Alice", out)
        self.assertIn("2|Bob", out)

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
        self.assertIn("[CONTEXT DATA]:", ctx)
        self.assertIn("Doc1|Alpha", ctx)

        ctx_auto = compress_context(docs, mode="auto")
        self.assertIn("[CONTEXT DATA]:", ctx_auto)
        self.assertIn("@title,snippet", ctx_auto)
        self.assertIn("Doc1,Alpha", ctx_auto)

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
            self.assertIn("Tokyo|14000000", jdogo_content)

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

if __name__ == "__main__":
    unittest.main()
