"""
Universal JDogo Command Line Interface (CLI).
Provides compact, decode, stats, diff, and gbnf commands.
"""

import sys
import os
import argparse
import json
from typing import Any, List, Dict, Optional

from .compact import encode as compact_encode, decode as compact_decode
from .typed import encode as typed_encode, decode as typed_decode
from .doc import encode as doc_encode, decode as doc_decode
from .optimizer import estimate_tokens, calculate_savings

from . import __version__ as CLI_VERSION  # one version, in jdogo/__init__.py

def loads(s: str) -> Any:
    # Same reader as jdogo.loads: typed, 2.x documents, then the 1.x format as a fallback.
    from . import loads as _loads
    return _loads(s)


def _encode(data: Any, mode: str) -> str:
    from . import dumps as _dumps
    return _dumps(data, mode="compact" if mode == "doc" else mode)

def _read_input(path: Optional[str]) -> str:
    if not path or path == "-":
        return sys.stdin.read()
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def _write_output(content: str, out_path: Optional[str]):
    if not out_path or out_path == "-":
        sys.stdout.write(content)
        if not content.endswith("\n"):
            sys.stdout.write("\n")
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)

def cmd_compact(args):
    raw = _read_input(args.file)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # maybe already jdogo or invalid json, try loads
        try:
            data = loads(raw)
        except Exception:
            data = raw

    mode = "readable" if args.readable else args.mode.lower()
    res = _encode(data, mode)

    _write_output(res, args.output)
    return 0

def cmd_decode(args):
    raw = _read_input(args.file)
    data = loads(raw)
    indent = args.indent if args.indent >= 0 else None
    res = json.dumps(data, indent=indent, ensure_ascii=False)
    _write_output(res, args.output)
    return 0

def cmd_stats(args):
    raw = _read_input(args.file)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = loads(raw)

    json_str = json.dumps(data, indent=2, ensure_ascii=False)
    jdogo_compact = _encode(data, "compact")
    jdogo_typed = _encode(data, "typed")

    json_bytes = len(json_str.encode("utf-8"))
    compact_bytes = len(jdogo_compact.encode("utf-8"))
    typed_bytes = len(jdogo_typed.encode("utf-8"))

    json_tok = estimate_tokens(json_str)
    comp_tok = estimate_tokens(jdogo_compact)
    type_tok = estimate_tokens(jdogo_typed)

    comp_byte_sav = ((json_bytes - compact_bytes) / max(1, json_bytes)) * 100
    comp_tok_sav = ((json_tok - comp_tok) / max(1, json_tok)) * 100

    type_byte_sav = ((json_bytes - typed_bytes) / max(1, json_bytes)) * 100
    type_tok_sav = ((json_tok - type_tok) / max(1, json_tok)) * 100

    # Model token pricing references:
    # GPT-4o input: $2.50 / 1M tokens ($0.0000025 / token)
    # Claude 3.5 Sonnet: $3.00 / 1M tokens ($0.0000030 / token)
    tok_diff = json_tok - comp_tok
    usd_saved_per_100k_req = (tok_diff * 100000 * 2.50) / 1000000.0
    usd_saved_per_1m_req = (tok_diff * 1000000 * 2.50) / 1000000.0

    print("=" * 66)
    print("                JDOGO EFFICIENCY & SAVINGS REPORT                 ")
    print("=" * 66)
    print(f" Target File       : {args.file or '<stdin>'}")
    print(f" Record Count      : {len(data) if isinstance(data, list) else 1}")
    print("-" * 66)
    print(f" {'Format':<16} | {'Bytes':<10} | {'Tokens (est)':<14} | {'Savings %':<12}")
    print("-" * 66)
    print(f" {'JSON (indented)':<16} | {json_bytes:<10} | {json_tok:<14} | {'0.0%':<12}")
    print(f" {'JDogo Typed':<16} | {typed_bytes:<10} | {type_tok:<14} | {f'{type_tok_sav:.1f}% tok':<12}")
    print(f" {'JDogo Compact':<16} | {compact_bytes:<10} | {comp_tok:<14} | {f'{comp_tok_sav:.1f}% tok':<12}")
    print("=" * 66)
    print(" PROJECTED ANNUAL LLM INFERENCE COST REDUCTION (at $2.50/M tokens):")
    print(f"  • At 100,000 requests/mo  : ${usd_saved_per_100k_req * 12:,.2f} / year")
    print(f"  • At 1,000,000 requests/mo: ${usd_saved_per_1m_req * 12:,.2f} / year")
    print("=" * 66)
    return 0

def cmd_diff(args):
    f1_raw = _read_input(args.file1)
    f2_raw = _read_input(args.file2)

    try:
        d1 = json.loads(f1_raw)
    except Exception:
        d1 = loads(f1_raw)

    try:
        d2 = json.loads(f2_raw)
    except Exception:
        d2 = loads(f2_raw)

    print(f"Comparing File 1 [{args.file1}] and File 2 [{args.file2}]...")
    
    t1 = type(d1).__name__
    t2 = type(d2).__name__
    if t1 != t2:
        print(f"Type mismatch: File 1 is {t1}, File 2 is {t2}")
        return 1

    if isinstance(d1, list) and isinstance(d2, list):
        print(f"Row count: File 1 has {len(d1)} rows, File 2 has {len(d2)} rows")
        if d1 == d2:
            print("Status: 100% IDENTICAL content.")
            return 0
        else:
            print("Status: Structural differences detected in row contents.")
            return 1
    elif isinstance(d1, dict) and isinstance(d2, dict):
        keys1 = set(d1.keys())
        keys2 = set(d2.keys())
        added = keys2 - keys1
        removed = keys1 - keys2
        if added:
            print(f"Added keys in file 2: {sorted(added)}")
        if removed:
            print(f"Removed keys from file 1: {sorted(removed)}")
        if d1 == d2:
            print("Status: 100% IDENTICAL content.")
            return 0
        else:
            print("Status: Key/value discrepancies detected.")
            return 1
    else:
        if d1 == d2:
            print("Status: 100% IDENTICAL.")
            return 0
        else:
            print(f"Values differ: {d1} vs {d2}")
            return 1

def cmd_gbnf(args):
    """
    Generates a llama.cpp GBNF grammar forcing the LLM to emit valid JDogo
    matching the schema of the provided sample document.
    """
    raw = _read_input(args.file)
    try:
        data = json.loads(raw)
    except Exception:
        data = loads(raw)

    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        cols = ["value"]
    else:
        cols = list(data[0].keys())

    # 2.x document rows: cells separated by ",", text that needs it in JSON-style quotes
    header = ",".join(json.dumps(c)[1:-1] for c in cols)
    grammar = f"""# JDogo GBNF Grammar (Schema: {", ".join(cols)})
root ::= header "\\n" rows "\\n"?
header ::= "@{header}"
rows ::= row ("\\n" row)*
row ::= { ' "," '.join(["value" for _ in cols]) }
value ::= plain | quoted | ""
plain ::= [^,\\n\\r"\\[\\]{{}};]+
quoted ::= "\\"" ([^"\\\\\\r\\n] | "\\\\" [^\\r\\n])* "\\""
"""
    _write_output(grammar, args.output)
    return 0

def cmd_schemacard(args):
    raw = _read_input(args.file)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        try:
            data = loads(raw)
        except Exception:
            data = raw
    from .compute import generate_schema_card
    card = generate_schema_card(data)
    _write_output(card, args.output)
    return 0

def cmd_eval(args):
    raw = _read_input(args.file)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        try:
            data = loads(raw)
        except Exception:
            data = raw
    from .compute import run_compute
    res = run_compute(args.expression, data)
    if res.get("ok"):
        _write_output(str(res.get("value")), args.output)
        return 0
    else:
        sys.stderr.write(f"Compute Error: {res.get('error')}\n")
        return 1

def build_parser():
    parser = argparse.ArgumentParser(
        prog="jdogo",
        description="JDogo CLI: Ultra-compact, LLM-optimized serialization and context management."
    )
    parser.add_argument("-v", "--version", action="version", version=f"JDogo CLI v{CLI_VERSION}")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # compact
    p_comp = subparsers.add_parser("compact", help="Encode JSON to JDogo compact string")
    p_comp.add_argument("file", nargs="?", default="-", help="Input file (defaults to stdin)")
    p_comp.add_argument("-o", "--output", default=None, help="Output file (defaults to stdout)")
    p_comp.add_argument("-m", "--mode", default="compact", choices=["compact", "readable", "typed", "v1", "doc"],
                        help="compact (default, 2.x document), readable, typed, or v1 (the old 1.x format)")
    p_comp.add_argument("-r", "--readable", action="store_true", help="Same as --mode readable")
    p_comp.set_defaults(func=cmd_compact)

    # decode
    p_dec = subparsers.add_parser("decode", help="Decode JDogo string to JSON")
    p_dec.add_argument("file", nargs="?", default="-", help="Input file (defaults to stdin)")
    p_dec.add_argument("-o", "--output", default=None, help="Output file (defaults to stdout)")
    p_dec.add_argument("--indent", type=int, default=2, help="JSON indentation level")
    p_dec.set_defaults(func=cmd_decode)

    # schemacard
    p_card = subparsers.add_parser("schemacard", help="Generate a compact JDogo Schema Card from tabular data")
    p_card.add_argument("file", nargs="?", default="-", help="Input file (defaults to stdin)")
    p_card.add_argument("-o", "--output", default=None, help="Output file (defaults to stdout)")
    p_card.set_defaults(func=cmd_schemacard)

    # eval
    p_eval = subparsers.add_parser("eval", help="Execute an AST query expression locally over tabular data")
    p_eval.add_argument("expression", help="Expression to evaluate (e.g. 'sum(salary) where active=true')")
    p_eval.add_argument("file", nargs="?", default="-", help="Input file (defaults to stdin)")
    p_eval.add_argument("-o", "--output", default=None, help="Output file (defaults to stdout)")
    p_eval.set_defaults(func=cmd_eval)

    # stats
    p_stat = subparsers.add_parser("stats", help="Analyze token savings and cost reduction")
    p_stat.add_argument("file", nargs="?", default="-", help="Input file (JSON or JDogo)")
    p_stat.set_defaults(func=cmd_stats)

    # diff
    p_diff = subparsers.add_parser("diff", help="Compare two JDogo or JSON files")
    p_diff.add_argument("file1", help="First file")
    p_diff.add_argument("file2", help="Second file")
    p_diff.set_defaults(func=cmd_diff)

    # gbnf
    p_gbnf = subparsers.add_parser("gbnf", help="Generate GBNF grammar for llama.cpp constrained generation")
    p_gbnf.add_argument("file", nargs="?", default="-", help="Sample input file")
    p_gbnf.add_argument("-o", "--output", default=None, help="Output grammar file")
    p_gbnf.set_defaults(func=cmd_gbnf)

    return parser

def main():
    parser = build_parser()
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(0)
    args = parser.parse_args()
    if hasattr(args, "func"):
        try:
            res = args.func(args)
            sys.stdout.flush()
        except BrokenPipeError:
            # `jdogo compact big.json | head` closed the pipe early: stop quietly. Point stdout
            # at devnull so the interpreter's final flush does not raise again.
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            sys.exit(0)
        sys.exit(res or 0)
    else:
        parser.print_help(sys.stderr)
        sys.exit(0)

if __name__ == "__main__":
    main()
