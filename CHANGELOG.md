# Changelog

All notable changes to the Python implementation. The format itself is versioned in [jdogo-spec](https://github.com/khaledmos3ad/jdogo-spec).

## [Unreleased]

## [2.1.0] - 2026-11-29
Implements spec 2.1.
- `optimize()`: sends JDogo or JSON, whichever costs fewer tokens once the model's instruction is counted, never a lossy format; returns a receipt with the measurements.
- `ask()` returns the expression, the rows it used (`row_refs`) and an independent `check`; `run_compute(..., with_refs=True)` and `verify_result` for direct use.
- Reading: text is read as 1.x only when it carries a 1.x marker; other malformed text is an error. A leading byte-order mark is ignored; whitespace between values is ignored, as in JSON.
- Numbers: NaN and Infinity are written as `null`, out-of-range numbers are rejected, as in Java and TypeScript.
- Context sync (experimental): snapshots, deltas and signed envelopes, byte for byte with Java and TypeScript.
- `jdogo.providers`: run OpenAI and Anthropic tool calls and return the exact SDK messages.
- Helpers (`optimize_prompt`, `wrap_tool_call`, `calculate_savings`, `@jdogo_tool`) write 2.x text with the instruction that describes it; 1.x only with `mode="v1"`.

## [2.0.0] - 2026-11-19
The 2.x document format: one header, rows of values, column forms for steps, prefixes, suffixes, constants, dictionaries and nested objects.
