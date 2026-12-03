# Changelog

All notable changes to the Python implementation. The format itself is versioned in [jdogo-spec](https://github.com/jdogo-dev/jdogo-spec).

## [Unreleased]

## [2.4.0] - 2026-12-03

Implements spec 2.3.0. Every change below comes from the December 2026 model benchmark: 5 current models answered 1,009 questions each, and a held-out set checked the results on data no prompt was tuned on.

- **Identical bytes in every SDK:** the compact writer now gives the same bytes as the other two SDKs on every shared vector: number spelling, `\b` and `\f` escapes, column forms chosen from all rows, the collapse guard, the ditto rule for whole floats, and a UTF-16 token estimate. The hub fuzzers byte-compare tables and re-encode decoded values.
- **Prompt layout:** ISO timestamps stay whole, so a model can compare them with the times a question names. Columns missing from 20% or more of the rows are written as named fields (`@:` hybrid rows). Prefix notes describe the column instead of asking the model to add text. Rows of tables of 20 or more are numbered by default; it helps small models count (Qwen3.8 Flash +5.6 points) and costs 5–10% more tokens. Turn it off with `format_prompt(..., number_rows=False)`.
- **`ask()` (compute):** `is missing` and `is present` tell a missing field from a null one; min and max work on text and timestamps; a nested field can be named by its leaf (`city` for `customer.city`); the schema card counts nulls and missing fields apart; answer-format sentences such as "Respond with only the number" are removed before the model writes its expression. Counting with `ask()`: 250 of 250, against 223 when the model counts the rows.
- **Context for models:** `format_for_model(items)` and `CONTEXT_MODEL_INSTRUCTION` give a model the snapshot and its deltas without hashes and with operations as words. Same accuracy as JSON + JSON Patch (180 of 180) with 17% fewer tokens.
- **Writing tables:** `JDogoOutputParser.get_format_instructions()` gives the exact header and value rules (120 of 120 tables parsed across 6 models).
- **Shared vectors:** compute, legible, grounding (numbered rows), context (`modelView`) and instruction vectors from spec 2.3.0; the `spec/` pin moves to 2.3.0.

## [2.3.0] - 2026-12-03

- **Time columns (spec 2.2), opt-in:** `jdogo.dumps(rows, time_deltas=True)` (or `doc_encode(..., time_deltas=True)`) writes columns of canonical UTC timestamps (`2026-11-01T08:05:51Z`, or with exactly three fraction digits) as `+t` / `+t3` differences in seconds or milliseconds. Decoding gives back the exact strings. Any other value in the column (an offset, a null, a leap second, mixed precision) keeps it as text. Readers on spec 2.1 reject these documents, so turn it on once every reader is on 2.2. Off by default: output is unchanged.
- **Implements spec 2.2.0:** the `spec/` pin moves to 2.2.0, and the shared `time_vectors.json` (26 cases) runs in the test suite, as it does in Java and TypeScript.
- **Optional extras:** `pip install "jdogo[tokens]"` adds `tiktoken` for exact token counts, `jdogo[pandas]` the DataFrame helpers, `jdogo[all]` both.
- **README:** how to install on systems whose Python is managed by the OS (`externally-managed-environment`): a virtual environment, or pipx for the command line.

## [2.2.0] - 2026-12-02

- **`jdogo.on_receipt(listener)`** calls `listener(receipt)` after every `optimize()`, for logging and metrics; it returns a function that removes the listener. Each listener gets its own copy, and a listener that raises is reported with `warnings.warn` instead of breaking `optimize()`. See [Logging and monitoring](https://jdogo.dev/docs/monitoring).

## [2.1.1] - 2026-12-01

- **The CLI stops quietly when its output pipe closes.** `jdogo compact big.json | head` printed a `BrokenPipeError` traceback and exited with 1; it now exits with 0.
- **One version number.** The version lives only in `jdogo/__init__.py`; `pyproject.toml` and `jdogo --version` read it from there.
- **A new README**, which is also the PyPI page: why JDogo with the measured results, a quick start, the full API at a glance, and links to the docs on jdogo.dev. It listed a `cost` command that does not exist; the commands are `compact`, `decode`, `schemacard`, `eval`, `stats`, `diff` and `gbnf`.
- **Releases publish from GitHub Actions** through PyPI Trusted Publishing, with no stored token; re-running a release skips files already on PyPI.

## [2.1.0] - 2026-12-01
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
