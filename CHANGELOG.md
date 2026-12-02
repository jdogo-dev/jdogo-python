# Changelog

All notable changes to the Python implementation. The format itself is versioned in [jdogo-spec](https://github.com/jdogo-dev/jdogo-spec).

## [Unreleased]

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
