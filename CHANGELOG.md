# Changelog

All notable changes to the Python implementation. The format itself is versioned in [jdogo-spec](https://github.com/jdogo-dev/jdogo-spec).

## Unreleased

- **`ground()` (count grounding in `format_query_prompt` and `ask()`) no longer slows down on long questions.** The pattern that strips a trailing "respond with only ..." backtracked on long runs of whitespace (Python: 12 s on 20,000 spaces). The new pattern gives the same result on every input; the same change is in the TypeScript SDK, where 300,000 random questions were compared and none differ.

## [3.1.1] - 2026-12-25

All 11 JDogo SDKs are released together as 3.1.1, on jdogo-spec `471a217`. The only code change is in jdogo-js (TypeScript / JavaScript).

- No changes in this SDK; it is released so every SDK keeps one version.

## [3.1.0] - 2026-12-24

All 11 JDogo SDKs are released together as 3.1.0, on jdogo-spec `471a217` (218 shared compute cases).

Fixes in `jdogo.compute`: a wrong total can no longer pass the independent check. The same rules as jdogo-js 3.0.3, checked by the new exact-sum cases in `spec/fixtures/compute_vectors.json`.

- **The check is exact for whole numbers.** `verify_result` added with `math.fsum` (a float) and compared within a tolerance, so a rounded total such as `10999999999999988` for eleven times `999999999999999` was `passed`. Whole numbers are now recounted and compared exactly, so it is a `mismatch`.
- **Decimals add as written.** A `sum` with floats adds each value as the decimal it prints as: `0.1 + 0.2` is `0.3` (it was `0.30000000000000004`) and `1e308 + 1e308` is exact. A float total stays a float when a float holds it exactly; otherwise a whole total is an `int` and any other total its digits in a `str`. Sums of `int`s are unchanged.
- **Out-of-range values fail.** `inf` and `nan` in an aggregate return an error ("Value out of range") instead of `inf`. The check reports them as `not checked: value out of range`.
- `avg` divides the exact total, and `median` takes its midpoint without overflowing.
- **Group-by ranks exact totals.** `top`/`bottom`/`rank` group by `sum` or `avg` scored groups with the built-in `sum()`, which adds floats plainly before Python 3.12, so on 3.9 to 3.11 `1e14 + 0.001 - 1e14` (A) lost to `0.0005` (B). Scores now come from the exact total and exact mean, and only exactly equal scores tie.
- Tests run all 218 shared compute cases of jdogo-spec `471a217`.

## [3.0.2] - 2026-12-08

Spec 2.3.2. No output changes: every document is written with the same bytes as 3.0.1.

- **Readable instruction wording** (the same text in Python, TypeScript and Java): the sentence that tells a model how to read a readable or `auto` table names nested columns by their full path (`customer.name`), explains list notes outer list first, and says the table holds every row. The encoded data does not change; prompts that include the instruction do.
- Tests run the shared vectors of spec commit `89e5317` (6 new API cases).

## [3.0.1] - 2026-12-06

Spec 2.3.2. No output changes: every document is written with the same bytes as 3.0.0.

- **Security: expansion limit (spec 2.3.2 section 8).** Column constants, dictionary entries, prefixes, suffixes and `^` cells let a short document stand for far more data: 0.3 MB could read as 10 GB once written out. `decode` now counts what these copy and raises `LimitError` past 50,000,000 characters (`max_expansion`). Stream readers count per row.
- **`decode` and `load` take the limits:** `decode(text, max_depth=64, max_collection=100_000, max_expansion=50_000_000)`, so tables of more than 100,000 rows can be read by raising `max_collection`. A limit error is no longer retried as 1.x text. New constants `jdogo.MAX_COLLECTION` and `jdogo.MAX_EXPANSION`.
- **`StreamReader` reads any number of rows by default;** before, it stopped at 100,000 with a plain `ValueError`. Lists inside a row are still held to 100,000 items, and an explicit `max_collection` still bounds the rows too, as before. `max_expansion` sets the per-row expansion limit. Its errors are now `DecodeError` and `LimitError`, and `StreamWriter`'s are `EncodeError` (all still `ValueError`s).
- **`encode(..., default=...)`**, as in `json.dumps`, and **`jdogo.json_default`** for dataclasses, Pydantic models, `Enum`, dates and times, `Decimal` (a number when exact, otherwise its digits as a string), `UUID`, sets, bytes and paths. Without `default`, other types are still rejected.
- **Faster:** quoted strings are read by the `json` module's C scanner (a 4 MB string decodes in 7 ms instead of 1.1 s), bare tokens and quoting checks use one regex each, ASCII token estimates and number spelling take fast paths. On the 206 shared values encode is 28% faster and decode 13%; a 50,000-row table decodes 40% faster.

## [3.0.0] - 2026-12-05

The stable API. The package root is now the five calls every JDogo SDK shares, and everything else lives in a module that states its stability. The format does not change: spec 2.3.1, the same bytes as 2.4.

- **`encode` and `optimize` take JSON values only** and raise the new `jdogo.EncodeError` (a `JDogoError`, so a `ValueError`) for anything else, naming the type and where it is (`set at $[0]['tags']`). In 2.x and the 3.0 previews a set, date, `Decimal`, bytes or any object was silently written as its `str()`, a tuple as the string `"(1, 2)"`, a `None` key as `null`, and an `int` key crashed. Tuples are now written as lists, as `json.dumps` does. NaN and the infinities are still written `null`. The check adds about 4% to `encode` on a 50,000-row table.
- **Receipt, the same as Java's:** every receipt has `rejected`, the formats that were not offered and why (`does not round-trip` or `encode error`). `optimize(data, token_budget=n)` adds `budgetTokens` and `overBudget` (whether the chosen text, instruction included, fits). The cheapest lossless text is chosen either way.
- **Release hardening:** the publishing job runs in the `release` environment. Add required reviewers and move any publishing secrets there (see the hub's RELEASING.md), so a tag cannot publish without an approval.
- **Stable core:** `encode`, `decode`, `optimize`, `ask`, `on_receipt`, plus `dump` / `load`. `ask` and `AskResult` were missing from `__all__` in 2.x.
- **Modules:** `jdogo.stream`, `jdogo.dataframe` and `jdogo.integrations` (stable), `jdogo.compute` and `jdogo.prompt` (beta), `jdogo.experimental` (context, providers).
- **Types:** `Receipt` (a `TypedDict` with the receipt fields), `OptimizeResult` (was `OptimizationResult`), and the errors `JDogoError`, `DecodeError` and `LimitError`. All are `ValueError` subclasses, so `except ValueError` still catches them.
- **No more 1.x writing:** `mode="v1"` is gone from `encode`, the prompt helpers, the adapters, the HTTP middleware and the CLI, along with `JDOGO_LLM_INSTRUCTION`. Reading 1.x text still works, as spec 2.1 rule 10.3 requires.
- **Keyword-only options:** `encode(data, mode=..., time_deltas=...)` and `optimize(data, model_name=..., mode=...)`. `encode(..., time_deltas=True)` with another mode than `compact` now raises instead of ignoring the option.
- **Unknown modes raise:** `wrap_tool_output`, `compress_context` and `format_query_prompt` refused nothing before and wrote the document for any mode they did not know.
- **Packaging:** the internal modules are private (`jdogo._doc`, `jdogo._legible`, …). The `df.jdogo` pandas accessor is registered by `import jdogo.dataframe`, no longer by `import jdogo`.

### Upgrading from 2.x

| 2.x | 3.0 |
|---|---|
| `dumps(x)`, `doc_encode(x)` | `encode(x)` |
| `loads(s)`, `doc_decode(s)`, `typed_decode(s)` | `decode(s)` |
| `loads(s, format="doc")` | `decode(s)` (it also reads typed and 1.x text) |
| `dumps(x, mode="readable")`, `encode_readable(x)`, `encode_legible_keys(x)` | `encode(x, mode="readable")` |
| `typed_encode(x)`, `dumps(x, mode="typed")` | `encode(x, mode="typed")` |
| `dumps(x, mode="v1")`, `compact_encode`, `compact_decode`, `JDOGO_LLM_INSTRUCTION` | removed (1.x); `decode` still reads 1.x text |
| `OptimizationResult` | `OptimizeResult` |
| `optimize_prompt(template, x)` | `optimize(x).text` in your template, with `jdogo.prompt.instruction_for(text)` when `receipt["chosen"]` is not `"json"` |
| `calculate_savings(x)` | `optimize(x).receipt` (`candidates`, `savedTokens`, `savedPercent`) |
| `wrap_tool_call(name, args)` | `f"tool_call:{name}\n" + encode(args)` |
| `to_columnar_dict(s)`, `to_pandas(s)` | `jdogo.dataframe.to_dataframe(s)` |
| `JDogoStreamReader`, `JDogoStreamWriter`, `iter_decode` | `jdogo.stream.StreamReader`, `StreamWriter`, `iter_decode` |
| `from_dataframe`, `to_dataframe`, `dataframe_to_schema_card`, `register_pandas_accessor` | `jdogo.dataframe.from_dataframe`, `to_dataframe`, `schema_card`, `register_pandas_accessor` |
| `JDogoDocumentCompressor`, `JDogoOutputParser`, `jdogo_tool`, `wrap_tool_function` | `jdogo.integrations.DocumentCompressor`, `OutputParser`, `jdogo_tool`, `wrap_tool_function` |
| `JDogoFastAPIMiddleware`, `jdogo_flask_response`, `jdogo_response` | `jdogo.integrations.FastAPIMiddleware`, `flask_response`, `http_response` |
| `run_compute`, `verify_result`, `ground`, `format_query_prompt`, `format_compute_prompt`, `parse_compute_answer`, `parse_grounded_answer`, `is_count_question`, `COMPUTE_INSTRUCTION`, … | `jdogo.compute.*` (`generate_schema_card` is `jdogo.compute.schema_card`) |
| `estimate_tokens`, `instruction_for`, `format_prompt`, `is_plain_table`, `get_system_prompt_header`, `STANDARD_JDOGO_SYSTEM_PROMPT`, `wrap_tool_output`, `compress_context` | `jdogo.prompt.*` (`encode_legible_keys_dense` is `jdogo.prompt.encode_dense`) |
| `jdogo.context`, `jdogo.providers` | `jdogo.experimental.context`, `jdogo.experimental.providers` |
| `jdogo.doc`, `jdogo.legible`, `jdogo.typed`, `jdogo.compact`, `cli_main` | private |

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
