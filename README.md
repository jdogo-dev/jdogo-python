# JDogo for Python

**Half the tokens. Every value back.**

[![PyPI](https://img.shields.io/pypi/v/jdogo.svg)](https://pypi.org/project/jdogo/)
[![Python](https://img.shields.io/pypi/pyversions/jdogo.svg)](https://pypi.org/project/jdogo/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Docs](https://img.shields.io/badge/docs-jdogo.dev-orange.svg)](https://jdogo.dev/docs/)

JDogo is a compact, lossless text format for structured data, built for language models. It writes your rows as a table, each key once, so a model reads about **half the tokens of JSON**, and `loads()` gives you back **exactly** the value you sent: same types, same numbers, same keys.

```python
import jdogo

text = jdogo.dumps(rows)            # send this to the model
assert jdogo.loads(text) == rows    # every value back, exactly
```

No runtime dependencies. Python 3.9 and newer. **[Try it on your own data in the playground →](https://jdogo.dev/playground)**

## Why JDogo

| | Measured |
|---|---|
| **Fewer tokens** | −53% prompt tokens against JSON, −30% against TOON, on 60 production payloads (o200k tokenizer) |
| **Lossless** | 200 of 200 round trips exact, including the torture cases (TOON: 192, Avro: 161) |
| **Exact answers** | 150 of 150 counting questions right with `ask()`, against 74 when the model reads the rows itself |
| **Safe to adopt** | Any JSON is valid JDogo, so readers accept both and you can switch one service at a time |

How each number was measured: [jdogo.dev/benchmarks](https://jdogo.dev/benchmarks).

## Install

```bash
pip install jdogo
```

For exact token counts in `optimize()`, also install `tiktoken`; without it, counts are estimated (within about 15%). pandas is optional and only used by the DataFrame helpers.

## Quick start

```python
import jdogo

orders = [{"id": 1001 + i, "customer": f"Customer {i % 3}",
           "status": ["shipped", "pending"][i % 2], "total": 20 + 5 * i} for i in range(6)]

text = jdogo.dumps(orders)
print(text)
assert jdogo.loads(text) == orders
```

```text
@id+,customer,status,total
1001,Customer 0,shipped,20
1,Customer 1,pending,25
1,Customer 2,shipped,30
1,Customer 0,pending,35
1,Customer 1,shipped,40
1,Customer 2,pending,45
```

The header names each column once. `id+` stores the step between rows instead of every id.

### Send whichever format is cheaper

```python
text, receipt = jdogo.optimize(rows)
receipt["chosen"]        # "jdogo" (or "json" when that is cheaper)
receipt["savedPercent"]  # 58.7
```

`optimize()` counts the short instruction a model needs to read JDogo, and sends plain JSON when that is cheaper (for a row or two). It never sends a format that does not decode back to your data, and the receipt shows every measurement.

### Exact answers with `ask()`

Models are good at understanding a question and bad at counting rows. `ask()` splits the work: the model writes a short expression, and JDogo computes the answer locally over every row.

```python
res = jdogo.ask("How many orders are pending?", orders, llm=call_model)

res.answer      # 3
res.expression  # count where status = "pending"
res.row_refs    # [1002, 1004, 1006]  the rows behind the answer
res.check       # "passed": a second, independent evaluator agrees
```

`call_model` is any function that takes a prompt and returns the model's text: OpenAI, Anthropic, a local model.

## What's included

| Area | API |
|---|---|
| Encode and decode | `dumps`, `loads`, `iter_decode` |
| Prompts | `optimize`, `format_query_prompt`, `instruction_for` |
| Grounded answers | `ask` (group-by, top N, rank, percent and median with `allow_group_by=True`) |
| Agents | `@jdogo_tool`, `jdogo.providers` (OpenAI and Anthropic tool calls) |
| Web | `JDogoFastAPIMiddleware`, `jdogo_flask_response` (`Accept: application/jdogo`) |
| Data | `from_dataframe`, `to_dataframe`, the `df.jdogo` accessor |
| Streaming | `JDogoStreamReader`, `JDogoStreamWriter` |
| Context sync (experimental) | `jdogo.context`: versioned snapshots, deltas, HMAC-signed envelopes |

### Command line

```bash
jdogo compact data.json      # JSON to JDogo
jdogo decode data.jdogo      # JDogo to JSON
jdogo stats data.json        # token savings against JSON
jdogo --help                 # also: schemacard, eval, diff, gbnf
```

## One format, three languages

This package implements **JDogo spec 2.1**. It writes the same bytes as the Java and TypeScript implementations, which is checked on every change by shared conformance fixtures and cross-language fuzzing.

| Language | Package |
|---|---|
| Python | `pip install jdogo` |
| TypeScript / JavaScript | `npm install jdogo` |
| Java 17+ | `dev.jdogo:jdogo-core` (Maven Central, coming soon) |

## Learn more

- [Documentation](https://jdogo.dev/docs/): the format, prompts, `ask()`, agents and MCP, streaming
- [Playground](https://jdogo.dev/playground): encode your own data and compare the tokens
- [Benchmarks](https://jdogo.dev/benchmarks): every case, format and measurement
- [Release notes](https://jdogo.dev/docs/release-notes)

## Development

```bash
git clone --recurse-submodules https://github.com/jdogo-dev/jdogo-python
cd jdogo-python
pip install -e .
python -m unittest discover -s tests
```

Contributions are welcome: see [CONTRIBUTING](https://github.com/jdogo-dev/.github/blob/main/CONTRIBUTING.md). Please report security issues privately, as described in [SECURITY](https://github.com/jdogo-dev/.github/blob/main/SECURITY.md).

## License

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
