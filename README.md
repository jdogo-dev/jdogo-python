# JDogo for Python

[![CI](https://github.com/jdogo-dev/jdogo-python/actions/workflows/ci.yml/badge.svg)](https://github.com/jdogo-dev/jdogo-python/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/jdogo.svg)](https://pypi.org/project/jdogo/)
[![Python](https://img.shields.io/pypi/pyversions/jdogo.svg)](https://pypi.org/project/jdogo/)
[![Spec](https://img.shields.io/badge/spec-2.1-blue.svg)](https://github.com/jdogo-dev/jdogo-spec)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

**JDogo** is a compact, lossless text format for structured data. Sent to a language model, it costs about half the tokens of JSON (−53% on 60 production payloads, measured with o200k), and every value comes back exactly. This is the Python implementation: no runtime dependencies, Python 3.9+.

Website, docs and playground: **[jdogo.dev](https://jdogo.dev)**

## Install

```bash
pip install jdogo
```

Optional: `pip install tiktoken` for exact token counts in `optimize()` (otherwise they are estimated).

## Use

```python
import jdogo

orders = [{"id": 1001 + i, "customer": f"Customer {i % 3}",
           "status": ["shipped", "pending"][i % 2], "total": 20 + 5 * i} for i in range(6)]

text = jdogo.dumps(orders)
assert jdogo.loads(text) == orders      # exactly the same value back
```

```text
@id+,customer,status,total
1001,Customer 0,shipped,20
1,Customer 1,pending,25
1,Customer 2,shipped,30
...
```

The header names each column once; `id+` stores the step between rows instead of each id. Any JSON is also valid JDogo, so readers accept both.

### Send the cheaper format

```python
text, receipt = jdogo.optimize(rows)
# receipt: {"chosen": "jdogo", "reason": "fewest tokens", "savedPercent": 49.2, "tokenizer": "o200k_base (measured)", ...}
```

`optimize()` counts the instruction a model needs to read JDogo and sends JSON when that is cheaper (a row or two). It never sends a format that does not decode back to your data.

### Exact answers with `ask()`

```python
res = jdogo.ask("How many orders are pending?", orders, llm=call_model)
res.answer      # 3
res.expression  # count where status = "pending"
res.row_refs    # [1002, 1004, 1006]
res.check       # "passed": a second, independent evaluator agrees
```

The model writes a short expression; JDogo computes the answer locally over all rows, names the rows it used and checks the result. Counting questions: 150 of 150 right with `ask()`, against 74 when models read the rows themselves.

### More

| | |
|---|---|
| Prompts | `format_query_prompt(question, data)`, `instruction_for(text)` |
| Agents | `@jdogo_tool`, `jdogo.providers` (OpenAI and Anthropic tool calls) |
| Web | `JDogoFastAPIMiddleware`, `jdogo_flask_response` (`Accept: application/jdogo`) |
| Data | `from_dataframe`, `to_dataframe`, the `df.jdogo` accessor |
| Streaming | `JDogoStreamReader`, `JDogoStreamWriter`, `iter_decode` |
| Context sync (experimental) | `jdogo.context`: snapshots, deltas, signed envelopes |
| CLI | `jdogo compact`, `decode`, `cost`, `diff`, `gbnf` |

Full guide: [jdogo.dev/docs](https://jdogo.dev/docs/).

## Compatibility

This package implements **JDogo spec 2.1** ([jdogo-spec](https://github.com/jdogo-dev/jdogo-spec), pinned as the `spec/` submodule). It writes the same bytes as the [Java](https://github.com/jdogo-dev/jdogo-java) and [TypeScript](https://github.com/jdogo-dev/jdogo-js) implementations, checked by the shared fixtures and by the cross-language fuzzing in [jdogo](https://github.com/jdogo-dev/jdogo).

## Development

```bash
git clone --recurse-submodules https://github.com/jdogo-dev/jdogo-python
cd jdogo-python
python -m unittest discover -s tests
```

Contributions are welcome: see [CONTRIBUTING](https://github.com/jdogo-dev/.github/blob/main/CONTRIBUTING.md). Report security issues privately: see [SECURITY](https://github.com/jdogo-dev/.github/blob/main/SECURITY.md).

## License

[Apache-2.0](LICENSE)
