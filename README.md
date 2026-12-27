<p align="center">
  <a href="https://jdogo.dev">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://jdogo.dev/assets/readme/hero-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://jdogo.dev/assets/readme/hero-light.svg">
      <img alt="JDogo: 67 tokens vs TOON 83 and JSON 121 for the same five records" src="https://jdogo.dev/assets/readme/hero.svg" width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://pypi.org/project/jdogo/"><img src="https://raw.githubusercontent.com/jdogo-dev/jdogo/main/docs/images/readme/badges/pypi.svg" alt="PyPI v3.1.1"></a>
  <a href="https://pypi.org/project/jdogo/"><img src="https://raw.githubusercontent.com/jdogo-dev/jdogo/main/docs/images/readme/badges/python-ver.svg" alt="Python 3.9+"></a>
  <a href="https://github.com/jdogo-dev/jdogo-spec"><img src="https://raw.githubusercontent.com/jdogo-dev/jdogo/main/docs/images/readme/badges/spec.svg" alt="Spec 2.3.2"></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://raw.githubusercontent.com/jdogo-dev/jdogo/main/docs/images/readme/badges/license.svg" alt="Apache-2.0"></a>
  <a href="https://jdogo.dev/docs/sdk/python"><img src="https://raw.githubusercontent.com/jdogo-dev/jdogo/main/docs/images/readme/badges/docs.svg" alt="Docs"></a>
  <a href="https://youtu.be/r4_eN3yPzdk"><img src="https://raw.githubusercontent.com/jdogo-dev/jdogo/main/docs/images/readme/badges/youtube.svg" alt="Watch Official Film"></a>
</p>

<p align="center">
  <strong>JDogo for Python</strong> — Half the LLM tokens, smaller than gzipped Avro, 100% lossless.<br>
  Zero runtime dependencies. Python 3.9+. Byte-identical across 11 languages.
</p>

<p align="center">
  <a href="https://jdogo.dev/playground"><strong>Playground</strong></a> ·
  <a href="https://jdogo.dev/docs/sdk/python">Python Docs</a> ·
  <a href="https://jdogo.dev/benchmarks">Benchmarks</a> ·
  <a href="https://jdogo.dev/docs/sdks">All 11 Languages</a>
</p>


<p align="center">
  <a href="https://youtu.be/r4_eN3yPzdk">
    <img src="https://raw.githubusercontent.com/jdogo-dev/jdogo/main/docs/images/readme/launch-film-thumb.jpg" alt="Watch JDogo 3.0 Official Launch Film on YouTube (−53.6% tokens, smaller than Avro, zero code changes)" width="85%">
  </a><br>
  <sub><a href="https://youtu.be/r4_eN3yPzdk">▶ Watch the official JDogo 3.0 launch film on YouTube (1:47)</a></sub>
</p>

---

## Install & Quick Start

<p align="center">
  <img src="https://jdogo.dev/assets/readme/demo-compress.gif" alt="Animated demo: JSON collapsing into compact JDogo from 121 tokens down to 67 tokens" width="100%">
</p>

```bash
pip install jdogo
```

```python
import jdogo

orders = [
    {"id": 1001, "customer": "Ada Lovelace", "status": "shipped", "total": 20},
    {"id": 1002, "customer": "Grace Hopper", "status": "pending", "total": 25},
    {"id": 1003, "customer": "Alan Turing",  "status": "shipped", "total": 30},
]

text = jdogo.encode(orders)          # compact table for LLMs or APIs
assert jdogo.decode(text) == orders  # every value back, byte-exact
```

Output:
```text
@id,customer,status,total
1001,Ada Lovelace,shipped,20
1002,Grace Hopper,pending,25
1003,Alan Turing,shipped,30
```

> **Optional extras:** `pip install "jdogo[tokens]"` (exact `tiktoken` counts), `pip install "jdogo[pandas]"` (DataFrame helpers), or `pip install "jdogo[all]"`.

<details>
<summary>Using Debian/Ubuntu with <code>externally-managed-environment</code>?</summary>

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install jdogo
# Or for the CLI only:
pipx install jdogo
```

</details>

---

## Measured, not promised

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://jdogo.dev/assets/readme/tokens-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://jdogo.dev/assets/readme/tokens-light.svg">
    <img alt="Prompt tokens across 60 production payloads: JDogo 111,674 vs TOON 161,677 vs JSON 240,541" src="https://jdogo.dev/assets/readme/tokens.svg" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://jdogo.dev/assets/readme/answers-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://jdogo.dev/assets/readme/answers-light.svg">
    <img alt="Counting and totals answered right: JDogo ask() 250/250 vs models reading rows 222/250" src="https://jdogo.dev/assets/readme/answers.svg" width="100%">
  </picture>
</p>

- **−53.6% prompt tokens** vs. minified JSON and **−30.9%** vs. TOON 4.4 across 60 production payloads (`o200k`).
- **200/200 exact round trips** (vs. TOON `192/200`, Avro `161/200`), preserving key order, 50-digit decimals, and arbitrary-size ints.
- **30.8% smaller than gzipped JSON** and **20.5% smaller than gzipped Avro** between services, with no schema registry.

---

## Core API

### 1. Send whichever format is cheaper (`optimize`)

```python
res = jdogo.optimize(rows)
res.text                     # JDogo, or JSON if the instruction costs more than it saves
res.receipt["chosen"]        # "jdogo" | "jdogo-typed" | "json"
res.receipt["savedPercent"]  # e.g. 58.7
```

Track savings in production with `on_receipt()`:

```python
stop = jdogo.on_receipt(lambda r: logger.info("jdogo saved %.1f%%", r["savedPercent"]))
```

### 2. Exact answers over rows (`ask`)

<p align="center">
  <img src="https://jdogo.dev/assets/readme/demo-ask.gif" alt="Animated demo: jdogo.ask() using a schema card and local compute to get 250/250 exact answers at 94% fewer tokens" width="100%">
</p>

Models miscount rows in every format. `ask()` sends a compact schema card, lets the model write a short expression, and evaluates it locally with an independent double-check:

```python
res = jdogo.ask("How many orders are pending?", orders, llm=call_model)
res.answer      # 3
res.expression  # count where status = "pending"
res.row_refs    # [1002, 1004, 1006]
res.check       # "passed"
```

### 3. Application types, timestamps & security limits

```python
# Dataclasses, Pydantic models, UUID, Decimal, datetime, Enum, Path:
text = jdogo.encode(rows, default=jdogo.json_default)

# Delta-encode UTC timestamps (+t / +t3) for logs and telemetry:
text = jdogo.encode(events, time_deltas=True)

# Safe by default (Spec 2.3.2): depth <= 64, collection <= 100k, expansion <= 50M chars
rows = jdogo.decode(untrusted_text, max_expansion=50_000_000)
```

---

## Integrations & between services

**FastAPI content negotiation** (serves JDogo to clients sending `Accept: application/jdogo`, JSON to everyone else):
```python
from jdogo.integrations import FastAPIMiddleware
app.add_middleware(FastAPIMiddleware)
```

**Streaming large tables row by row** (bounded memory):
```python
from jdogo.stream import iter_decode

for row in iter_decode(open("events.jdogo")):
    process(row)
```

**Command line:**
```bash
jdogo compact data.json              # encode JSON to JDogo
jdogo stats data.json                # token & byte savings vs JSON
jdogo diff before.jdogo after.jdogo  # structural diff
```

Also included: **Flask** (`flask_response`), **pandas** (`jdogo.dataframe`: `from_dataframe`, `to_dataframe`, `schema_card`), and **LangChain** (`DocumentCompressor`, `OutputParser`, `@jdogo_tool`).

Full API & examples: **[jdogo.dev/docs/sdk/python](https://jdogo.dev/docs/sdk/python)** · **[All 11 languages](https://jdogo.dev/docs/sdks)**.

---

<details>
<summary><strong>Development & testing</strong></summary>

```bash
git clone --recurse-submodules https://github.com/jdogo-dev/jdogo-python
cd jdogo-python
pip install -e ".[all,test]"
pytest
```

</details>

## More from JDogo

This package is one part of JDogo. Around the same format:

- **MCP proxy, no code changes.** [`@jdogo/mcp-proxy`](https://github.com/jdogo-dev/jdogo-mcp-proxy) sits in front of any MCP server in Claude Code, Cursor or Codex: smaller tool results, big tables kept as handles the agent asks exact questions of, only the changes on later calls, exported files as handles (`lens`), and opt-in fresh answers in long sessions. Start with `npx -y @jdogo/mcp-proxy init --client codex` (or `claude`, `cursor`).
- **Exact answers.** The compute in this SDK is the same computation and check the proxy's `jdogo_ctx` and `lens` use: the model writes a query, JDogo computes it over every row and checks the result. See [grounded compute](https://jdogo.dev/docs/grounded-compute). Known issue in proxy 4.4.0: arithmetic between columns (`price * qty`) is done in floating point and can be off while the answer says checked; the fix is [in review](https://github.com/jdogo-dev/jdogo-mcp-proxy/pull/34).
- **Measured in long agent sessions.** With data that changed every turn, agents using the proxy's handles and refresh policy answered 316 of 432 questions correctly against 182 with raw JSON (Claude Haiku) and 90 of 96 against 76 (Codex); simulated workloads, limits on the [benchmarks page](https://jdogo.dev/benchmarks#lsTitle).
- **Try it** in the [playground](https://jdogo.dev/playground), or read the [docs](https://jdogo.dev/docs).

## License

[Apache-2.0](LICENSE)
