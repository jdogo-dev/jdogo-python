# JDogo Python SDK

Ultra-compact, LLM-optimized serialization format and context management SDK for Python.

Designed specifically for AI agent frameworks (LangChain, LlamaIndex, DSPy, OpenAI, Anthropic) to reduce token consumption and prompt latency by up to 60–75%.

## Installation

```bash
pip install jdogo
```

---

## Universal CLI

The Python package installs the standalone `jdogo` command:

```bash
# Analyze token savings and annual cost impact:
jdogo stats payload.json

# Compress JSON to JDogo tabular wire format:
cat payload.json | jdogo compact - > payload.jdogo

# Decode JDogo format back into JSON:
cat payload.jdogo | jdogo decode - > payload.json

# Diff two documents:
jdogo diff doc1.json doc2.jdogo

# Generate llama.cpp GBNF grammar for constrained decoding:
jdogo gbnf payload.json -o grammar.gbnf
```

---

## Quick Start

```python
import jdogo

# 1. Compact Serialization
data = [
    {"id": 1, "name": "Alice", "role": "admin"},
    {"id": 2, "name": "Bob", "role": "developer"}
]

compact_str = jdogo.dumps(data)
print(compact_str)
# Output:
# @id+,name,role
# 1,Alice,admin
# 1,Bob,developer

# 2. Deserialization
restored = jdogo.loads(compact_str)
print(restored)

# 3. AI Agent Tool Output Wrapper (Prevents context overflow)
from jdogo.ai import wrap_tool_output, get_system_prompt_header

compressed_tool_result = wrap_tool_output(data, max_tokens=1000)

# 4. Zero-copy Pandas conversion
df = jdogo.to_pandas(compact_str)
```

---

## Web Framework Middleware

### FastAPI Drop-in Middleware
```python
from fastapi import FastAPI
from jdogo.middleware import JDogoFastAPIMiddleware

app = FastAPI()
# Automatically parses incoming application/jdogo and negotiates Accept: application/jdogo
app.add_middleware(JDogoFastAPIMiddleware)
```

### Flask Response Helper
```python
from flask import Flask
from jdogo.middleware import jdogo_flask_response

app = Flask(__name__)

@app.route("/api/users")
def get_users():
    return jdogo_flask_response(data)
```

---

## Zero Runtime Dependencies

The core JDogo Python SDK is built with zero external dependencies and runs seamlessly on Python 3.9+.
