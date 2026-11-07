# JDogo Python SDK

Ultra-compact, LLM-optimized serialization format and context management SDK for Python.

Designed specifically for AI agent frameworks (LangChain, LlamaIndex, DSPy, OpenAI, Anthropic) to reduce token consumption and prompt latency by up to 60%.

## Installation

```bash
pip install jdogo
```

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
# @id,name,role
# 1|Alice|admin
# 2|Bob|developer

# 2. Deserialization
restored = jdogo.loads(compact_str)
print(restored)

# 3. AI Prompt & Token Optimization
template = "Analyze the following user roster: {{data}}"
optimized_prompt = jdogo.optimize_prompt(template, data)

savings = jdogo.calculate_savings(data)
print(f"Token reduction: {savings['token_reduction_pct']}%")
```

## Zero Runtime Dependencies

The JDogo Python SDK is built with zero external dependencies and runs seamlessly on Python 3.9+.
