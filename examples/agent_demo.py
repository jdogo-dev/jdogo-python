#!/usr/bin/env python3
"""
JDogo AI Agent Integration Demo
Demonstrates how to optimize LLM Tool Calls and Multi-Turn Context Windows using JDogo.
Works with LangChain, LlamaIndex, DSPy, OpenAI, and Anthropic tool calling.
"""

import sys
import os
import json

# Ensure local sdk is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import jdogo
import jdogo.prompt

def simulate_database_tool(query: str):
    """Simulates a database search returning 15 flight records."""
    origins = ["SFO", "JFK", "LHR", "HND", "CDG"]
    destinations = ["DXB", "SIN", "FRA", "ORD", "LAX"]
    airlines = ["SkyWings", "AeroGlobal", "JetStream", "PacificAir"]
    
    flights = []
    for i in range(1, 16):
        flights.append({
            "flight_no": f"FL-{1000 + i}",
            "airline": airlines[i % len(airlines)],
            "origin": origins[i % len(origins)],
            "destination": destinations[i % len(destinations)],
            "departure": f"2026-11-0{1 + (i % 7)}T08:30:00Z",
            "price_usd": 350.0 + (i * 25.5),
            "seats_available": 10 + (i % 20),
            "refundable": (i % 2 == 0)
        })
    return flights

def main():
    print("=" * 70)
    print("🤖 JDogo Agent Context & Tool Call Optimization Demo")
    print("=" * 70)

    # 1. Execute simulated agent tool
    print("\n[Step 1] Agent executes tool: `search_flights(query='international')`")
    raw_data = simulate_database_tool("international")
    print(f"Tool returned {len(raw_data)} flight records.")

    # 2. Compare JSON vs JDogo representations
    json_repr = json.dumps(raw_data, indent=2)
    compact_repr = jdogo.encode(raw_data)
    result = jdogo.optimize(raw_data)
    receipt = result.receipt

    print("\n[Step 2] Formatting Comparison:")
    print("--- Standard Minified JSON Snippet ---")
    print(json_repr[:200] + "...\n")
    print("--- JDogo Compact Format Snippet ---")
    print(compact_repr[:200] + "...\n")

    print("[Step 3] Token & Payload Metrics:")
    for c in receipt["candidates"]:
        print(f"  • {c['format']:<12}: {c['tokens']} tokens")
    print(f"  • Chosen          : {receipt['chosen']} ({receipt['reason']})")
    print(f"  • Tokens saved    : {receipt['savedTokens']} ({receipt['savedPercent']}%), instruction included")

    # 3. Inject into LLM prompt
    print("\n[Step 4] Optimizing Agent System & Context Prompt:")
    prompt_template = (
        "User question: 'Find me the cheapest refundable flight from SFO.'\n"
        "Here is the database search results:\n{{data}}\n\n"
        "Please provide your recommendation."
    )
    optimized_prompt = prompt_template.replace("{{data}}", result.text)
    if receipt["chosen"] != "json":
        optimized_prompt = jdogo.prompt.instruction_for(result.text) + "\n\n" + optimized_prompt
    print("Formatted LLM Prompt:")
    print("-" * 50)
    print(optimized_prompt[:400] + "\n...[truncated for display]...")
    print("-" * 50)

    # 4. Deserialization fidelity
    print("\n[Step 5] Round-Trip Deserialization Check:")
    restored = jdogo.decode(compact_repr)
    print(f"  • Successfully decoded {len(restored)} records back into native Python dicts.")
    print(f"  • First flight record: {restored[0]['flight_no']} ({restored[0]['airline']}) - ${restored[0]['price_usd']}")

    print("\n" + "=" * 70)
    print(f"✅ Done. optimize() saved {receipt['savedPercent']}% of the prompt tokens for these rows.")
    print("=" * 70)

if __name__ == "__main__":
    main()
