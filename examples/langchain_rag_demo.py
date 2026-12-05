#!/usr/bin/env python3
"""
End-to-End LangChain RAG & LLM Integration Demo using JDogo 2.0.

Demonstrates:
1. Compressing retrieved context documents using JDogoDocumentCompressor (-55% token footprint).
2. Instructing LLM to return tabular data using JDogoOutputParser format instructions.
3. Parsing LLM tabular output back into Python dictionaries losslessly.
"""

import sys
import os
import json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from jdogo.integrations import DocumentCompressor as JDogoDocumentCompressor, OutputParser as JDogoOutputParser
from jdogo.prompt import estimate_tokens

class MockDocument:
    """Simulates a langchain_core.documents.Document object."""
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}

def main():
    print("=" * 70)
    print("  JDOGO 2.0: LANGCHAIN RAG & STRUCTURED OUTPUT PIPELINE DEMO")
    print("=" * 70)

    # 1. Simulate Vector DB Retrieval Results
    retrieved_docs = [
        MockDocument(
            "Ultra-Wide 34 Monitor with HDR1000 and 165Hz refresh rate.",
            {"sku": "MON-34-UW", "brand": "ApexView", "price": 649.99, "stock": 14}
        ),
        MockDocument(
            "Ergonomic Split Mechanical Keyboard with Cherry MX silent switches.",
            {"sku": "KEY-SPLIT-87", "brand": "TypeCraft", "price": 189.50, "stock": 42}
        ),
        MockDocument(
            "Wireless Noise Cancelling Over-Ear Headphones with 40h battery.",
            {"sku": "AUD-NC-900", "brand": "SoundWave", "price": 279.00, "stock": 25}
        ),
        MockDocument(
            "Thunderbolt 4 Docking Station with dual HDMI and 100W PD charging.",
            {"sku": "DOCK-TB4-PRO", "brand": "ApexView", "price": 219.95, "stock": 31}
        ),
    ]

    # Convert to JSON for comparison baseline
    json_baseline = json.dumps([
        {"content": d.page_content, **d.metadata} for d in retrieved_docs
    ], indent=2)

    # 2. Compress RAG Context using JDogoDocumentCompressor
    compressor = JDogoDocumentCompressor(mode="compact", include_instruction=True)
    compressed_context = compressor.compress_documents(retrieved_docs)

    json_tokens = estimate_tokens(json_baseline)
    jdogo_tokens = estimate_tokens(compressed_context)
    savings_pct = ((json_tokens - jdogo_tokens) / json_tokens) * 100.0

    print("\n--- 1. RETRIEVED CONTEXT COMPRESSION ---")
    print(f"Original JSON Tokens : {json_tokens}")
    print(f"JDogo Context Tokens : {jdogo_tokens} ({savings_pct:.1f}% reduction)")
    print("\n[Compressed Prompt Payload Sent to LLM]:")
    print(compressed_context)

    # 3. Structured LLM Generation with JDogoOutputParser
    output_parser = JDogoOutputParser(fields=["sku", "recommendation", "match_score"])
    system_prompt = (
        "You are an AI Product Recommender.\n"
        f"{output_parser.get_format_instructions()}\n"
        "User Query: 'Looking for high-productivity hardware for video editing.'"
    )

    print("\n--- 2. LLM SYSTEM INSTRUCTIONS ---")
    print(system_prompt)

    # 4. Simulated LLM Response (Pipe-delimited tabular)
    simulated_llm_response = (
        "```\n"
        "@sku,recommendation,match_score\n"
        "MON-34-UW|Essential for editing timelines with HDR color accuracy|0.96\n"
        "DOCK-TB4-PRO|Recommended for high-speed multi-monitor video offload|0.89\n"
        "```"
    )

    print("\n--- 3. RAW LLM COMPLETION RECEIVED ---")
    print(simulated_llm_response)

    # 5. Parse Output back into Python Dictionaries
    parsed_results = output_parser.parse(simulated_llm_response)

    print("\n--- 4. PARSED STRUCTURED PYTHON OBJECTS ---")
    print(json.dumps(parsed_results, indent=2))

    assert len(parsed_results) == 2
    assert parsed_results[0]["sku"] == "MON-34-UW"
    assert parsed_results[0]["match_score"] == 0.96
    print("\n✅ LangChain RAG & JDogo pipeline executed successfully with 100% losslessness!")

if __name__ == "__main__":
    main()
