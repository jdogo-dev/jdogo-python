import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import jdogo

# Realistic AI Agent Output (e.g., SQL tool query results)
agent_tool_output = [
    {"user_id": 101, "tier": "enterprise", "queries_run": 1420, "is_active": True},
    {"user_id": 102, "tier": "pro", "queries_run": 340, "is_active": True},
    {"user_id": 103, "tier": "free", "queries_run": 12, "is_active": False}
]

print("=== Raw JSON Payload ===")
import json
json_str = json.dumps(agent_tool_output, indent=2)
print(json_str)
print(f"JSON Length: {len(json_str)} chars\n")

print("=== JDogo 2.0 Encoded Payload (Prompt Wire) ===")
jdogo_wire = jdogo.dumps(agent_tool_output)
print(jdogo_wire)
print(f"JDogo Length: {len(jdogo_wire)} chars")
reduction = (1 - len(jdogo_wire) / len(json_str)) * 100
print(f"Character Overhead Reduction: {reduction:.1f}%\n")

print("=== Zero-Copy Columnar Vector Extraction ===")
col_dict = jdogo.to_columnar_dict(jdogo_wire)
print(col_dict)
