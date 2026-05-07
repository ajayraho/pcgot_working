"""
Run PC-GoT Orchestrator on FOLIO dataset

Flow:
1. Load JSONL
2. Pick N examples
3. Create GraphState
4. Run Orchestrator
5. Print results
"""

import json
from typing import Dict, Any, List

from graph_state import GraphState
from orchestrator import Orchestrator
from ollama_utils import call_ollama


# =========================
# CONFIG
# =========================

INPUT_FILE = "dataset/active/folio.jsonl"
NUM_EXAMPLES = 3


# =========================
# LLM WRAPPER
# =========================

def truncate(text, n=800):
    if not text:
        return ""
    text = text[256:]
    return text[:n] + ("..." if len(text) > n else "")

def clean_json(raw: str):
    raw = raw.strip()

    # remove ```json ``` wrappers
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.replace("json", "").strip()

    return raw

def llm_wrapper(prompt: str, context: Dict[str, Any] = None) -> Dict[str, Any]:

    system = """
You are a reasoning engine.

Strictly return JSON:
{
  "thought": "...",
  "confidence": 0.0-1.0,
  "used_nodes": ["p1", "p2"]
}
"""

    print("\n" + "-"*60)
    print("🧠 LLM PROMPT:")
    print(truncate(prompt))

    raw = clean_json(call_ollama(prompt, system=system))

    print("\n🤖 LLM RESPONSE:")
    print(raw)
    print("-"*60)

    try:
        parsed = json.loads(raw)
        return parsed
    except Exception as e:
        print("⚠️ JSON PARSE FAILED:", e)

        return {
            "thought": "",
            "confidence": 0.0,
            "used_nodes": []
        }


# =========================
# DATA LOADER
# =========================

def load_examples(path: str, limit: int) -> List[Dict[str, Any]]:
    examples = []

    with open(path, "r") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            examples.append(json.loads(line))

    return examples


# =========================
# RUNNER
# =========================

def run():

    examples = load_examples(INPUT_FILE, NUM_EXAMPLES)

    for idx, ex in enumerate(examples):
        print("\n" + "="*80)
        print(f"Example {idx+1}")
        print("="*80)

        # 1. Create GraphState
        gs = GraphState(ex)

        # 2. Create Orchestrator
        orch = Orchestrator(gs, llm_wrapper)

        # 3. Solve
        result = orch.solve()

        # 4. Print
        print("\nQuery:")
        print(gs.get_query_text())

        print("\nFinal Result:")
        print("Solved:", result["goal_reached"])
        print("Final Node:", result["final_node_id"])

        print("\nSteps:")
        for step in result["steps"]:
            print(f"\nStep {step['step_index']}")
            print("Strategy:", step["strategy"])
            print("Accepted:", step["accepted"])
            print("Thought:", step["proposal"].get("thought") if step["proposal"] else None)
            print("Score:", round(step["final_score"], 3))

        print("\nGraph Summary:")
        print(result["graph_state_summary"])


# =========================
# ENTRY
# =========================

if __name__ == "__main__":
    run()