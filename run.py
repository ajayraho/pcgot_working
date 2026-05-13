"""
Run PC-GoT Orchestrator on FOLIO dataset

Flow:
1. Load JSONL
2. Pick N examples
3. Create GraphState
4. Run Orchestrator
5. Print results
"""

# =========================
# LOGGING CONFIG
# =========================

VERBOSE_LLM = False
VERBOSE_NLI = False
VERBOSE_PROMPTS = False
VERBOSE_TRANSLATOR = True

# =========================
# CONFIG
# =========================

INPUT_FILE = "dataset/active/folio.jsonl"
NUM_EXAMPLES = 15

import os
import json
from typing import Dict, Any, List

from graph_state import GraphState
from orchestrator import Orchestrator
from ollama_utils import call_ollama
from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)
from translator import Translator

ORCH_OUTPUT_DIR = "dataset/orchestrator_outputs"

# Load the tiny, lightning-fast embedding model (it will download once and run locally)
print("Loading embedding model...")
embed_model = SentenceTransformer(
    'all-distilroberta-v1'
)

nli_model = CrossEncoder(
    'cross-encoder/nli-distilroberta-base'
)
print("Model loaded!")

def embed_fn(text: str) -> list[float]:
    """Takes a string and returns a list of floats (the vector)."""
    if not text:
        return [0.0] * embed_model.get_sentence_embedding_dimension() # MiniLM uses 384 dimensions
    # .tolist() converts the numpy array to a standard Python list
    return embed_model.encode(text).tolist()

def nli_score(premise: str, hypothesis: str):

    """
    Returns:
        entailment score
        contradiction score
        neutral score
    """

    scores = nli_model.predict(
        [(premise, hypothesis)],
        apply_softmax=True
    )[0]
    if VERBOSE_NLI:
        print("\n[NLI]")
        print({
            "contradiction": round(float(scores[0]), 3),
            "neutral": round(float(scores[1]), 3),
            "entailment": round(float(scores[2]), 3)
        })

    return {
        "contradiction": float(scores[0]),
        "neutral": float(scores[1]),
        "entailment": float(scores[2])
    }


# =========================
# LLM WRAPPER
# =========================

def truncate(text):
    if not text:
        return ""
    
    marker = "Task:"
    idx = text.find(marker)
    
    if idx != -1:
        # Keep everything from the start up to the word "Task:"
        return text[:idx + len(marker)] + "..."
    
    # Fallback if "Task:" isn't found
    return text[:400] + "..."

def clean_json(raw: str):
    raw = raw.strip()

    # remove ```json ``` wrappers
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.replace("json", "").strip()

    return raw

def llm_wrapper(
    prompt: str,
    context: Dict[str, Any] = None,
    system_prompt: str = None,
    temperature=0.2
):

    default_system = """
You are a reasoning engine.

Strictly return JSON:
{
  "thought": "...",
  "confidence": 0.0-1.0,
  "used_nodes": ["p1", "p2"]
}
"""
    system = system_prompt or default_system
    
    if VERBOSE_LLM:
        print("\n" + "-"*60)
        if VERBOSE_PROMPTS:
            print("🧠 PROMPT:")
            print(truncate(prompt))
            
    raw = clean_json(call_ollama(prompt, system=system, temperature=temperature))
    
    if VERBOSE_LLM:
        print("\n🤖 RESPONSE:")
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
def save_orchestrator_output(example, graph_state, result):

    os.makedirs(ORCH_OUTPUT_DIR, exist_ok=True)

    example_id = example.get(
        "example_id",
        "unknown"
    )

    save_path = os.path.join(
        ORCH_OUTPUT_DIR,
        f"{example_id}.json"
    )

    payload = {
        "example_id": example_id,

        # original dataset example
        "raw_example": example,

        # graph snapshot
        "graph_state": {
            "nodes": graph_state.nodes,
            "edges": graph_state.edges
        },

        # orchestrator output
        "orchestrator_result": result
    }

    with open(save_path, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n💾 Saved orchestrator artifact:")
    print(save_path)

def run():

    examples = load_examples(INPUT_FILE, NUM_EXAMPLES)

    for idx, ex in enumerate(examples):
        print("\n" + "="*80)
        print(f"Example {idx+1}")
        print("\n📌 QUERY:")
        print(ex["input"]["query"]["text"])
        
        print("\n📚 PREMISES:")
        
        for i, premise in enumerate(ex["input"]["premises"], 1):
            print(f"p{i}: {premise['text']}")
        print("="*80)



        example_id = ex.get("example_id", "unknown")

        orch_path = os.path.join(
            ORCH_OUTPUT_DIR,
            f"{example_id}.json"
        )
        
        if os.path.exists(orch_path):
        
            print("\n📂 Found cached orchestrator artifact.")
            print("Skipping orchestration.")
        
            with open(orch_path, "r") as f:
                cached = json.load(f)
        
            result = cached["orchestrator_result"]
        
            gs = GraphState(ex)
            gs.nodes = cached["graph_state"]["nodes"]
            gs.edges = cached["graph_state"]["edges"]
        
        else:
        
            # normal orchestration
            # 1. Create GraphState
            gs = GraphState(ex)
    
            # 2. Create Orchestrator
            orch = Orchestrator(
                gs,
                llm_wrapper,
                embed_fn,
                nli_score
            )
    
            # 3. Solve
            result = orch.solve()

            save_orchestrator_output(
                ex,
                gs,
                result
            )

        
        # 4. Print
        print("\nQuery:")
        print(gs.get_query_text())

        print("\nFinal Result:")
        print(
            "Candidate Support Found:",
            result["candidate_support_found"]
        )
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
        # Translator Stage (run.py)
        # =========================
        
        top_branches = result.get("top_branches", [])
        
        if not top_branches:
            print("\n⚠️ No viable branches found.")
            print("Skipping translator.")
        else:
            print("\n" + "="*80)
            print("🔤 TRANSLATOR PIPELINE")
            print("="*80)
        
            # Loop through ALL top branches to prep them for the Solver
            for i, branch in enumerate(top_branches):
                print(f"\n🏆 Translating Top Branch {i+1}")
                print("Score:", round(branch["score"], 3))
                print("Depth:", len(branch["history"]))
            
                translator = Translator(
                    graph_state=gs,
                    candidate_branch=branch,
                    llm_fn=llm_wrapper
                )
                try:
                    formal_package = translator.run()
                except Exception as e:
                    print("\n❌ Translator failed:")
                    print(str(e))
                    continue
                
                # NOTE: You will eventually pass `formal_package` to your Prover9 Solver here!


# =========================
# ENTRY
# =========================

if __name__ == "__main__":
    run()