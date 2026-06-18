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

VERBOSE_LLM = True
VERBOSE_NLI = True
VERBOSE_PROMPTS = True
VERBOSE_SUMMARY = True
VERBOSE_TRANSLATOR = True
VERBOSE_EXAMPLE_PREAMBLE = False

# =========================
# CONFIG (PARALLEL RUN SETUP)
# =========================
START_IDX = 700
END_IDX = 750

import os
INPUT_FILE = "dataset/active/folio.jsonl"
ORCH_OUTPUT_DIR = os.getenv("PCGOT_ORCH_DIR", "dataset/orchestrator_outputs")
TRANSLATED_DIR = os.getenv("PCGOT_TRANSLATED_DIR", "dataset/translated_after_translator_improvement")
LOGS_DIR = os.getenv("PCGOT_LOG_DIR", "logs")
RESULTS_DIR = "test_results"
# Dynamically name the CSVs to prevent write collisions
RESULTS_CSV = os.path.join(RESULTS_DIR, f"results_{START_IDX}_{END_IDX}.csv")
RL_DATA_CSV = os.path.join(RESULTS_DIR, f"rl_trajectories_{START_IDX}_{END_IDX}.csv")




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
from solver import solve_three_way_entailment
import csv
import sys
from datetime import datetime
from config import *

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
    temperature=0.2,
    top_p=1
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
            
    raw = clean_json(call_ollama(prompt, system=system, temperature=temperature,top_p=top_p))
    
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

def load_examples(path: str, start_idx: int, end_idx: int) -> List[Dict[str, Any]]:
    examples = []
    with open(path, "r") as f:
        for i, line in enumerate(f):
            if i < start_idx:
                continue
            if i >= end_idx:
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


class TeeLogger:

    def __init__(self, filepath, silent_terminal=False):

        self.silent_terminal = silent_terminal

        self.terminal = sys.stdout

        self.log = open(
            filepath,
            "w",
            encoding="utf-8",
            buffering=1
        )

    def write(self, message):

        if not self.silent_terminal:
            self.terminal.write(message)

        self.log.write(message)

    def flush(self):

        if not self.silent_terminal:
            self.terminal.flush()

        self.log.flush()
def log_section(title, char="="):

    width = 80

    print("\n")
    print(char * width)

    centered = f" {title} "

    pad = max(0, (width - len(centered)) // 2)

    line = (
        char * pad
        + centered
        + char * (width - pad - len(centered))
    )

    print(line)

    print(char * width)


def run():
    os.makedirs(LOGS_DIR, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%d%m_%H%M"
    )
    
    log_path = os.path.join(
        LOGS_DIR,
        f"log_{timestamp}.log"
    )
    
    sys.stdout = TeeLogger(
        log_path,
        silent_terminal=True
    )
    
    print(f"\n📝 Live logs:")
    print(log_path)
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    examples = load_examples(INPUT_FILE, START_IDX, END_IDX)
    total_in_batch = len(examples)

    if not os.path.exists(RESULTS_CSV):
        with open(RESULTS_CSV,"w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["example_id", "matched", "true", "predicted", "branch_index", "solver_status", "z3_result", "branch_score", "branch_depth", "num_premises", "query_fol", "translation_cached", "orchestrator_cached"])

    if not os.path.exists(RL_DATA_CSV):
        with open(RL_DATA_CSV, "w", newline="", buffering=1) as f:
            writer = csv.writer(f)
            writer.writerow([
              "example_id", "query", "thought", "num_facts", "step_index", "accepted", "reason", "branch_depth",
              "node_depth", "confidence", "relevance", "progress",
              "logic_score", "trust_decay", "beam_size", "beam_mode",
              "beam_capacity", "final_step_score", "branch_total_score", "candidate_support", "is_completed_branch",
              "thought_length", "query_similarity", "num_used_nodes", "graph_node_count", "graph_edge_count",
              "current_streak", "is_got_merge", "adaptive_got_enabled", "got_trigger_threshold", "branch_overlap_limit",
              "min_branch_score", "premise_grounding_threshold", "max_query_similarity", "num_goal_targets",
              "num_previous_embeddings", "avg_branch_score",
              "max_branch_score", "min_branch_score_runtime", "predicted", "gold", "matched", "reward", "translation_failed", "solver_status", "reward_source"
            ])


        
    for idx, ex in enumerate(examples):
        sys.__stdout__.write(
            f"\rProcessed {idx+1}/{total_in_batch} (Global Index: {START_IDX + idx})"
        )
        
        sys.__stdout__.flush()

        example_id = ex.get("example_id", "unknown")
        
        log_section(f"EXAMPLE {idx+1} | ID {example_id}")
        if VERBOSE_EXAMPLE_PREAMBLE:
            print("\n📌 QUERY:")
            print(ex["input"]["query"]["text"])
            
            print("\n📚 PREMISES:")
            
            for i, premise in enumerate(ex["input"]["premises"], 1):
                print(f"p{i}: {premise['text']}")
            print("="*80)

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
        if VERBOSE_SUMMARY:
            log_section(f"EXAMPLE {idx+1} COMPLETE", "#")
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
            print("#" * 80)


        # =========================
        # TRANSLATOR + SOLVER
        # =========================

        os.makedirs(TRANSLATED_DIR, exist_ok=True)

        top_branches = result.get("top_branches", [])

        if not top_branches:
            print("\n⚠️ No viable branches found.")
            continue

        log_section("TRANSLATOR + SOLVER","=")

        best_reward = -999
        best_predicted = "Unknown"
        best_gold = ex["target"]["label"]
        best_matched = False

        for i, branch in enumerate(top_branches):

            print(f"\n🏆 Branch {i+1}")
            print("Score:", round(branch["score"], 3))
            print("Depth:", len(branch["history"]))

            translated_path = os.path.join(
                TRANSLATED_DIR,
                f"{example_id}_branch{i+1}.json"
            )

            # =====================================================
            # LOAD CACHED TRANSLATION
            # =====================================================

            if os.path.exists(translated_path):

                print("\n📂 Found cached translation.")
                print("Skipping translator.")

                with open(translated_path, "r") as f:
                    formal_package = json.load(f)

            else:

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

                with open(translated_path, "w") as f:
                    json.dump(formal_package, f, indent=2)

                print("\n💾 Saved translation:")
                print(translated_path)

            # =====================================================
            # SOLVER
            # =====================================================

            log_section("SYMBOLIC SOLVER", "-")

            premises = []

            for t in formal_package["translations"]:

                if t.get("role") == "premise":

                    fol = t.get("fol")

                    if fol:
                        premises.append(fol)

            query_fol = (
                formal_package
                .get("query", {})
                .get("fol")
            )

            if not query_fol:
                print("\n⚠️ Missing query FOL.")
                continue

            print("\n📚 PREMISES:")
            for p in premises:
                print(p)

            print("\n🎯 QUERY:")
            print(query_fol)

            # ============================================================
            # NEW: SAFELY CATCH UNPARSEABLE QUERIES
            # ============================================================
            if "UNPARSEABLE" in query_fol:
                print("\n⚠️ Query is UNPARSEABLE. Defaulting to Unknown.")
                solver_result = {
                    "status": "Unknown", 
                    "query_test": "N/A", 
                    "negation_test": "N/A",
                    "z3_result": UNPARSEABLE_QUERY_TOKEN
                }
            else:
                try:

                    solver_result = solve_three_way_entailment(
                        premises=premises,
                        query=query_fol
                    )

                except Exception as e:

                    print("\n❌ Solver failed:")
                    print(str(e))
                    continue

            print("\n🧠 Solver Result:")
            print(solver_result)

            predicted = solver_result["status"]

            gold = ex["target"]["label"]

            print("\n📌 FINAL COMPARISON")
            print("Predicted :", predicted)
            print("Gold      :", gold)

            if predicted == gold:
                print("✅ MATCH")
            else:
                print("❌ MISMATCH")

            matched = predicted == gold

            if predicted in ["QUERY_PARSE_ERROR", "UNPARSEABLE"]:
                reward_source = "TRANSLATION_FAILURE"
            elif predicted == "Unknown":
                reward_source = "UNKNOWN"
            elif matched:
                reward_source = "SYMBOLIC_SUCCESS"
            else:
                reward_source = "SYMBOLIC_FAILURE"

            # ==========================================
            # RL REWARD ASSIGNMENT & LOGGING
            # ==========================================
            if matched:
                reward = 1.0  # Positive reward for correct prediction

            elif predicted == "Unknown":
                reward = -0.25  # Mild penalty for uncertainty, less than outright wrong

            elif predicted in ["QUERY_PARSE_ERROR", "UNPARSEABLE"]:
                reward = -0.40  # Stronger penalty for translation failures that prevent any symbolic reasoning

            else:
                reward = -0.75  # Strong penalty for incorrect prediction, as it indicates a failure in reasoning despite successful translation



            if reward > best_reward:
                best_reward = reward
                best_predicted = predicted
                best_matched = matched

            with open(RESULTS_CSV, "a", newline="", buffering=1) as f:
                writer = csv.writer(f)
                writer.writerow([
                    example_id, matched, gold, predicted, i + 1, 
                    solver_result.get("status"), solver_result.get("z3_result"),
                    round(branch["score"], 4), len(branch["history"]), 
                    len(premises), query_fol
                ])
                f.flush()
                os.fsync(f.fileno())
        
        # Get the samples we buffered in the Orchestrator
        traj_samples = result.get("trajectory_samples", [])
        
        if traj_samples:
            with open(RL_DATA_CSV, "a", newline="", buffering=1) as f:
                writer = csv.writer(f)
                for sample in traj_samples:
                    # If a thought was rejected, it gets a negative penalty regardless of final Z3 outcome
                    if sample["accepted"]:
                        step_reward = best_reward
                    else:
                        if sample["reason"] == "REPETITION":
                            step_reward = -0.10
                        elif sample["reason"] == "LOW_SCORE":
                            step_reward = -0.20
                        elif sample["reason"] == "ECHO_PENALTY":
                            step_reward = -0.30
                        else:
                            step_reward = -0.15
                    
                    writer.writerow([
                        example_id,
                        sample["query"],
                        sample["thought"],
                        ex["task"].get("num_facts", 0),
                        sample["step_index"],
                        sample["accepted"],
                        sample["reason"],
                        sample["branch_depth"],
                        sample["node_depth"],
                        round(sample["confidence"], 4),
                        round(sample["relevance"], 4),
                        round(sample["progress"], 4),
                        round(sample["logic_score"], 4),
                        round(sample["trust_decay"], 4),
                        sample["beam_size"],
                        sample["beam_mode"],
                        sample["beam_capacity"],
                        round(sample["final_step_score"], 4),
                        round(sample["branch_total_score"], 4),
                        sample["candidate_support"],
                        sample["is_completed_branch"],
                        sample["thought_length"],
                        round(sample["query_similarity"], 4),
                        sample["num_used_nodes"],
                        sample["graph_node_count"],
                        sample["graph_edge_count"],
                        sample["current_streak"],
                        sample["is_got_merge"],
                        sample["adaptive_got_enabled"],
                        sample["got_trigger_threshold"],
                        sample["branch_overlap_limit"],
                        sample["min_branch_score"],
                        sample["premise_grounding_threshold"],
                        sample["max_query_similarity"],
                        sample["num_goal_targets"],
                        sample["num_previous_embeddings"],
                        round(sample["avg_branch_score"], 4),
                        round(sample["max_branch_score"], 4),
                        round(sample["min_branch_score_runtime"], 4),
                        best_predicted,
                        best_gold,
                        best_matched,
                        step_reward,
                        int(best_predicted in ["QUERY_PARSE_ERROR", "UNPARSEABLE"]),
                        solver_result.get("z3_result", "UNKNOWN"),
                        reward_source,
                    ])

                    f.flush()
                    os.fsync(f.fileno())



# =========================
# ENTRY
# =========================

if __name__ == "__main__":
    run()