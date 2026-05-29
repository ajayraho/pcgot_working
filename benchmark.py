import os
import time
import json
import pandas as pd
import traceback

import config
import run

from run import (
    load_examples,
    INPUT_FILE,
    llm_wrapper,
    embed_fn,
    nli_score
)

from graph_state import GraphState
from orchestrator import Orchestrator
from translator import Translator
from solver import FOLSolver

from contextlib import redirect_stdout
from contextlib import redirect_stderr

# Updated to perfectly match the IEEE paper's tables and baselines
CONFIGURATIONS = {
    "CoT": {"beam": 1, "got": False, "rl": False, "glossary": True, "no_nli": False, "mode": "standard"},
    "ToT": {"beam": 3, "got": False, "rl": False, "glossary": True, "no_nli": False, "mode": "standard"},
    "ToT_GoT": {"beam": 3, "got": True, "rl": False, "glossary": True, "no_nli": False, "mode": "standard"},
    "PC_GoT": {"beam": 3, "got": True, "rl": True, "glossary": True, "no_nli": False, "mode": "standard"},
    
    # Ablations from the paper
    "Ablation_No_Glossary": {"beam": 3, "got": True, "rl": True, "glossary": False, "no_nli": False, "mode": "standard"},
    "Ablation_No_Verifier": {"beam": 3, "got": True, "rl": True, "glossary": True, "no_nli": False, "mode": "no_z3"},
    "Ablation_No_Gen": {"beam": 3, "got": True, "rl": True, "glossary": True, "no_nli": False, "mode": "retrieval_only"},
    "Ablation_No_NLI": {"beam": 3, "got": True, "rl": True, "glossary": True, "no_nli": True, "mode": "standard"},
    
    # Head-to-Head Baseline
    "LINC_Baseline": {"beam": 1, "got": False, "rl": False, "glossary": False, "no_nli": False, "mode": "monolithic"}
}

def make_dirs(cfg):
    root = f"test_results/{cfg}"
    os.makedirs(f"{root}/logs", exist_ok=True)
    os.makedirs(f"{root}/orchestrator_outputs", exist_ok=True)
    os.makedirs(f"{root}/translated", exist_ok=True)
    return root

def evaluate_pipeline(examples, cfg_name, settings):
    root = make_dirs(cfg_name)

    os.environ["PCGOT_ORCH_DIR"] = f"{root}/orchestrator_outputs"
    os.environ["PCGOT_TRANSLATED_DIR"] = f"{root}/translated"
    os.environ["PCGOT_LOG_DIR"] = f"{root}/logs"

    # Save old configs to restore later
    old_beam = config.MAX_BEAM_SIZE
    old_got = config.ENABLE_ADAPTIVE_GOT
    old_rl = config.ENABLE_RL_POLICY
    old_glossary = getattr(config, "ENABLE_SYMBOLIC_GLOSSARY", True)
    old_nli = getattr(config, "ENABLE_NLI_RERANKING", True)
    old_gen = getattr(config, "ENABLE_INTERMEDIATE_GENERATION", True)

    # Apply new configs dynamically
    config.MAX_BEAM_SIZE = settings["beam"]
    config.ENABLE_ADAPTIVE_GOT = settings["got"]
    config.ENABLE_RL_POLICY = settings["rl"]
    config.ENABLE_SYMBOLIC_GLOSSARY = settings["glossary"]
    config.ENABLE_NLI_RERANKING = not settings["no_nli"]
    config.ENABLE_INTERMEDIATE_GENERATION = (settings["mode"] != "retrieval_only")

    results = []
    log_path = f"{root}/logs/run.log"

    with open(log_path, "a", encoding="utf-8", buffering=1) as log_file:
        with redirect_stdout(log_file), redirect_stderr(log_file):

            for idx, ex in enumerate(examples):
                example_id = ex.get("example_id", idx)
                
                # File paths
                orch_file = f"{root}/orchestrator_outputs/example_{example_id}.json"
                trans_file = f"{root}/translated/example_{example_id}_trans.json"
                eval_file = f"{root}/translated/example_{example_id}_eval.json"

                print(f"\n[{cfg_name}] Processing Example {example_id} ({idx+1}/{len(examples)})...")
                log_file.flush()
                start = time.time()
                
                prediction = "ERROR"
                syntax_crash = False
                llm_calls = 0
                total_branches = 0
                depth = 0

                try:
                    if settings["mode"] == "monolithic":
                        # ----------------------------------------------------
                        # LINC Baseline (Monolithic Translation)
                        # ----------------------------------------------------
                        system_prompt = "Convert the following premises and query into First-Order Logic. Return the FOL premise formulas one per line, and the query FOL on the last line. No other text."
                        user_prompt = "Premises:\n" + "\n".join(ex["premises"]) + f"\n\nQuery:\n{ex['query']}"
                        
                        response = llm_wrapper([
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ])
                        
                        lines = [line.strip() for line in response.split('\n') if line.strip()]
                        premises_fol = lines[:-1] if len(lines) > 1 else lines
                        query_fol = lines[-1] if len(lines) > 0 else "UNPARSEABLE"
                        
                        from solver import solve_three_way_entailment
                        if "UNPARSEABLE" in query_fol:
                            prediction = "UNKNOWN"
                        else:
                            eval_res = solve_three_way_entailment(premises_fol, query_fol)
                            prediction = eval_res["status"]
                            
                        llm_calls = 1 
                        total_branches = 1
                        depth = 1

                    else:
                        gs = GraphState(ex)

                        # ====================================================
                        # CACHE RECOVERY & EXECUTION PIPELINE
                        # ====================================================

                        # 1. Check if Translation Cache Exists (Skip LLMs entirely)
                        if os.path.exists(trans_file):
                            print("  -> [Cache Hit] Translation found. Bypassing LLMs...")
                            with open(trans_file, "r") as f:
                                fol_package = json.load(f)
                            
                            # Recover metrics from orch file so we don't lose LLM call counts in our CSV
                            if os.path.exists(orch_file):
                                with open(orch_file, "r") as f:
                                    search_result = json.load(f)
                                    metrics = search_result.get("_metrics", {})
                                    llm_calls = metrics.get("llm_calls", 0)
                                    total_branches = metrics.get("total_branches", 0)
                                    depth = metrics.get("depth", 0)

                        else:
                            # 2. Check if Orchestrator Cache Exists (Skip Search, run Translator)
                            if os.path.exists(orch_file):
                                print("  -> [Cache Hit] Orchestrator Graph found. Bypassing Search...")
                                with open(orch_file, "r") as f:
                                    search_result = json.load(f)
                                
                                metrics = search_result.get("_metrics", {})
                                llm_calls = metrics.get("llm_calls", 0)
                                total_branches = metrics.get("total_branches", 0)
                                depth = metrics.get("depth", 0)
                                top_branches = search_result.get("top_branches", [])
                                
                            else:
                                # 3. No Cache (Run Neural Orchestration from scratch)
                                print("  -> [No Cache] Running Orchestrator Search...")
                                orch = Orchestrator(gs, llm_wrapper, embed_fn, nli_score)
                                search_result = orch.solve()
                                
                                llm_calls = getattr(orch, "llm_calls", 0)
                                total_branches = getattr(orch, "total_branches", 0)
                                top_branches = search_result.get("top_branches", [])
                                depth = max([len(b.get("history", [])) for b in getattr(orch, "branches", [])], default=0)

                                search_result["_metrics"] = {
                                    "llm_calls": llm_calls,
                                    "total_branches": total_branches,
                                    "depth": depth
                                }
                                with open(orch_file, "w") as f:
                                    json.dump(search_result, f, indent=4)

                            # If search found nothing, or ablation mode, set prediction
                            if settings["mode"] == "no_z3":
                                prediction = search_result.get("nli_prediction", "UNKNOWN")
                                fol_package = None # Skip translation
                            elif len(top_branches) == 0:
                                prediction = "UNKNOWN"
                                fol_package = None # Skip translation
                            else:
                                # Run Translator
                                print("  -> Translating trajectory...")
                                translator = Translator(
                                    graph_state=gs,
                                    candidate_branch=top_branches[0],
                                    llm_fn=llm_wrapper
                                )
                                translator.extract_proof_path()
                                translator.build_glossary()
                                translator.translate_proof()
                                fol_package = translator.build_package()
                                
                                with open(trans_file, "w") as f:
                                    json.dump(fol_package, f, indent=4)


                        # ====================================================
                        # Z3 VERIFICATION (ALWAYS RUNS)
                        # ====================================================
                        if settings["mode"] != "no_z3" and fol_package is not None:
                            print("  -> Running Z3 Symbolic Verification...")
                            premises_fol = [item["fol"] for item in fol_package["translations"]]
                            
                            # ✨ THE FIX: Safely extract the exact FOL string from the dictionary
                            query_data = fol_package["query"]
                            if isinstance(query_data, dict):
                                query_fol = query_data.get("fol", "UNPARSEABLE")
                            else:
                                query_fol = query_data
                            
                            from solver import solve_three_way_entailment
                            if "UNPARSEABLE" in query_fol:
                                prediction = "UNKNOWN"
                            else:
                                eval_res = solve_three_way_entailment(premises_fol, query_fol)
                                prediction = eval_res["status"]

                except Exception as e:
                    print(f"\n❌ Syntax/Translation Crash: {traceback.format_exc()}")
                    prediction = "UNKNOWN"
                    syntax_crash = True

                runtime = time.time() - start
                
                # ✨ ROBUST GOLD LABEL EXTRACTION (Fixes the Gold: [] issue)
                raw_gold = ex.get("target", {}).get("label")
                if raw_gold is None:
                    raw_gold = ex.get("label", "UNKNOWN")
                
                if isinstance(raw_gold, list):
                    gold = raw_gold[0] if len(raw_gold) > 0 else "UNKNOWN"
                else:
                    gold = str(raw_gold)

                # Evaluate correctness
                correct = int(str(prediction).upper() == str(gold).upper())

                # Output the result visibly to the terminal
                print(f"  ✅ Result: {prediction} | Gold: {gold} | Correct: {bool(correct)}")

                # Build final evaluation record
                eval_record = {
                    "example_id": example_id,
                    "config": cfg_name,
                    "gold": str(gold).upper(),
                    "prediction": str(prediction).upper(),
                    "correct": correct,
                    "unknown": int(prediction == "UNKNOWN"),
                    "syntax_crash": int(syntax_crash),
                    "runtime": runtime,
                    "llm_calls": llm_calls,
                    "branches": total_branches,
                    "depth": depth
                }

                # Save JSON Cache
                with open(eval_file, "w") as f:
                    json.dump(eval_record, f, indent=4)

                results.append(eval_record)
                
                # --- LIVE STREAMING CSV ---
                pd.DataFrame(results).to_csv(f"{root}/raw.csv", index=False)

    # Save a redundant CSV at the very end just for easy pandas manipulation
    pd.DataFrame(results).to_csv(f"{root}/raw.csv", index=False)

    # Restore configs
    config.MAX_BEAM_SIZE = old_beam
    config.ENABLE_ADAPTIVE_GOT = old_got
    config.ENABLE_RL_POLICY = old_rl
    config.ENABLE_SYMBOLIC_GLOSSARY = old_glossary
    config.ENABLE_NLI_RERANKING = old_nli
    config.ENABLE_INTERMEDIATE_GENERATION = old_gen

    return results

def summarize(df):
    rows = []
    for cfg in df["config"].unique():
        sub = df[df["config"] == cfg]
        rows.append({
            "config": cfg,
            "accuracy": sub["correct"].mean() * 100,
            "unknown_rate": sub["unknown"].mean() * 100,
            "syntax_crash_rate": sub["syntax_crash"].mean() * 100,
            "runtime": sub["runtime"].mean(),
            "llm_calls": sub["llm_calls"].mean(),
            "branches": sub["branches"].mean(),
            "depth": sub["depth"].mean()
        })
    return pd.DataFrame(rows)

def main():
    # Set this to the full dataset or whatever portion you want to benchmark
    examples = load_examples(INPUT_FILE, 0, 10)

    all_results = []
    for cfg, settings in CONFIGURATIONS.items():
        print(f"\n{'='*40}\nStarting Configuration: {cfg}\n{'='*40}")
        try:
            r = evaluate_pipeline(examples, cfg, settings)
            all_results.extend(r)
        except Exception as e:
            print(f"Error occurred while evaluating configuration {cfg}: {e}")

    summary = summarize(pd.DataFrame(all_results))
    print("\n--- FINAL BENCHMARK SUMMARY ---")
    print(summary.to_string())
    
    summary.to_csv("test_results/benchmark_summary.csv", index=False)
    print("\nBenchmark Complete! Check test_results/benchmark_summary.csv")

if __name__ == "__main__":
    main()