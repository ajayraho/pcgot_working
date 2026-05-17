"""
translator.py

PC-GoT Translator Module

Responsibilities:
1. Extract candidate proof trajectory
2. Build symbolic glossary
3. Sequentially translate nodes into FOL
4. Build formal proof package
5. Save proof package to disk

IMPORTANT:
- Translator NEVER solves logic
- Translator NEVER verifies proofs
- Translator ONLY formalizes reasoning trajectories
"""

import os
import json
from typing import Dict, Any, List
from config import *

# ============================================================
# CONFIG
# ============================================================

OUTPUT_DIR = "dataset/translated"

SYSTEM_PROMPT = """You are a STRICT, LOW-CREATIVITY formal logic translator.
Your ONLY job is to convert exact English sentences into First-Order Logic (FOL).

CRITICAL RULES:
1. HIGH FIDELITY: Translate EXACTLY what is written. Do not infer unstated facts.
2. ONTOLOGY STRICTNESS: You MUST use the exact predicates provided in the Symbolic Glossary. Do NOT invent aliases (e.g., if the glossary has LocatedIn, do NOT invent BuiltIn).
3. IDENTITY: If a sentence states two distinct entities are the exact same thing, you MUST use the equals sign (e.g., EmmetBuilding = BlakeMcFallBuilding).
4. ARITY CONSISTENCY: A predicate MUST always take the exact same number of arguments across all translations. Do NOT mix Predicate(x) and Predicate(x, y). Keep argument counts strictly uniform.
5. NO PARAPHRASING: Preserve the exact structural meaning.
6. Only return "UNPARSEABLE" if the sentence is completely impossible to formalize.
7. Prefer structurally faithful FOL over returning "UNPARSEABLE". Reuse existing predicates whenever semantically possible
"""

SYSTEM_PROMPT_GLOSSARY = """You are a STRICT symbolic glossary generator.
Your job is to extract exact predicates and entities. Do NOT invent aliases. Unify identical concepts under a single predicate name."""
# ============================================================
# TRANSLATOR
# ============================================================

class Translator:

    def __init__(
        self,
        graph_state,
        candidate_branch,
        llm_fn
    ):

        self.gs = graph_state
        self.branch = candidate_branch
        self.llm = llm_fn

        self.query = self.gs.get_query_text()

        # populated later
        self.proof_path = []
        self.glossary = {}
        self.translations = []

    # ============================================================
    # Utility
    # ============================================================

    def _clean_json(self, raw):

        if isinstance(raw, dict):
            return raw

        try:
            return json.loads(raw)
        except:
            return {}

    # ============================================================
    # STEP 1
    # Extract Ordered Proof Path
    # ============================================================

    def extract_proof_path(self):

        """
        Extract ordered unique proof trajectory.

        Important:
        We preserve logical order,
        but avoid retranslating identical nodes twice.
        """

        premise_ids = [
            nid
            for nid, node in self.gs.nodes.items()
            if node.get("role") == "premise"
        ]
        
        history = premise_ids + self.branch.get("history", [])

        ordered = []
        seen = set()

        for nid in history:

            if nid in seen:
                continue

            seen.add(nid)

            node = self.gs.nodes[nid]

            ordered.append({
                "node_id": nid,
                "text": node["text"],
                "kind": node.get("kind", "derived"),
                "role": node.get("role", "derived")
            })

        self.proof_path = ordered

        return ordered

    # ============================================================
    # STEP 2
    # Build Symbolic Glossary
    # ============================================================

    def build_glossary(self):

        """
        Build branch-local symbolic glossary.

        Goal:
        Prevent predicate drift.

        Example:
        "drinks coffee"
        "regularly drinks coffee"

        should stabilize into:
        Drinks(x)
        """

        joined = "\n".join(
            [f"- {x['text']}" for x in self.proof_path]
        )
        premise_text = "\n".join([
            f"{nid}: {node['text']}"
            for nid, node in self.gs.nodes.items()
            if node.get("role") == "premise"
        ])

        prompt = f"""
You are building a symbolic glossary for logical translation.

Original Query (MUST BE COVERED IN GLOSSARY):
{self.query}

Original Premises:
{premise_text}

Reasoning Path:
{joined}

Task:
Extract ALL unique entities and logical predicates from the Original Query, the Original Premises, AND the Reasoning Path. 
You MUST provide a comprehensive vocabulary that covers EVERY distinct concept mentioned across all three text blocks. 
Do not leave any concept behind.

Rules:
- Prefer short reusable predicate names
- Keep predicate names consistent
- Reuse semantically similar predicates
- Avoid redundant synonyms
- Avoid unnecessary abstraction
- Preserve original meaning
- Use PascalCase for predicates
- Use lowercase for variables/entities
- Keep predicates compact and solver-friendly
- Do NOT generate FOL yet
- Do NOT explain
- DO NOT infer unstated facts.
- DO NOT paraphrase semantics.
- ONLY formalize explicit meaning.
- If uncertain: return UNKNOWN_FORM instead of hallucinating.
Return ONLY valid JSON:

{{
  "entities": {{
    "rina": "rina"
  }},
  "predicates": {{
    "drinks coffee": "Drinks",
    "dependent on caffeine": "Dependent"
  }}
}}
"""

        res = self.llm(prompt, system_prompt=SYSTEM_PROMPT_GLOSSARY, temperature=TRANSLATOR_LLM_TEMPERATURE, top_p=TRANSLATOR_TOP_P)

        parsed = self._clean_json(res)

        entities = parsed.get("entities", {})
        predicates = parsed.get("predicates", {})
        
        if not isinstance(entities, dict):
            entities = {}
        
        if not isinstance(predicates, dict):
            predicates = {}
        
        self.glossary = {
            "entities": entities,
            "predicates": predicates
        }
        
        return self.glossary

    # ============================================================
    # STEP 3
    # Sequential Translation
    # ============================================================

    def translate_node(
        self,
        node,
        previous_translations
    ):

        """
        Translate ONE node into FOL.

        Translation is sequential/context-aware
        to preserve predicate consistency.
        """

        node_text = node["text"]
        if ENABLE_PREVIOUS_TRANSLATION_CONTEXT:
            prev_context = "\n".join([
                f"{x['node_id']}: {x['fol']}"
                for x in previous_translations[-MAX_PREVIOUS_TRANSLATIONS:]
            ])

        glossary_json = json.dumps(
            self.glossary,
            indent=2
        )

        prompt = f"""
You are translating natural language into First-Order Logic (FOL).

Symbolic glossary:
{glossary_json}

Previous translations:
{prev_context}

Current statement:
"{node_text}"

Rules:
- Reuse glossary predicates EXACTLY when applicable
- Keep entities consistent
- Use concise FOL
- Preserve logical meaning exactly
- Do NOT invent unnecessary predicates
- Do NOT explain
- Output ONE logical formula only
- Keep predicates solver-friendly
- Use standard FOL notation
- If full formalization is difficult, produce the closest structurally consistent symbolic approximation.

Return ONLY valid JSON:

{{
  "fol": "...",
  "confidence": 0.0-1.0,
  "predicates_used": [...],
  "entities_used": [...]
}}
"""

        res = self.llm(prompt, system_prompt=SYSTEM_PROMPT, temperature=TRANSLATOR_LLM_TEMPERATURE, top_p=TRANSLATOR_TOP_P)

        parsed = self._clean_json(res)
        fol = parsed.get("fol", "").strip()

        if not fol:
            fol = f"{UNPARSEABLE_TOKEN}({node['node_id']})"

        translation = {
            "node_id": node["node_id"],
            "text": node_text,
            "fol": fol,
            "role": node.get("role", "derived"),
            "confidence": parsed.get(
                "confidence",
                DEFAULT_CONFIDENCE
            ),
            "predicates_used": parsed.get(
                "predicates_used",
                []
            ),
            "entities_used": parsed.get(
                "entities_used",
                []
            )
        }

        return translation

    # ============================================================
    # STEP 4
    # Translate Entire Proof Path
    # ============================================================

    def translate_proof(self):

        translations = []

        for node in self.proof_path:

            translated = self.translate_node(
                node,
                translations
            )

            translations.append(translated)

        self.translations = translations

        return translations

    # ============================================================
    # STEP 5
    # Translate Query
    # ============================================================

    def translate_query(self):

        glossary_json = json.dumps(
            self.glossary,
            indent=2
        )

        prompt = f"""
You are translating a logical query into FOL.

Symbolic glossary:
{glossary_json}

Query:
"{self.query}"

Rules:
- ONTOLOGY STRICTNESS: Reuse glossary predicates EXACTLY. Do NOT invent new predicates.
- ARITY CONSISTENCY: You must use the exact same number of arguments every time you use a specific predicate.
- NO INFERENCE: Do not add logic that is not explicitly stated in the text.
- IDENTITY: If the sentence declares two things are the same, use '=' (e.g., x = y).
- Use "UNPARSEABLE" only if translation is impossible.
- Prefer structurally faithful approximation over "UNPARSEABLE".
- Output ONLY valid JSON.

Return ONLY valid JSON:

{{
  "fol": "..."
}}
"""

        res = self.llm(prompt, system_prompt=SYSTEM_PROMPT, temperature=TRANSLATOR_LLM_TEMPERATURE, top_p=TRANSLATOR_TOP_P)

        parsed = self._clean_json(res)
        fol = parsed.get("fol", "").strip()

        if not fol:
            fol = f"{UNPARSEABLE_QUERY_TOKEN}"

        return {
            "text": self.query,
            "fol": fol
        }

    # ============================================================
    # STEP 6
    # Build Final Proof Package
    # ============================================================

    def build_package(self):

        query_translation = self.translate_query()

        return {
            "query": query_translation,
            "glossary": self.glossary,
            "proof_path": self.proof_path,
            "translations": self.translations
        }

    # ============================================================
    # STEP 7
    # Save Package
    # ============================================================

    def save_package(self, package):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    
        # =========================
        # resolve example id safely
        # =========================
    
        example_id = "unknown"
    
        if hasattr(self.gs, "data"):
    
            example_id = self.gs.data.get(
                "example_id",
                "unknown"
            )
    
        elif hasattr(self.gs, "raw_data"):
    
            example_id = self.gs.raw_data.get(
                "example_id",
                "unknown"
            )
    
        elif hasattr(self.gs, "example_id"):
    
            example_id = self.gs.example_id
    
        save_path = os.path.join(
            OUTPUT_DIR,
            f"{example_id}.json"
        )
    
        with open(save_path, "w") as f:
            json.dump(package, f, indent=2)
    
        print("\n💾 Saved translated proof package:")
        print(save_path)

        # ============================================================
    # STEP 8
    # Append Translator Output
    # Into Orchestrator Artifact
    # ============================================================

    def append_to_orchestrator_output(self, package):

        example_id = "unknown"

        if hasattr(self.gs, "data"):

            example_id = self.gs.data.get(
                "example_id",
                "unknown"
            )

        elif hasattr(self.gs, "raw_data"):

            example_id = self.gs.raw_data.get(
                "example_id",
                "unknown"
            )

        elif hasattr(self.gs, "example_id"):

            example_id = self.gs.example_id

        orch_path = os.path.join(
            "dataset/orchestrator_outputs",
            f"{example_id}.json"
        )

        if not os.path.exists(orch_path):

            print("\n⚠️ Orchestrator artifact not found.")
            return

        # =========================
        # load existing artifact
        # =========================

        with open(orch_path, "r") as f:
            orch_data = json.load(f)

        # =========================
        # append translator output
        # =========================

        orch_data["translator_output"] = {
            "glossary": package["glossary"],
            "query": package["query"],
            "proof_path": package["proof_path"],
            "translations": package["translations"]
        }

        # =========================
        # save updated artifact
        # =========================

        with open(orch_path, "w") as f:
            json.dump(orch_data, f, indent=2)

        print("\n🧩 Appended translator output into orchestrator artifact.")
    
    # ============================================================
    # MAIN PIPELINE
    # ============================================================

    def run(self):
        if VERBOSE_TRANSLATOR:
            print("\n" + "="*60)
            print("🔤 TRANSLATOR START")
            print("="*60)

        # 1. proof path
        self.extract_proof_path()
        if VERBOSE_TRANSLATOR:
            print("\n📌 Proof Path:")
            for x in self.proof_path:
                print(f"{x['node_id']} -> {x['text']}")

        # 2. glossary
        self.build_glossary()

        if VERBOSE_GLOSSARY:
            print("\n📚 Glossary:")
            print(json.dumps(self.glossary, indent=2))

        # 3. translations
        self.translate_proof()
        if VERBOSE_TRANSLATIONS:
            print("\n🧠 FOL Translations:")
            for x in self.translations:
                print(f"\n{x['node_id']}")
                print("TEXT:", x["text"])
                print("FOL :", x["fol"])

        # 4. final package
        package = self.build_package()

        # 5. save
        self.save_package(package)
        self.append_to_orchestrator_output(package)

        return package