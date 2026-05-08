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


# ============================================================
# CONFIG
# ============================================================

OUTPUT_DIR = "dataset/translated"

MAX_GLOSSARY_RETRIES = 3
MAX_TRANSLATION_RETRIES = 3

MAX_PREVIOUS_TRANSLATIONS = 5

DEFAULT_CONFIDENCE = 0.5

SYSTEM_PROMPT = "You are a strict formal logic translator."

SYSTEM_PROMPT_GLOSSARY = "You are a symbolic glossary generator."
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

        history = self.branch.get("history", [])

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

        prompt = f"""
You are building a symbolic glossary for logical translation.

Task:
Extract canonical entities and predicates from the proof trajectory.

Proof trajectory:
{joined}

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

        res = self.llm(prompt, system_prompt=SYSTEM_PROMPT)

        parsed = self._clean_json(res)

        self.glossary = {
            "entities": parsed.get("entities", {}),
            "predicates": parsed.get("predicates", {})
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

Return ONLY valid JSON:

{{
  "fol": "...",
  "confidence": 0.0-1.0,
  "predicates_used": [...],
  "entities_used": [...]
}}
"""

        res = self.llm(prompt, system_prompt=SYSTEM_PROMPT)

        parsed = self._clean_json(res)

        translation = {
            "node_id": node["node_id"],
            "text": node_text,
            "fol": parsed.get("fol", ""),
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
- Reuse glossary predicates EXACTLY
- Preserve query meaning exactly
- Use concise FOL
- Do NOT explain

Return ONLY valid JSON:

{{
  "fol": "..."
}}
"""

        res = self.llm(prompt, system_prompt=SYSTEM_PROMPT_GLOSSARY)

        parsed = self._clean_json(res)

        return {
            "text": self.query,
            "fol": parsed.get("fol", "")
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

        example_id = self.gs.raw_data.get(
            "example_id",
            "unknown"
        )

        save_path = os.path.join(
            OUTPUT_DIR,
            f"{example_id}.json"
        )

        with open(save_path, "w") as f:
            json.dump(package, f, indent=2)

        print("\n💾 Saved translated proof package:")
        print(save_path)

    # ============================================================
    # MAIN PIPELINE
    # ============================================================

    def run(self):

        print("\n" + "="*60)
        print("🔤 TRANSLATOR START")
        print("="*60)

        # 1. proof path
        self.extract_proof_path()

        print("\n📌 Proof Path:")
        for x in self.proof_path:
            print(f"{x['node_id']} -> {x['text']}")

        # 2. glossary
        self.build_glossary()

        print("\n📚 Glossary:")
        print(json.dumps(self.glossary, indent=2))

        # 3. translations
        self.translate_proof()

        print("\n🧠 FOL Translations:")
        for x in self.translations:
            print(f"\n{x['node_id']}")
            print("TEXT:", x["text"])
            print("FOL :", x["fol"])

        # 4. final package
        package = self.build_package()

        # 5. save
        self.save_package(package)

        return package