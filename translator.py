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
import re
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
# POST-PROCESSING FIXES
# These run AFTER the LLM translates, BEFORE Z3 sees anything.
# They fix well-known LLM translation failure modes in code,
# without touching prompts.
# ============================================================

def _extract_subject_entity(query_fol: str) -> str | None:
    """
    Pull the first lowercase constant from the query FOL.
    This is the 'subject' the problem is about.
    e.g. BlockDesign(pictureMemory) → 'pictureMemory'
    """
    candidates = re.findall(r'\(([a-z][a-zA-Z_0-9]*)\b', query_fol)
    # filter out quantifier variables
    skip = {'x', 'y', 'z', 'w', 'v', 'u'}
    for c in candidates:
        if c not in skip:
            return c
    return None


def fix_zero_arity(premises_fol: list, query_fol: str) -> list:
    """
    FIX 1: Zero-arity predicate bug.

    The LLM sometimes writes bare propositions like:
        (BlockDesign ∨ EventRelatedDesign)
    or lowercase:
        blockDesign ∨ eventRelatedDesign

    But then uses them as 1-arity predicates in the query:
        BlockDesign(pictureMemory) ∨ AcquireData(pictureMemory)

    Z3 sees these as completely different symbols → always Unknown.

    Fix: find predicates used with arguments in ANY translation,
    then rewrite bare uses of the same name to use the subject entity.
    """
    subject = _extract_subject_entity(query_fol)
    if not subject:
        return premises_fol

    # Collect all predicate names that appear WITH arguments anywhere
    # (premises + query combined)
    all_fol = premises_fol + [query_fol]
    predicates_with_args = set()
    for fol in all_fol:
        for match in re.finditer(r'\b([A-Za-z][A-Za-z0-9_]*)\s*\(', fol):
            predicates_with_args.add(match.group(1))

    fixed = []
    for fol in premises_fol:
        # Replace CapWord that appears WITHOUT parens, when that same
        # CapWord is used WITH parens elsewhere
        def repl_zero_arity(m):
            name = m.group(1)
            if name in predicates_with_args:
                return f'{name}({subject})'
            return name  # leave it alone

        # Match a capital-starting word NOT followed by (
        fol = re.sub(r'\b([A-Z][a-zA-Z0-9_]*)\b(?!\s*\()', repl_zero_arity, fol)

        # Also fix lowercase bare propositions: blockDesign ∨ ...
        # These are camelCase words appearing outside of predicate(arg) context
        def repl_lower_bare(m):
            name = m.group(1)
            # Only fix if a PascalCase version exists in our predicate set
            pascal = name[0].upper() + name[1:]
            if pascal in predicates_with_args or name in predicates_with_args:
                actual = name if name in predicates_with_args else pascal
                return f'{actual}({subject})'
            return name

        fol = re.sub(r'\b([a-z][a-zA-Z0-9_]+)\b(?!\s*\()', repl_lower_bare, fol)

        fixed.append(fol)

    return fixed


def fix_unparseable(premises_fol: list, query_fol: str) -> tuple:
    """
    FIX 2: UNPARSEABLE / UNKNOWN_QUERY_TRANSLATION tokens.

    When the LLM returns UNPARSEABLE for a premise, we drop that
    premise rather than passing a broken token to Z3 (which crashes).

    When the query is UNPARSEABLE/UNKNOWN, we return None to signal
    the solver should skip this branch entirely.

    Returns: (fixed_premises, fixed_query_or_None)
    """
    UNPARSEABLE_TOKENS = {
        'UNPARSEABLE', 'UNKNOWN_QUERY_TRANSLATION',
        'UNPARSEABLE_QUERY', 'UNKNOWN_FORM'
    }

    # Filter out unparseable premises (log them)
    fixed_premises = []
    for fol in premises_fol:
        stripped = fol.strip().upper()
        if any(tok in stripped for tok in UNPARSEABLE_TOKENS):
            print(f"[TRANSLATOR] Dropping unparseable premise: {fol[:80]}")
        else:
            fixed_premises.append(fol)

    # Handle unparseable query
    fixed_query = query_fol
    if any(tok in query_fol.strip().upper() for tok in UNPARSEABLE_TOKENS):
        print(f"[TRANSLATOR] Query is unparseable — branch will return Unknown.")
        fixed_query = None

    return fixed_premises, fixed_query


def fix_existential_grounding(premises_fol: list, query_fol: str) -> list:
    """
    FIX 3: Existential grounding bug.

    The LLM sometimes writes:
        ∃x (IsChopstick(x) ∧ EcoFriendly(x))

    when it should write:
        IsChopstick(chopsticksAtRestaurants) ∧ EcoFriendly(chopsticksAtRestaurants)

    This happens when a natural language sentence mentions a specific
    named entity but the LLM uses an existential instead of the constant.

    Fix: find all named constants in the query that also appear as
    premises (as plain assertions, not inside quantifiers), and for
    any existential premise that mentions the same predicates as the
    query entity, add a grounded assertion alongside it.
    """
    subject = _extract_subject_entity(query_fol)
    if not subject:
        return premises_fol

    # Find predicates the query requires for the subject
    query_preds = set(re.findall(r'\b([A-Z][a-zA-Z0-9_]*)\(' + re.escape(subject), query_fol))

    if not query_preds:
        return premises_fol

    extra_assertions = []
    for fol in premises_fol:
        # Check if this is a bare existential: ∃x (Pred(x) ∧ ...)
        # that mentions predicates relevant to the query subject
        if '∃' in fol or 'Exists' in fol:
            preds_in_exists = set(re.findall(r'\b([A-Z][a-zA-Z0-9_]*)\(x\)', fol))
            overlap = preds_in_exists & query_preds
            if overlap:
                # Add a grounded version: Pred(subject) for each matched pred
                for pred in overlap:
                    grounded = f'{pred}({subject})'
                    # Only add if not already asserted
                    if grounded not in ' '.join(premises_fol):
                        extra_assertions.append(grounded)
                        print(f"[TRANSLATOR] Grounding existential: added {grounded}")

    return premises_fol + extra_assertions


def apply_all_fixes(premises_fol: list, query_fol: str):
    """
    Apply all three post-processing fixes in order.
    Returns (fixed_premises, fixed_query)
    where fixed_query is None if the query is unparseable.
    """
    # Fix 2 first: remove broken tokens before other fixes run on them
    premises_fol, query_fol = fix_unparseable(premises_fol, query_fol)

    if query_fol is None:
        return premises_fol, None

    # Fix 1: zero-arity predicates
    premises_fol = fix_zero_arity(premises_fol, query_fol)

    # Fix 3: existential grounding
    # premises_fol = fix_existential_grounding(premises_fol, query_fol)

    return premises_fol, query_fol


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
        ####################################################################################################################
        # history = premise_ids + self.branch.get("history", [])

        # Build a lookup: dN -> thought text from orchestrator steps
        search_result_path = os.path.join(
            os.environ.get("PCGOT_ORCH_DIR", "dataset/orchestrator_outputs"),
            f"example_{self.gs.example_id}.json"
        )
        derived_node_texts = {}
        if os.path.exists(search_result_path):
            with open(search_result_path, "r") as f:
                cached = json.load(f)
            accepted_steps = [
                s for s in cached.get("steps", [])
                if s.get("accepted", False)
            ]
            for i, step in enumerate(accepted_steps):
                node_id = f"d{i+1}"
                derived_node_texts[node_id] = step["proposal"]["thought"]

        # Inject derived nodes into graph_state so translator can find them
        for nid, text in derived_node_texts.items():
            if nid not in self.gs.nodes:
                self.gs.nodes[nid] = {
                    "id": nid,
                    "text": text,
                    "role": "derived",
                    "kind": "derived",
                    "attrs": {}
                }

        history = premise_ids + self.branch.get("history", [])

        ordered = []
        seen = set()

        for nid in history:
            if nid in seen:
                continue
            seen.add(nid)
            if nid not in self.gs.nodes:
                print(f"[TRANSLATOR] Warning: node {nid} not found, skipping.")
                continue
            node = self.gs.nodes[nid]
            ordered.append({
                "node_id": nid,
                "text": node["text"],
                "kind": node.get("kind", "derived"),
                "role": node.get("role", "derived")
            })

        self.proof_path = ordered
        return ordered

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

Task:
Extract ALL unique entities and logical predicates from the Original Query, AND the Original Premises. 
You MUST provide a comprehensive vocabulary that covers EVERY distinct concept mentioned across the two text blocks. 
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
        node_role = node.get("role", "derived")

        if node_role == "premise":

            role_instruction = """
        Translate exactly.
        Preserve logical structure faithfully.
        Do not simplify.
        """

        else:

            role_instruction = """
        This is a derived reasoning statement.

        IMPORTANT:
        - Do NOT invent implications.
        - Do NOT invent causal rules.
        - Do NOT introduce new logical operators.
        - If a conclusion is asserted, translate the asserted conclusion directly.
        - Prefer facts over implications.
        - Reuse glossary predicates whenever possible.
        """

        if ENABLE_PREVIOUS_TRANSLATION_CONTEXT:
            prev_context = "\n".join([
                f"{x['node_id']}: {x['fol']}"
                for x in previous_translations[-MAX_PREVIOUS_TRANSLATIONS:]
            ])

        glossary_json = json.dumps(
            self.glossary,
            indent=2
        )
        predicate_inventory = "\n".join(
            self.glossary.get(
                "predicates",
                {}
            ).values()
        )

        prompt = f"""
You are translating natural language into First-Order Logic (FOL).

Symbolic glossary:
{glossary_json}

Allowed predicate inventory:
{predicate_inventory}

Previous translations:
{prev_context}

Current statement:
"{node_text}"

Role-specific instructions:
{role_instruction}

Rules:
- Reuse glossary predicates EXACTLY.
- Do NOT create aliases.
- Do NOT create synonyms.
- If a glossary predicate already exists, you MUST use it.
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

        allowed = set(self.glossary.get("predicates",{}).values())

        used = set(parsed.get("predicates_used",[]))

        invalid = used - allowed

        if invalid:
            print(
                f"\n[TRANSLATOR WARNING]"
                f" Unknown predicates: {invalid}"
            )

            print(f"Node: {node_text}")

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


    def build_predicate_inventory(self):

        inventory = {}

        pattern = r'([A-Za-z_][A-Za-z0-9_]*)\((.*?)\)'

        for t in self.translations:

            fol = t["fol"]

            matches = re.findall(pattern, fol)

            for pred, args in matches:

                arity = len(
                    [x for x in args.split(",") if x.strip()]
                )

                if pred not in inventory:

                    inventory[pred] = arity

        return inventory

    # ============================================================
    # STEP 5
    # Translate Query
    # ============================================================

    def translate_query(self, predicate_inventory):

        glossary_json = json.dumps(
            self.glossary,
            indent=2
        )
        inventory_text = "\n".join(
            [
                f"{p}/{a}"
                for p, a in predicate_inventory.items()
            ]
        )
        premise_fol_context = "\n".join(
            [
                f"{t['node_id']}: {t['fol']}"
                for t in self.translations
                if t["role"] == "premise"
            ]
        )
        prompt = f"""
You are translating a logical query into FOL.

Symbolic glossary:
{glossary_json}

Translated Premise Predicate Inventory:
{inventory_text}

Translated Premises:
{premise_fol_context}

Query:
"{self.query}"

Critical Rules:
- You MUST use ONLY predicates listed in the Translated Premise Predicate Inventory.
- You MUST preserve their arity exactly.
- You MAY NOT invent new predicates.
- You MAY NOT invent aliases.
- If the query concept cannot be expressed using the inventory predicates, return:  UNKNOWN_QUERY_TRANSLATION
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
    # (with post-processing fixes applied here)
    # ============================================================

    def build_package(self):

        predicate_inventory = (
            self.build_predicate_inventory()
        )

        query_translation = self.translate_query(
            predicate_inventory
        )

        # --------------------------------------------------------
        # POST-PROCESSING: Apply all three fixes before Z3 sees
        # anything. This is purely code-level repair — no extra
        # LLM calls needed.
        # --------------------------------------------------------
        premises_fol = [
            t["fol"]
            for t in self.translations
            if t["role"] == "premise"
        ]
        query_fol = query_translation["fol"]

        fixed_premises, fixed_query = apply_all_fixes(
            premises_fol, query_fol
        )

        # Write fixed FOL back into translations
        premise_nodes = [t for t in self.translations if t["role"] == "premise"]
        for i, node in enumerate(premise_nodes):
            if i < len(fixed_premises):
                node["fol"] = fixed_premises[i]
            node["fol_fixed"] = True  # mark so we know it was post-processed

        # Write fixed query back
        if fixed_query is not None:
            query_translation["fol"] = fixed_query
        else:
            query_translation["fol"] = UNPARSEABLE_QUERY_TOKEN
        # --------------------------------------------------------

        return {
            "query": query_translation,
            "glossary": self.glossary,
            "proof_path": self.proof_path,
            "translations": self.translations,
            "glossary_predicates": list(
                self.glossary.get(
                    "predicates",
                    {}
                ).values()
            ),
            "predicate_inventory": predicate_inventory,
        }

    # ============================================================
    # STEP 7
    # Save Package
    # ============================================================

    def save_package(self, package):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    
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
    # Append Translator Output Into Orchestrator Artifact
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

        with open(orch_path, "r") as f:
            orch_data = json.load(f)

        orch_data["translator_output"] = {
            "glossary": package["glossary"],
            "query": package["query"],
            "proof_path": package["proof_path"],
            "translations": package["translations"]
        }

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

        # 4. final package (post-processing fixes applied inside)
        package = self.build_package()

        # 5. save
        self.save_package(package)
        self.append_to_orchestrator_output(package)

        return package