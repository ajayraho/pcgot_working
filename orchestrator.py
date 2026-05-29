from typing import Dict, Any, List
import re
import math
import copy
from config import *
from policy_model import PolicyModel

# =========================
# Helpers (plug your embed fn here)
# =========================

def cosine(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class Orchestrator:
    def __init__(
        self,
        graph_state,
        llm_fn,
        embed_fn,
        nli_fn
    ):
        self.llm_calls = 0
        self.total_branches = 0

        self.gs = graph_state
        self.llm = llm_fn
        self.embed = embed_fn

        # runtime
        self.step_count = 0
        self.max_steps = MAX_STEPS

        # cache embeddings
        self.node_embeddings = {}
        self.node_depths = {} # NEW: Track derivation depth
        for nid, node in self.gs.nodes.items():
            self.node_embeddings[nid] = self.embed(node["text"])
            self.node_depths[nid] = 0 # Original premises have depth 0

        self.query = self.gs.get_query_text()

        # NEW: Trajectory Buffer
        self.trajectory_samples = []

        # NEW: Save a strict list of ONLY the original premise embeddings for grounding
        self.premise_embeddings = [self.embed(node["text"]) for nid, node in self.gs.nodes.items() if node.get("role") == "premise"]


        # =========================
        # Decompose query into atomic targets
        # =========================
        
        self.goal_targets = self._decompose_query(self.query)
        
        # embedding per target
        self.goal_target_embeddings = [
            self.embed(t)
            for t in self.goal_targets
        ]
        
        # fallback full-query embedding
        self.query_emb = self.embed(self.query)

        # beam
        self.beam_size = INITIAL_BEAM_SIZE
        self.max_beam = MAX_BEAM_SIZE

        self.branches = [
            {
                "last_node": None,
                "score": 0.0,
                "history": [],
                "streak": 0,
                "trajectory_embedding": None
            }
        ]

        self.previous_embeddings = []

        self.steps_trace = []

        # =========================
        # GoT config
        # =========================
        self.enable_adaptive_got = ENABLE_ADAPTIVE_GOT
        self.got_similarity_threshold = GOT_SIMILARITY_THRESHOLD
        self.got_min_branch_score = GOT_MIN_BRANCH_SCORE
        self.max_got_pairs = MAX_GOT_PAIRS

        self.nli = nli_fn

        self.high_progress_streak = 0


        if ENABLE_RL_POLICY:
            self.policy_model = PolicyModel()
        else:
            self.policy_model = None

    def _normalize_text(self, text):
        text = text.lower().strip()
        text = text.replace(".", "")
        text = text.replace(",", "")
        return " ".join(text.split())
    
    def _build_trajectory_sample(self, branch, thought, score, confidence, relevance, progress, logic_score, trust_decay, accepted, reason="ACCEPTED", is_got_merge=False, node_depth=0,avg_branch_score=0.0, max_branch_score=0.0, min_branch_score_runtime=0.0,runtime_beam_size=None):
        return {
            "step_index": self.step_count,
            "query": self.query,
            "thought": thought,
            "accepted": int(accepted),
            "reason": reason,
            "branch_depth": len(branch["history"]),
            "node_depth": node_depth,
            "confidence": float(confidence),
            "relevance": float(relevance),
            "progress": float(progress),
            "logic_score": float(logic_score),
            "trust_decay": float(trust_decay),
            "beam_size": (runtime_beam_size if runtime_beam_size is not None else len(self.branches)),
            "final_step_score": float(score),
            "branch_total_score": float(branch.get("score", 0.0)),
            "candidate_support": int(branch.get("completed", False)),
            "is_completed_branch": int(branch.get("completed", False)),
            "thought_length": len(str(thought).split()),
            "query_similarity": float(cosine(self.embed(thought), self.query_emb)),
            "num_used_nodes": len(branch.get("history", [])),
            "graph_node_count": len(self.gs.nodes),
            "graph_edge_count": len(self.gs.edges),
            "current_streak": branch.get("streak", 0),
            "is_got_merge": int(is_got_merge),
            # =========================
            # Ablation / Policy Analysis
            # =========================
            "beam_mode": "CoT" if self.beam_size == 1 else "ToT",
            "beam_capacity": self.max_beam,
            "adaptive_got_enabled": int(self.enable_adaptive_got),
            "got_trigger_threshold": self.got_similarity_threshold,
            "branch_overlap_limit": MAX_BRANCH_OVERLAP,
            "min_branch_score": MIN_BRANCH_SCORE,
            "premise_grounding_threshold": MIN_PREMISE_GROUNDING,
            "max_query_similarity": MAX_QUERY_SIMILARITY,
            # =========================
            # Search-State Features
            # =========================
            "num_goal_targets": len(self.goal_targets),
            "num_previous_embeddings": len(self.previous_embeddings),
            "avg_branch_score": float(avg_branch_score),
            "max_branch_score": float(max_branch_score),
            "min_branch_score_runtime": float(min_branch_score_runtime)
        }
    
    # =========================
    # Utility
    # =========================
    def _normalize(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        return text.strip()

    def _decompose_query(self, query):

        prompt = f"""
You are a logical query decomposer.

Task:
Break the query into atomic goal propositions.

Rules:
- Preserve original meaning
- Split conjunctions/disjunctions into separate targets
- Keep entity names intact
- Do NOT infer new facts
- Do NOT explain
- Do NOT solve
- Keep targets concise
- Each target must be independently searchable

Examples:

Query:
"Rina jokes about caffeine or is unaware that caffeine is a drug."

Output:
{{
  "targets": [
    "Rina jokes about caffeine",
    "Rina is unaware that caffeine is a drug"
  ]
}}

Query:
"Alex is smart and cold."

Output:
{{
  "targets": [
    "Alex is smart",
    "Alex is cold"
  ]
}}

Query:
"If Bob is furry then Bob is young."

Output:
{{
  "targets": [
    "Bob is young"
  ]
}}

Now decompose:

Query:
"{query}"

Return ONLY JSON:
{{
  "targets": [...]
}}
"""
    
        try:
    
            res = self.llm(prompt)
            self.llm_calls += 1
    
            targets = res.get("targets", [])
    
            # cleanup
            cleaned = []
    
            for t in targets:
    
                if not isinstance(t, str):
                    continue
    
                t = t.strip()
    
                if len(t) < 3:
                    continue
    
                cleaned.append(t)
    
            # fallback
            if not cleaned:
                return [query]
    
            return cleaned
    
        except Exception:
            return [query]
    
            
    def _is_repetition(self, emb, progress):

        # =========================================================
        # IMPORTANT:
        # Near the goal, thoughts naturally become semantically
        # similar because reasoning converges.
        #
        # So:
        # high similarity != bad repetition
        #
        # We only reject repetition if the thought is:
        #   1. very similar to previous thoughts
        #   2. AND not close to the goal
        # =========================================================

        for prev in self.previous_embeddings:
            sim = cosine(emb, prev)
            
            # Use your REPETITION_THRESHOLD (0.92) or hardcode 0.95
            if sim > REPETITION_THRESHOLD and abs(progress) < 0.02:
                return True
                
        return False

    def _progress(self, new_emb, prev_emb):

        if prev_emb is None:
            return 0.0
    
        new_score = max(
            cosine(new_emb, tgt_emb)
            for tgt_emb in self.goal_target_embeddings
        )
    
        prev_score = max(
            cosine(prev_emb, tgt_emb)
            for tgt_emb in self.goal_target_embeddings
        )
    
        return new_score - prev_score

    def _logical_relation_score(self, thought):
        """
        NLI-based logical scoring.
        Allows neutral bridge steps to survive, but ruthlessly kills contradictions.
        """
        nli = self.nli(thought, self.query)
    
        entailment = nli["entailment"]
        neutral = nli["neutral"]
        contradiction = nli["contradiction"]
    
        # Give 'Neutral' a small credit for bridge steps; heavily penalize contradictions
        final = (0.8 * entailment + 0.15 * neutral - 1.0 * contradiction)
    
        return {
            "entailment": entailment,
            "neutral": neutral,
            "contradiction": contradiction,
            "score": final
        }


    def _is_support_trajectory(self, thought):
        thought_emb = self.embed(thought)
    
        # =========================
        # similarity to decomposed targets
        # =========================
    
        target_sim = max(
            cosine(thought_emb, tgt_emb)
            for tgt_emb in self.goal_target_embeddings
        )
    
        # =========================
        # similarity to FULL query
        # =========================
    
        full_query_sim = cosine(
            thought_emb,
            self.query_emb
        )

        combined_semantic = (
            SUPPORT_SEMANTIC_WEIGHT * full_query_sim
            + SUPPORT_TARGET_WEIGHT * target_sim
        )
        # =========================
        # logical relation
        # =========================
    
        logic = self._logical_relation_score(thought)
    
        entailment = logic["entailment"]
        contradiction = logic["contradiction"]
    
        # =========================
        # basic sanity
        # =========================
    
        thought_words = set(
            self._normalize(thought).split()
        )
    
        concise = len(thought_words) < MAX_SUPPORT_WORDS
    
        # =========================
        # first-stage filter
        # =========================
    
        if not (
            combined_semantic > MIN_SUPPORT_SEMANTIC
            and entailment > MIN_SUPPORT_ENTAILMENT
            and contradiction < MAX_SUPPORT_CONTRADICTION
            and concise
        ):
            return False

        # =========================
        # FINAL STRICT COMPLETION CHECK
        # =========================
    
        prompt = f"""
Goal:
{self.query}

Candidate conclusion:
{thought}

Task:
Determine whether the Candidate conclusion is logically sufficient to support the Goal.

Important:
- Related topics are NOT enough.
- Being semantically similar is NOT enough.
- The Candidate must either:
  1. directly express the Goal,
  OR
  2. be a logically equivalent reformulation,
  OR
  3. strongly entail the Goal.

Reject:
- weaker claims
- broader claims
- partially related claims
- prerequisite facts
- category membership alone

Examples:

Goal:
"Miroslav Venhoda loved music."

Candidate:
"Miroslav Venhoda is a musician."

Output:
{{"match": false}}

Goal:
"A Czech person wrote a book in 1946."

Candidate:
"Miroslav Venhoda, a Czech, published a book in 1946."

Output:
{{"match": true}}

Return ONLY JSON:
{{"match": true/false}}
"""
    
        try:
    
            res = self.llm(prompt)
            self.llm_calls += 1
    
            return bool(res.get("match", False))
    
        except Exception:
    
            return False


    # =========================
    # Node Selection (embedding-based)
    # =========================

    def select_nodes_for_branch(self, branch):
        # =========================
        # Small graph -> give almost full context
        # =========================
    
        usable_nodes = []
    
        for nid, node in self.gs.nodes.items():
    
            # NEVER leak query into premises
            if node.get("role") == "goal":
                continue
    
            usable_nodes.append((nid, node))
    
        # For small problems, don't over-filter
        if len(usable_nodes) <= 8:
            return [nid for nid, _ in usable_nodes]
    
        # =========================
        # Current branch state
        # =========================
    
        if branch["last_node"]:
            current = branch["last_node"]
            current_emb = self.node_embeddings[current]
        else:
            current = usable_nodes[0][0]
            current_emb = self.node_embeddings[current]
    
        trajectory_emb = branch.get("trajectory_embedding")
    
        scored = []
    
        for nid, node in usable_nodes:
    
            emb = self.node_embeddings[nid]
    
            # relevance to query
            query_score = max(cosine(emb, tgt_emb)for tgt_emb in self.goal_target_embeddings)
    
            # relevance to current reasoning position
            current_score = cosine(emb, current_emb)
    
            # redundancy penalty
            redundancy_penalty = 0.0
    
            if trajectory_emb is not None:
                redundancy_penalty = cosine(emb, trajectory_emb)
    
            # final retrieval score
            score = (
                NODE_QUERY_RELEVANCE_WEIGHT * query_score
                + NODE_CURRENT_REASONING_WEIGHT * current_score
                - NODE_REDUNDANCY_PENALTY_WEIGHT * redundancy_penalty
            )
    
            scored.append((nid, score))
    
        scored.sort(key=lambda x: x[1], reverse=True)
    
        selected = []
    
        for nid, _ in scored:
    
            if nid not in selected:
                selected.append(nid)
    
            if len(selected) >= MAX_SELECTED_NODES:
                break
    
        return selected

    # =========================
    # Prompt
    # =========================

    def build_prompt(self, node_ids):

        node_texts = [f"{nid}: {self.gs.get_text(nid)}" for nid in node_ids]
    
        return f"""
Goal to Prove:
{self.query}

Current Established Statements:
{chr(10).join(node_texts)}

Task:
You are a strict mathematical theorem prover. 
1. Analyze the EXACT predicates and entities in the "Goal to Prove".
2. Identify the specific logical condition or relationship that is currently MISSING from the "Current Established Statements".
3. Generate EXACTLY {NUM_THOUGHTS_PER_STEP} DISTINCT candidate deductions.
    The candidates MUST represent competing proof hypotheses toward the Goal.
    Each candidate should differ in one or more of:
    - selected premises
    - intermediate entities
    - logical direction
    - supporting evidence

    Avoid:
    A) Continuing the same chain:
    BAD:
    A -> B
    B -> C
    C -> D
    B) Paraphrases:
    BAD:
    LG34 cheaper
    LG34 costs less
    C) Renaming:
    BAD:
    Avocados
    Avocadoes

  The candidates should explore DIFFERENT proof trajectories rather than sequential steps.

Rules for VALID Logic:
- Modus Ponens (If A implies B, and A is true, therefore B is true).
- Modus Tollens (If A implies B, and B is false, therefore A is false).
- Disjunctive Syllogism (Either A or B is true; A is false; therefore B is true).
- Universal Instantiation (If a rule applies to all X, it applies to a specific X).

Rules for STRICTLY BANNED Logic:
Rules for STRICTLY BANNED Logic:
- NEVER invent biconditionals ("iff", "if and only if") unless explicitly stated.
- NEVER reverse implications (If A implies B, you CANNOT claim B implies A).
- NEVER invert implications (If A implies B, you CANNOT claim Not A implies Not B).
    1. NEVER introduce new logical operators, predicates, entities, or relations not grounded in the provided statements.
    
    BAD:
    Invent:
    PlayerFromCountry(x)
    
    GOOD:
    Reuse:
    PlaysFor(x, team)
    
    2. NEVER invent new implication rules.
    
    BAD:
    If A then B
    
    UNLESS such implication already exists in premises.
    
    3. NEVER reverse implications.
    If A implies B:
    you CANNOT infer B implies A
    
    4. NEVER invert implications.
    If A implies B:
    you CANNOT infer not A implies not B
    
    5. NEVER invent biconditionals.
    A implies B DOES NOT imply A bi-implies B
    
    6. Every deduction MUST remain grounded in at least one provided statement.
    
    BAD:
    new ontology
    invented abstractions
    invented universal rules
    
    GOOD:
    direct deduction
    instantiation
    attribute inference
    supported relation inference
    

Constraints:
- STRICT VOCABULARY: You MUST use the exact predicate names, entity names, and argument orders from the Statements. Do NOT invent synonyms (e.g., use "DevelopedBy", do not invent "CreatorOf").
- Do NOT aimlessly combine facts just because they share a word. The derivation MUST explicitly target the Goal.
- Use ONLY the provided statements.
- Prefer combining 1-2 statements.
- Each candidate must be a short deduction (<15 words).
- Prefer atomic facts over long chains.
- Avoid multi-hop derivations in one step.
- Do NOT explain your reasoning.
- Do NOT use phrases like "Therefore" or "By p1".
- Do NOT just repeat the Goal.

Return EXACTLY this JSON format and nothing else:
{{
  "candidates": [
    {{
      "thought": "...",
      "confidence": 0.0-1.0,
      "used_nodes": ["p1","p2"]
    }},
    {{
      "thought": "...",
      "confidence": 0.0-1.0,
      "used_nodes": ["p2","p4"]
    }},
    {{
      "thought": "...",
      "confidence": 0.0-1.0,
      "used_nodes": ["p3"]
    }}
  ]
}}
"""

    # =========================
    # Step (Beam + Adaptive)
    # =========================

    def step(self):

        self.step_count += 1
        new_branches = []
        all_progress = []

        runtime_beam_size = len(self.branches)

        for branch in self.branches:
            avg_branch_score = 0.0
            max_branch_score = 0.0
            min_branch_score_runtime = 0.0
            if branch.get("completed", False):
                new_branches.append(branch)
                continue

            node_ids = self.select_nodes_for_branch(branch)
            prompt = self.build_prompt(node_ids)

            res = self.llm(prompt)
            self.llm_calls += 1

            if isinstance(res, list):
                candidates = res
            else:
                candidates = res.get("candidates", [])

            if not candidates:
                continue

            candidate_pool = []
            seen_normalized = set()

            # =========================================================
            # Evaluate EACH generated candidate independently
            # =========================================================

            for cand in candidates:

                thought = cand.get("thought", "").strip()
                confidence = cand.get("confidence", 0.5)
                used_nodes = cand.get("used_nodes", node_ids[:1])

                if not thought:
                    continue

                # -----------------------------------------------------
                # Normalize to avoid duplicate/paraphrase spam
                # -----------------------------------------------------

                normalized = self._normalize_text(thought)

                if normalized in seen_normalized:
                    continue

                seen_normalized.add(normalized)

                # -----------------------------------------------------
                # Existing scoring pipeline
                # KEEP YOUR CURRENT LOGIC HERE
                # -----------------------------------------------------

                emb = self.embed(thought)
                relevance = max(
                    (cosine(emb, tgt_emb)
                    for tgt_emb in self.goal_target_embeddings),
                    default=0.0
                )

                logic = self._logical_relation_score(thought)
                logic_score = logic["score"]

                temp_score = (
                    0.6 * relevance
                    + 0.4 * logic_score
                )

                candidate_pool.append({
                    "thought": thought,
                    "confidence": confidence,
                    "used_nodes": used_nodes,
                    "emb": emb,
                    "temp_score": temp_score
                })

            # =========================================================
            # Sort candidates by score
            # =========================================================

            candidate_pool.sort(
                key=lambda x: x["temp_score"],
                reverse=True
            )

            # =========================================================
            # Conservative expansion
            # Only keep top 2 candidates MAX
            # =========================================================

            top_candidates = []

            local_embs = []

            for cand in candidate_pool:

                emb = cand["emb"]

                redundant = False

                for e in local_embs:

                    if cosine(emb, e) > 0.92:
                        redundant = True
                        break

                if redundant:
                    continue

                local_embs.append(emb)
                top_candidates.append(cand)

                if len(top_candidates) >= 2:
                    break

            # =========================================================
            # NOW create branches only for survivors
            # =========================================================

            local_created_branches = []

            for cand in top_candidates:
                thought = cand["thought"]
                confidence = cand["confidence"]
                used_nodes = cand["used_nodes"]
                emb = cand["emb"]

                # =========================
                # Trust Decay Logic
                # =========================
                # Find the max depth of the parents used for this thought
                parent_depths = [self.node_depths.get(src, 0) for src in used_nodes]
                node_depth = max(parent_depths) + 1 if parent_depths else 1
                
                # Decay trust by 15% for every generation past the first derivation
                trust_decay = max(
                    MIN_TRUST_DECAY,
                    TRUST_DECAY_BASE ** (node_depth - 1)
                )

                # =========================
                # ECHO PENALTY: Prevent Query Copying
                # =========================
                sim_to_full_query = cosine(emb, self.query_emb)
                if sim_to_full_query > MAX_QUERY_SIMILARITY:
                    self.steps_trace.append({
                        "step_index": self.step_count,
                        "strategy": "CoT" if self.beam_size == 1 else "ToT",
                        "accepted": False,
                        "proposal": {
                            "thought": thought,
                            "confidence": confidence,
                            "used_nodes": used_nodes
                        },
                        "final_score": 0.0,
                        "reason": "ECHO_PENALTY" # Logs that we killed a parrot
                    })

                    self._log_step_event(
                        branch=branch,
                        thought=thought,
                        score=0.0,
                        confidence=confidence,
                        progress=0.0,
                        logic_score=0.0,
                        accepted=False,
                        reason="ECHO_PENALTY"
                    )

                    if ENABLE_TRAJECTORY_LOGGING and SAVE_REJECTED_TRAJECTORIES:
                        self.trajectory_samples.append(
                            self._build_trajectory_sample(
                                branch, thought, 0.0, confidence,
                                0.0, 0.0, 0.0,
                                trust_decay, False,
                                "ECHO_PENALTY",
                                False, node_depth, runtime_beam_size=runtime_beam_size,
                            )
                        )
                    continue

                # =========================
                # NEW: PREMISE GROUNDING PENALTY
                # =========================
                # The thought MUST mathematically resemble at least one original premise
                premise_support = max(cosine(emb, p_emb) for p_emb in self.premise_embeddings)
                
                if premise_support < MIN_PREMISE_GROUNDING:
                    self.steps_trace.append({
                        "step_index": self.step_count,
                        "strategy": "CoT" if self.beam_size == 1 else "ToT",
                        "accepted": False,
                        "proposal": {
                            "thought": thought,
                            "confidence": confidence,
                            "used_nodes": used_nodes
                        },
                        "final_score": 0.0,
                        "reason": f"UNGROUNDED_HALLUCINATION (Support: {round(premise_support, 2)})"
                    })

                    if ENABLE_TRAJECTORY_LOGGING and SAVE_REJECTED_TRAJECTORIES:
                        self.trajectory_samples.append(
                            self._build_trajectory_sample(
                                branch, thought, 0.0, confidence,
                                0.0, 0.0, 0.0,
                                trust_decay, False,
                                "UNGROUNDED_HALLUCINATION",
                                False, node_depth, runtime_beam_size=runtime_beam_size
                            )
                        )
                    continue

                prev_emb = None
                if branch["last_node"]:
                    prev_emb = self.node_embeddings[branch["last_node"]]

                progress = self._progress(emb, prev_emb)
                all_progress.append(progress)

                relevance = max(
                    (cosine(emb, tgt_emb)
                    for tgt_emb in self.goal_target_embeddings),
                    default=0.0
                )

                logic = self._logical_relation_score(thought)
                logic_score = logic["score"]

                # Apply trust decay ONLY to the LLM's confidence, not the hard metrics
                # score = (
                #     CONFIDENCE_WEIGHT * (confidence * trust_decay)
                #     + RELEVANCE_WEIGHT * relevance
                #     + PROGRESS_WEIGHT * max(progress, 0)
                #     + LOGIC_WEIGHT * logic_score
                # )
                # ABOVE COMMENTED TO HOUSE RL-INFERENCE CHANGES
                heuristic_score = (
                    CONFIDENCE_WEIGHT * (confidence * trust_decay)
                    + RELEVANCE_WEIGHT * relevance
                    + PROGRESS_WEIGHT * max(progress, 0)
                    + LOGIC_WEIGHT * logic_score
                )

                policy_score = 0.0

                if ENABLE_RL_POLICY:

                    rl_state = {
                        "confidence": float(confidence),
                        "relevance": float(relevance),
                        "progress": float(progress),
                        "logic_score": float(logic_score),
                        "trust_decay": float(trust_decay),
                        "branch_depth": len(branch["history"]),
                        "beam_size": self.beam_size,
                        "current_streak": branch.get("streak", 0),
                        "graph_node_count": len(self.gs.nodes),
                        "graph_edge_count": len(self.gs.edges),
                        "num_used_nodes": len(used_nodes),
                        "thought_length": len(thought.split()),
                        "num_facts": len(self.gs.get_premises()),
                        "is_got_merge": False,
                        "avg_branch_score": avg_branch_score,
                        "max_branch_score": max_branch_score,
                        "min_branch_score_runtime": min_branch_score_runtime,
                    }

                    policy_score = self.policy_model.predict_value(
                        rl_state
                    )

                if ENABLE_RL_POLICY and ENABLE_HYBRID_SCORING:

                    score = (
                        RL_POLICY_WEIGHT * policy_score
                        + HEURISTIC_WEIGHT * heuristic_score
                    )
                    print(f"         Policy Score: {round(policy_score, 3)}")
                    print(f"         Heuristic Score: {round(heuristic_score, 3)}")
                    print(f"         Combined Score: {round(score, 3)}")

                elif ENABLE_RL_POLICY:

                    score = policy_score

                else:

                    score = heuristic_score
                print(f"   ⚙️ [Branch Eval] {thought}")
                print(f"      Score: {round(score, 3)} | Trust: {round(trust_decay, 2)} | Logic: {round(logic_score, 2)}")

                # RL LOGS
                if ENABLE_RL_POLICY and RL_DEBUG_LOGS:
                    print(f"      Heuristic : {round(heuristic_score, 3)}")
                    print(f"      Policy    : {round(policy_score, 3)}")
                # =========================
                # repetition AFTER proof check
                # =========================
                
                if self._is_repetition(emb, progress):
                
                    self.steps_trace.append({
                        "step_index": self.step_count,
                        "strategy": "CoT" if self.beam_size == 1 else "ToT",
                        "accepted": False,
                        "proposal": {
                            "thought": thought,
                            "confidence": confidence,
                            "used_nodes": used_nodes
                        },
                        "final_score": 0.0
                    })

                    self._log_step_event(
                        branch=branch,
                        thought=thought,
                        score=0.0,
                        confidence=confidence,
                        progress=progress,
                        logic_score=logic_score,
                        accepted=False,
                        reason="REPETITION"
                    )

                    if ENABLE_TRAJECTORY_LOGGING and SAVE_REJECTED_TRAJECTORIES:
                        self.trajectory_samples.append(
                            self._build_trajectory_sample(
                                branch, thought, 0.0, confidence, 
                                relevance, progress, logic_score, 
                                trust_decay, False, "REPETITION",
                                False, node_depth, runtime_beam_size=runtime_beam_size,
                            )
                        )
                    continue

                if score < MIN_BRANCH_SCORE:
                    self.steps_trace.append({
                        "step_index": self.step_count,
                        "strategy": "CoT" if self.beam_size == 1 else "ToT",
                        "accepted": False,
                        "proposal": {
                            "thought": thought,
                            "confidence": confidence,
                            "used_nodes": used_nodes
                        },
                        "final_score": score
                    })
                    self._log_step_event(
                        branch=branch,
                        thought=thought,
                        score=score,
                        confidence=confidence,
                        progress=progress,
                        logic_score=logic_score,
                        accepted=False,
                        reason="LOW_SCORE"
                    )

                    if ENABLE_TRAJECTORY_LOGGING and SAVE_REJECTED_TRAJECTORIES:
                        self.trajectory_samples.append(
                            self._build_trajectory_sample(
                                branch, thought, score, confidence,
                                relevance, progress, logic_score,
                                trust_decay, False, "LOW_SCORE",
                                False, node_depth, runtime_beam_size=runtime_beam_size
                            )
                        )
                    continue

                # add node
                node_id = self.gs.add_derived_node(thought)
                self.node_embeddings[node_id] = emb
                self.node_depths[node_id] = node_depth # NEW: Save depth

                for src in used_nodes:
                    if src in self.gs.nodes:
                        self.gs.add_edge(src, node_id, "derives")

                # =========================
                # Update branch trajectory embedding
                # =========================
                
                old_traj = branch.get("trajectory_embedding")
                
                if old_traj is None:
                    new_traj = emb
                else:
                    alpha = 0.7
                    new_traj = [
                        alpha * a + (1 - alpha) * b
                        for a, b in zip(old_traj, emb)
                    ]
                
                new_branch = {
                    "last_node": node_id,
                    "score": branch["score"] + score,
                    "history": branch["history"] + [node_id],
                    "streak": max(0, branch.get("streak", 0) + (1 if progress > 0 else -1)),
                    "trajectory_embedding": new_traj
                }
                print(f"[DEBUG] progress={progress:.4f} streak={new_branch['streak']}")

                runtime_branches = new_branches

                avg_branch_score = sum(
                    b["score"] for b in runtime_branches
                ) / max(len(runtime_branches), 1)

                max_branch_score = max(
                    [b["score"] for b in runtime_branches],
                    default=0.0
                )

                min_branch_score_runtime = min(
                    [b["score"] for b in runtime_branches],
                    default=0.0
                )

                # =========================
                # candidate proof BEFORE repetition
                # =========================
                
                if self._is_support_trajectory(thought):            
                    new_branch["candidate_score"] = score
                    new_branch["completed"] = True # NEW: Lock this branch from future steps!
                    print("\n🎯 Strong Support Trajectory Branch")
                    print(thought)

                if ENABLE_TRAJECTORY_LOGGING:
                      self.trajectory_samples.append(
                          self._build_trajectory_sample(
                              new_branch, thought, score, confidence, relevance,
                              progress, logic_score, trust_decay, True, "ACCEPTED",
                              False,node_depth, avg_branch_score, max_branch_score, min_branch_score_runtime, runtime_beam_size=runtime_beam_size
                          )
                      )
                self._log_step_event(
                    branch=new_branch,
                    thought=thought,
                    score=score,
                    confidence=confidence,
                    progress=progress,
                    logic_score=logic_score,
                    accepted=True
                )

                self.steps_trace.append({
                    "step_index": self.step_count,
                    "strategy": "CoT" if self.beam_size == 1 else "ToT",
                    "accepted": True,
                    "proposal": {
                        "thought": thought,
                        "confidence": confidence,
                        "used_nodes": used_nodes
                    },
                    "final_score": score
                })

                local_created_branches.append(new_branch)
                new_branches.append(new_branch)

            for nb in local_created_branches:
                last_node = nb["last_node"]

                if last_node in self.node_embeddings:
                    self.previous_embeddings.append(
                        self.node_embeddings[last_node]
                    )

            while len(self.previous_embeddings) > 300:
                self.previous_embeddings.pop(0)

        if not new_branches:
            return "DEAD", None

        # sort
        # =========================
        # DIVERSITY SORTING (Fixing the Fake ToT)
        # =========================
        diverse_branches = []
        for nb in sorted(new_branches, key=lambda x: x["score"], reverse=True):
            # Check if this branch's trajectory is too similar to one we already kept
            is_redundant = False
            for kept_b in diverse_branches:
                kept_history = set(kept_b["history"])

                nb_history = set(nb["history"])
                # Prevent division by zero
                if not nb_history or not kept_history:
                    continue
                    
                # Calculate Jaccard-style overlap of nodes
                overlap = len(nb_history & kept_history) / max(len(nb_history), 1)
                
                if overlap > MAX_BRANCH_OVERLAP: # If they share >80% of the same path, it's a clone
                    is_redundant = True
                    break
            
            if not is_redundant:
                diverse_branches.append(nb)
                
            if len(diverse_branches) >= self.max_beam:
                break
                
        # Fallback if diversity killed too many: just take the top scores
        if len(diverse_branches) < self.beam_size:
            diverse_branches = sorted(new_branches, key=lambda x: x["score"], reverse=True)[:self.beam_size]


        # =========================
        # Adaptive Beam Logic
        # =========================

        avg_progress = sum(all_progress) / len(all_progress) if all_progress else 0

        # If the problem has fewer than 20 premises, NEVER collapse the beam. 
        # Keep brainstorming multiple paths for the Solver!
        if len(self.gs.nodes) < SMALL_GRAPH_NODE_LIMIT:
            self.beam_size = self.max_beam
        else:
            if avg_progress < LOW_PROGRESS_THRESHOLD:
                self.high_progress_streak = 0
                self.beam_size = min(self.beam_size + 1, self.max_beam)
            else:
                self.high_progress_streak += 1
                if self.high_progress_streak >= HIGH_PROGRESS_STREAK_LIMIT:
                    self.beam_size = 1
    
        print(f"\n[DEBUG] beam_size target = {self.beam_size}")
        print(f"[DEBUG] surviving branches = {len(diverse_branches)}")
        runtime_beam_size = min(
            len(diverse_branches),
            self.beam_size
        )
        print("[DEBUG CHILDREN]", len(new_branches))
        self.branches = diverse_branches[:self.beam_size]
        self.total_branches += len(self.branches)

        mode = "CoT" if self.beam_size == 1 else "ToT"

        print(f"[Step {self.step_count}] Mode: {mode}, Beam: {self.beam_size}")

        return "CONTINUE", None

    # =========================
    # Solve Loop
    # =========================

    def solve(self):
        for _ in range(self.max_steps):
    
            status, branch = self.step()

            # =========================
            # Adaptive GoT trigger
            # =========================
            
            if self.enable_adaptive_got and self.should_trigger_got():
                print("\n🌐 Adaptive GoT Triggered")
                self.got_merge()
    
            if status == "DEAD":
                break
    
        ranked_branches = sorted(
            self.branches,
            key=lambda b: (
                b["score"]
                + 0.25 * b.get("candidate_score", 0.0)
            ),
            reverse=True
        )
        
        top_branches = ranked_branches[:3]
        
        final_node = None
        
        if top_branches:
            final_node = top_branches[0]["last_node"]
        
        return {
            "candidate_support_found": any(
                "candidate_score" in b
                for b in top_branches
            ),
            "final_node_id": final_node,
            "top_branches": top_branches,
            "support_branch": (
                top_branches[0]
                if top_branches
                else None
            ),
            "steps": self.steps_trace,
            "graph_state_summary": {
                "num_nodes": len(self.gs.nodes),
                "num_edges": len(self.gs.edges),
                "num_branches": len(self.branches)
            },
            "trajectory_samples": self.trajectory_samples,
        }

    def got_merge(self):
    
        if len(self.branches) < 2:
            return
    
        # =========================
        # sort strongest branches
        # =========================
    
        sorted_branches = sorted(
            self.branches,
            key=lambda b: b["score"],
            reverse=True
        )
    
        merged_count = 0
        new_got_branches = []
    
        # =========================
        # pair top branches
        # =========================
    
        for i in range(len(sorted_branches)):
    
            for j in range(i + 1, len(sorted_branches)):
    
                if merged_count >= self.max_got_pairs:
                    break
    
                b1 = sorted_branches[i]
                b2 = sorted_branches[j]
    
                n1 = b1["last_node"]
                n2 = b2["last_node"]
    
                if n1 is None or n2 is None:
                    continue
    
                t1 = self.gs.get_text(n1)
                t2 = self.gs.get_text(n2)
    
                # avoid identical merges
                if t1.strip().lower() == t2.strip().lower():
                    continue
    
                prompt = f"""
    You are performing Graph-of-Thought reasoning.
    
    Goal:
    {self.query}
    
    Branch A conclusion:
    {t1}
    
    Branch B conclusion:
    {t2}
    
    Task:
    Determine whether combining these two conclusions produces a stronger logical deduction toward the Goal.
    
    Rules:
    - Combine ONLY if logically justified
    - Do NOT invent facts
    - Keep deduction concise
    - Prefer grounded conclusions about entities
    - Return EMPTY thought if no useful merge exists
    - Prefer deductions that connect previously separate reasoning paths
    
    Return JSON:
    {{
      "thought": "...",
      "confidence": 0.0-1.0
    }}
    """
                print("-"*60)
                print("🧠 GoT MERGE")
                print("-"*60)
                print("Branch A:", t1)
                print("Branch B:", t2)
                res = self.llm(prompt)
                self.llm_calls += 1
                
    
                thought = res.get("thought", res.get("deduction", "")).strip()
                confidence = res.get("confidence", 0.0)
    
                if not thought:
                    continue
    
                emb = self.embed(thought)
    
                self.previous_embeddings.append(emb)
                if len(self.previous_embeddings) > 300:
                    self.previous_embeddings.pop(0)
    
                # score
                relevance = max(
                    cosine(emb, tgt_emb)
                    for tgt_emb in self.goal_target_embeddings
                )
    
                logic = self._logical_relation_score(thought)

                logic_score = logic["score"]

                neg_bonus = 0.0

                if "not" in self.query.lower():

                    if "not" in thought.lower():
                        neg_bonus = 0.15

                temp_score = (
                    0.6 * relevance
                    + 0.4 * logic_score
                    + neg_bonus
                )
                
                # score = (
                #     GOT_CONFIDENCE_WEIGHT * confidence
                #     + GOT_RELEVANCE_WEIGHT * relevance
                #     + GOT_LOGIC_WEIGHT * logic_score
                # )
                # ABOVE COMMENTED TO HOUSE RL-INFERENCE CHANGES
                heuristic_score = (
                    GOT_CONFIDENCE_WEIGHT * confidence
                    + GOT_RELEVANCE_WEIGHT * relevance
                    + GOT_LOGIC_WEIGHT * logic_score
                )

                policy_score = 0.0

                if ENABLE_RL_POLICY:

                    rl_state = {
                        "confidence": float(confidence),
                        "relevance": float(relevance),
                        "progress": 0.0,
                        "logic_score": float(logic_score),
                        "trust_decay": 1.0,
                        "branch_depth": max(
                            len(b1["history"]),
                            len(b2["history"])
                        ),
                        "beam_size": self.beam_size,
                        "current_streak": 0,
                        "graph_node_count": len(self.gs.nodes),
                        "graph_edge_count": len(self.gs.edges),
                        "num_used_nodes": 2,
                        "thought_length": len(thought.split()),
                        "num_facts": len(self.gs.get_premises()),
                        "is_got_merge": True,
                        # NEW
                        "avg_branch_score": sum(
                            b["score"] for b in self.branches
                        ) / max(len(self.branches), 1),

                        "max_branch_score": max(
                            [b["score"] for b in self.branches],
                            default=0.0
                        ),

                        "min_branch_score_runtime": min(
                            [b["score"] for b in self.branches],
                            default=0.0
                        ),
                    }

                    policy_score = self.policy_model.predict_value(
                        rl_state
                    )

                if ENABLE_RL_POLICY and ENABLE_HYBRID_SCORING:

                    score = (
                        RL_POLICY_WEIGHT * policy_score
                        + HEURISTIC_WEIGHT * heuristic_score
                    )
                    print(f"         Heuristic Score [GoT Merge]: {round(heuristic_score, 3)}")
                    print(f"         Policy Score [GoT Merge]: {round(policy_score, 3)}")
                    print(f"         Hybrid Score [GoT Merge]: {round(score, 3)}")

                elif ENABLE_RL_POLICY:

                    score = policy_score

                else:

                    score = heuristic_score
                print("\n🔀 GoT RESPONSE:")
                print(thought)
                print("Score:", round(score, 3))
                
                if score < MIN_GOT_SCORE:
                    continue
    
                # =========================
                # create merged node
                # =========================
    
                node_id = self.gs.add_derived_node(thought)
                self.node_embeddings[node_id] = emb
                self.node_depths[node_id] = 0 
    
                self.gs.add_edge(n1, node_id, "got_merge")
                self.gs.add_edge(n2, node_id, "got_merge")
    
                # merged trajectory
                traj1 = b1["trajectory_embedding"]
                traj2 = b2["trajectory_embedding"]
    
                if traj1 is not None and traj2 is not None:
                    merged_parent = [
                        (a + b) / 2
                        for a, b in zip(traj1, traj2)
                    ]

                    alpha = 0.7

                    merged_traj = [
                        alpha * a + (1 - alpha) * b
                        for a, b in zip(merged_parent, emb)
                    ]

                else:
                    merged_traj = emb
    
                # add merged branch
                new_got_branches.append({
                    "last_node": node_id,
                    "score": max(b1["score"], b2["score"]) + score,
                    "history": b1["history"] + b2["history"] + [node_id],
                    "streak": 0,
                    "trajectory_embedding": merged_traj
                })
    
                # trace
                self.steps_trace.append({
                    "step_index": self.step_count,
                    "strategy": "GoT",
                    "accepted": True,
                    "proposal": {
                        "thought": thought,
                        "confidence": confidence,
                        "used_nodes": [n1, n2]
                    },
                    "final_score": score
                })

                if ENABLE_TRAJECTORY_LOGGING:
                      self.trajectory_samples.append(
                          self._build_trajectory_sample(
                              new_got_branches[-1], thought, score, confidence, relevance, 0.0,
                              logic_score, 1.0, True, "GOT_MERGE", True, 0, runtime_beam_size=len(self.branches)
                          )
                      )
    
                merged_count += 1

        # keep strongest branches only
        self.branches.extend(new_got_branches)

        self.branches = sorted(
            self.branches,
            key=lambda b: b["score"],
            reverse=True
        )[:self.max_beam]
        self.total_branches += len(self.branches)

    def should_trigger_got(self):
        if len(self.branches) < 2:
            return False
    
        # sort best branches
        branches = sorted(
            self.branches,
            key=lambda b: b["score"],
            reverse=True
        )
    
        # compare top branches
        checked = 0
    
        for i in range(len(branches)):
    
            for j in range(i + 1, len(branches)):
    
                b1 = branches[i]
                b2 = branches[j]
    
                # quality check
                if (
                    b1["score"] < self.got_min_branch_score
                    or
                    b2["score"] < self.got_min_branch_score
                ):
                    continue
    
                t1 = b1.get("trajectory_embedding")
                t2 = b2.get("trajectory_embedding")
    
                if t1 is None or t2 is None:
                    continue
    
                sim = cosine(t1, t2)
    
                checked += 1
    
                # ideal GoT zone:
                # not too similar
                # not too unrelated
                if MIN_GOT_SIMILARITY < sim < self.got_similarity_threshold:
                    return True
    
                if checked >= 3:
                    break
    
        return False

    def _log_step_event(
        self,
        branch,
        thought,
        score,
        confidence,
        progress,
        logic_score,
        accepted,
        reason=None
    ):
    
        print("\n" + "="*60)
    
        print(
            f"[Step {self.step_count}] "
            f"{'ACCEPTED' if accepted else 'REJECTED'}"
        )
    
        print(f"Thought      : {thought}")
        print(f"Score        : {round(score, 3)}")
        print(f"Confidence   : {round(confidence, 3)}")
        print(f"Progress     : {round(progress, 3)}")
        print(f"Logic Score  : {round(logic_score, 3)}")
    
        if reason:
            print(f"Reason       : {reason}")
    
        print(f"Branch Depth : {len(branch['history'])}")
    
        print("="*60)