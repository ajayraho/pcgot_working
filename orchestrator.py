from typing import Dict, Any, List
import re
import math
import copy


REPETITION_THRESHOLD = 0.92
GOAL_CONVERGENCE_THRESHOLD = 0.80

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

        self.gs = graph_state
        self.llm = llm_fn
        self.embed = embed_fn

        # runtime
        self.step_count = 0
        self.max_steps = 10

        # cache embeddings
        self.node_embeddings = {}
        for nid, node in self.gs.nodes.items():
            self.node_embeddings[nid] = self.embed(node["text"])

        self.query = self.gs.get_query_text()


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
        self.beam_size = 1
        self.max_beam = 3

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
        self.enable_adaptive_got = True
        self.got_similarity_threshold = 0.55
        self.got_min_branch_score = 0.5

        self.nli = nli_fn

        self.max_got_pairs = 2

        self.high_progress_streak = 0

    # =========================
    # Utility
    # =========================

    def _normalize(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        return text.strip()

    def _goal_literal_coverage(self, thought):

        query_words = set(
            self._normalize(self.query).split()
        )
    
        thought_words = set(
            self._normalize(thought).split()
        )
    
        # remove weak stopwords
        ignore = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "who",
            "that",
            "either",
            "or",
            "and",
            "if",
            "then"
        }
    
        query_words = query_words - ignore
        thought_words = thought_words - ignore
    
        if not query_words:
            return 0.0
    
        overlap = len(
            query_words & thought_words
        )
    
        return overlap / len(query_words)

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
    
            
    def _is_repetition(self, emb):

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
    
        # similarity to query/subgoals
        goal_sim = max(
            cosine(emb, tgt_emb)
            for tgt_emb in self.goal_target_embeddings
        )
    
        for prev in self.previous_embeddings:
    
            sim = cosine(emb, prev)
    
            # repetitive AND not converging
            if sim > REPETITION_THRESHOLD:
    
                if goal_sim < GOAL_CONVERGENCE_THRESHOLD:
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
    
        Measures whether the thought:
        - supports query
        - contradicts query
        - is neutral
        """
    
        nli = self.nli(thought, self.query)
    
        entailment = nli["entailment"]
        contradiction = nli["contradiction"]
    
        # strong penalty for contradiction
        final = entailment - contradiction
    
        return {
            "entailment": entailment,
            "contradiction": contradiction,
            "score": final
        }


    def _is_candidate_proof(self, thought):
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
    
        semantic_sim = max(
            target_sim,
            full_query_sim
        )
    
        # =========================
        # logical relation
        # =========================
    
        logic = self._logical_relation_score(thought)
    
        entailment = logic["entailment"]
        contradiction = logic["contradiction"]
    
        # =========================
        # lexical overlap
        # =========================
    
        query_words = set(
            self._normalize(self.query).split()
        )
    
        thought_words = set(
            self._normalize(thought).split()
        )
    
        overlap = len(
            query_words & thought_words
        ) / (len(query_words) + 1e-6)
    
        concise = len(thought_words) < 40
    
        # =========================
        # combined proof criterion
        # =========================

        combined_semantic = (
            0.6 * full_query_sim
            + 0.4 * target_sim
        )
    
        return (
            combined_semantic > 0.68
            and entailment > 0.35
            and contradiction < 0.40
            and overlap > 0.20
            and concise
        )

    def try_branch_conclusion(self, branch):
        history = branch["history"][-6:]
    
        facts = []
    
        for nid in history:
    
            if nid in self.gs.nodes:
    
                facts.append(
                    self.gs.get_text(nid)
                )
    
        prompt = f"""
    Goal:
    {self.query}
    
    Known facts:
    {chr(10).join(facts)}
    
    Task:
    Determine whether the Goal can now be concluded.
    
    Rules:
    - Use ONLY the provided facts
    - Do NOT invent information
    - If the Goal follows logically,
      output the Goal EXACTLY
    - Otherwise output EMPTY
    
    Return JSON:
    {{
      "thought": "...",
      "confidence": 0.0-1.0
    }}
    """
    
        res = self.llm(prompt)
    
        thought = res.get(
            "thought",
            ""
        ).strip()
    
        if not thought:
            return None
    
        if thought.upper() == "EMPTY":
            return None
    
        # verify candidate
        if self._is_candidate_proof(thought):
    
            return {
                "thought": thought,
                "confidence": res.get(
                    "confidence",
                    0.5
                )
            }
    
        return None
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
                0.5 * query_score
                + 0.3 * current_score
                - 0.2 * redundancy_penalty
            )
    
            scored.append((nid, score))
    
        scored.sort(key=lambda x: x[1], reverse=True)
    
        selected = []
    
        for nid, _ in scored:
    
            if nid not in selected:
                selected.append(nid)
    
            if len(selected) >= 6:
                break
    
        return selected

    # =========================
    # Prompt
    # =========================

    def build_prompt(self, node_ids):

        node_texts = [f"{nid}: {self.gs.get_text(nid)}" for nid in node_ids]
    
        return f"""
Goal:
{self.query}

Statements:
{chr(10).join(node_texts)}

Task:
Derive ONE new fact that helps prove the Goal.

Rules:
- Must be logically derived
- Must be NEW
- Use ONLY the provided statements
- Combine at most 2 statements
- Produce ONE short deduction
- Prefer concrete facts about the target entity
- Prefer deductions mentioning concepts from the Goal
- Avoid abstract reformulations unless necessary
- Do NOT explain your reasoning
- Keep the thought under 20 words
- If the Goal already follows from the statements,
  output the Goal exactly

Return JSON:
{{
  "thought": "...",
  "confidence": 0.0-1.0,
  "used_nodes": ["p1","p2"]
}}
"""

    # =========================
    # Step (Beam + Adaptive)
    # =========================

    def step(self):

        self.step_count += 1
        new_branches = []
        all_progress = []

        for branch in self.branches:

            node_ids = self.select_nodes_for_branch(branch)
            prompt = self.build_prompt(node_ids)

            res = self.llm(prompt)

            thought = res.get("thought", "").strip()
            confidence = res.get("confidence", 0.5)
            used_nodes = res.get("used_nodes", node_ids[:1])

            if not thought:
                self.steps_trace.append({
                    "step_index": self.step_count,
                    "strategy": "CoT" if self.beam_size == 1 else "ToT",
                    "accepted": False,
                    "proposal": None,
                    "final_score": 0.0
                })

                continue

            emb = self.embed(thought)

            prev_emb = None
            if branch["last_node"]:
                prev_emb = self.node_embeddings[branch["last_node"]]

            progress = self._progress(emb, prev_emb)
            all_progress.append(progress)

            relevance = max(cosine(emb, tgt_emb)for tgt_emb in self.goal_target_embeddings)

            logic = self._logical_relation_score(thought)
            logic_score = logic["score"]

            score = (
                0.35 * confidence
                + 0.25 * relevance
                + 0.15 * max(progress, 0)
                + 0.25 * logic_score
            )

            # =========================
            # candidate proof BEFORE repetition
            # =========================
            
            if self._is_candidate_proof(thought):
            
                node_id = self.gs.add_derived_node(thought)
            
                self.node_embeddings[node_id] = emb
            
                for src in used_nodes:
                    if src in self.gs.nodes:
                        self.gs.add_edge(
                            src,
                            node_id,
                            "candidate_proof"
                        )
            
                candidate_branch = copy.deepcopy(branch)
                candidate_branch["history"].append(node_id)
                candidate_branch["last_node"] = node_id
            
                self.candidate_branch = candidate_branch
            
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
            
                print("\n✅ CANDIDATE PROOF FOUND")
                print(thought)
            
                return "CANDIDATE_FOUND", candidate_branch


            # =========================
            # repetition AFTER proof check
            # =========================
            
            if self._is_repetition(emb):
            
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
            
                continue

            if score < 0.4:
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
            
                continue

            # add node
            node_id = self.gs.add_derived_node(thought)
            self.node_embeddings[node_id] = emb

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
                new_traj = [
                    (a + b) / 2
                    for a, b in zip(old_traj, emb)
                ]
            
            new_branch = {
                "last_node": node_id,
                "score": branch["score"] + score,
                "history": branch["history"] + [node_id],
                "streak": 0,
                "trajectory_embedding": new_traj
            }

            # =========================
            # branch-level synthesis
            # =========================
            
            candidate = self.try_branch_conclusion(
                new_branch
            )
            
            if candidate is not None:
            
                candidate_node = self.gs.add_derived_node(
                    candidate["thought"]
                )
            
                self.gs.add_edge(
                    node_id,
                    candidate_node,
                    "branch_conclusion"
                )
            
                new_branch["history"].append(
                    candidate_node
                )
            
                new_branch["last_node"] = candidate_node
            
                self.candidate_branch = new_branch
            
                print("\n✅ BRANCH SYNTHESIS FOUND GOAL")
                print(candidate["thought"])
            
                return "CANDIDATE_FOUND", new_branch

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

            new_branches.append(new_branch)

            self.previous_embeddings.append(emb)

        if not new_branches:
            return "DEAD", None

        # sort
        new_branches.sort(key=lambda x: x["score"], reverse=True)

        # =========================
        # Adaptive Beam Logic
        # =========================

        avg_progress = sum(all_progress) / len(all_progress) if all_progress else 0

        if avg_progress < 0.05:
            self.high_progress_streak = 0
        
            self.beam_size = min(
                self.beam_size + 1,
                self.max_beam
            )
        else:
            self.high_progress_streak += 1
            if self.high_progress_streak >= 2:
                self.beam_size = 1
        mode = "CoT" if self.beam_size == 1 else "ToT"

        print(f"[Step {self.step_count}] Mode: {mode}, Beam: {self.beam_size}")
        
        self.branches = new_branches[:self.beam_size]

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
    
            if status == "CANDIDATE_FOUND":
    
                return {
                    "candidate_proof_found": True,
                    "final_node_id": branch["last_node"],
                    "path": branch["history"],
                    "candidate_branch": branch,
                    "steps": self.steps_trace,
                    "graph_state_summary": {
                        "num_nodes": len(self.gs.nodes),
                        "num_edges": len(self.gs.edges),
                        "num_branches": len(self.branches)
                    }
                }
    
            if status == "DEAD":
                break
    
        final_node = None
    
        if len(self.branches) > 0:
            final_node = self.branches[0]["last_node"]
    
        return {
            "candidate_proof_found": False,
            "final_node_id": final_node,
            "path": [],
            "candidate_branch": None,
            "steps": self.steps_trace,
            "graph_state_summary": {
                "num_nodes": len(self.gs.nodes),
                "num_edges": len(self.gs.edges),
                "num_branches": len(self.branches)
            }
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
                
    
                thought = res.get("thought", "").strip()
                confidence = res.get("confidence", 0.0)
    
                if not thought:
                    continue
    
                emb = self.embed(thought)
    
                self.previous_embeddings.append(emb)
    
                # score
                relevance = max(
                    cosine(emb, tgt_emb)
                    for tgt_emb in self.goal_target_embeddings
                )
    
                logic = self._logical_relation_score(thought)

                logic_score = logic["score"]

                coverage = self._goal_literal_coverage(
                    thought
                )
                
                score = (
                    0.30 * confidence
                    + 0.20 * relevance
                    + 0.15 * max(progress, 0)
                    + 0.15 * logic_score
                    + 0.20 * coverage
                )

                print("\n🔀 GoT RESPONSE:")
                print(thought)
                print("Score:", round(score, 3))
                
                if score < 0.5:
                    continue
    
                # =========================
                # create merged node
                # =========================
    
                node_id = self.gs.add_derived_node(thought)
    
                self.gs.add_edge(n1, node_id, "got_merge")
                self.gs.add_edge(n2, node_id, "got_merge")
    
                # merged trajectory
                traj1 = b1["trajectory_embedding"]
                traj2 = b2["trajectory_embedding"]
    
                if traj1 is not None and traj2 is not None:
    
                    merged_traj = [
                        (a + b) / 2
                        for a, b in zip(traj1, traj2)
                    ]
    
                else:
                    merged_traj = emb
    
                # add merged branch
                self.branches.append({
                    "last_node": node_id,
                    "score": (b1["score"] + b2["score"] + score) / 3,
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
    
                merged_count += 1

        # keep strongest branches only
        self.branches = sorted(
            self.branches,
            key=lambda b: b["score"],
            reverse=True
        )[:self.max_beam]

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
                if 0.20 < sim < self.got_similarity_threshold:
                    return True
    
                if checked >= 3:
                    break
    
        return False