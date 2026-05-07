"""
PC-GoT Orchestrator

This is the brain of the system.

Flow (very important to understand):

1. Analyze query → decide mode (logical / causal)
2. Loop:
    a. Select nodes (frontier)
    b. Choose strategy (CoT / ToT / GoT)
    c. Ask LLM for next thought
    d. Score using:
        - LLM confidence
        - local computation
    e. Accept / Reject
    f. Update graph
3. Stop when goal reached or budget exhausted
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import re


# =========================
# CONFIG
# =========================

@dataclass
class OrchestratorConfig:
    max_steps: int = 10
    max_llm_calls: int = 20
    min_accept_score: float = 0.55

    # confidence blending
    llm_weight: float = 0.55
    local_weight: float = 0.45

    # behavior
    max_branching: int = 3
    stuck_patience: int = 2


# =========================
# ORCHESTRATOR
# =========================

class Orchestrator:

    def __init__(self, graph_state, llm, config=None):
        self.gs = graph_state
        self.llm = llm
        self.config = config or OrchestratorConfig()

        # runtime
        self.mode = self._detect_mode(self.gs.get_query_text())
        self.step_count = 0
        self.llm_calls = 0
        self.stuck_counter = 0
        self.last_node = None

        self.previous_thoughts = set()

    # =========================
    # 1. MODE DETECTION
    # =========================

    def _detect_mode(self, query: str) -> str:
        q = query.lower()

        causal_keywords = [
            "why", "cause", "because",
            "what if", "would", "had not"
        ]

        if any(k in q for k in causal_keywords):
            return "causal"

        return "logical"

    # =========================
    # 2. NODE SELECTION
    # =========================

    def _select_nodes(self) -> List[str]:
        # if progressing, continue chain (CoT-like)
        if self.last_node and self.stuck_counter == 0:
            return [self.last_node]

        # otherwise use all premises
        return list(self.gs.nodes.keys())

    # =========================
    # 3. STRATEGY SELECTION
    # =========================

    def _estimate_confidence(self) -> float:
        val = 0.5

        if self.last_node:
            val += 0.2

        val -= 0.1 * self.stuck_counter

        return max(0.0, min(1.0, val))

    def _choose_strategy(self, nodes: List[str]) -> str:
        conf = self._estimate_confidence()

        if len(nodes) > 1 and self.stuck_counter > 0:
            return "GoT"

        if conf > 0.65:
            return "CoT"

        return "ToT"

    # =========================
    # 4. PROMPT
    # =========================

    def _build_prompt(self, nodes, strategy):
        query = self.gs.get_query_text()
    
        node_texts = [
            f"{nid}: {self.gs.get_text(nid)}"
            for nid in nodes
        ]
    
        return f"""
You are a STRICT logical reasoning engine.

RULES:
1. ONLY use the given nodes.
2. DO NOT invent new facts.
3. DO NOT ask questions.
4. DO NOT give explanations.
5. ONLY derive a NEW fact that logically follows.
6. The step must move closer to the query.

Query:
{query}

Nodes:
{chr(10).join(node_texts)}

Task:
Generate ONE next logical deduction that DIRECTLY helps prove the query.
Avoid reversible or symmetric transformations.

Return ONLY raw JSON (NO markdown):
{{
  "thought": "...",
  "confidence": 0.0-1.0,
  "used_nodes": ["p1", "p2"]
}}
    """

    # =========================
    # 5. LOCAL SCORING
    # =========================

    def _normalize(self, text):
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)
        return text

    def _overlap(self, a, b):
        ta = set(self._normalize(a).split())
        tb = set(self._normalize(b).split())

        if not ta or not tb:
            return 0.0

        return len(ta & tb) / len(ta | tb)

    def _mode_bias(self, text):
        t = text.lower()

        if self.mode == "causal":
            if any(w in t for w in ["because", "cause", "lead", "result"]):
                return 1.0
            return 0.5

        return 0.7
    def _goal_direction_score(self, thought):
        """
        Measures if thought is moving toward query.
        """
        overlap = self._overlap(thought, self.gs.get_query_text())
    
        # strong thresholding
        if overlap > 0.3:
            return 1.0
        elif overlap > 0.15:
            return 0.5
        else:
            return 0.0
            
    def _local_score(self, thought):

        overlap = self._overlap(thought, self.gs.get_query_text())
    
        # novelty check (very important)
        thought_norm = self._normalize(thought)
        for node in self.gs.nodes.values():
            if self._normalize(node["text"]) == thought_norm:
                return 0.0  # duplicate → reject hard
    
        # grounding check (must reuse known words)
        tokens = set(self._normalize(thought).split())
        known_tokens = set()
    
        for node in self.gs.nodes.values():
            known_tokens |= set(self._normalize(node["text"]).split())
    
        grounding = len(tokens & known_tokens) / max(1, len(tokens))

        direction = self._goal_direction_score(thought)
        
        # mode bias
        bias = self._mode_bias(thought)
    
        score = (
            0.35 * overlap +
            0.25 * grounding +
            0.25 * direction +   # 🔥 NEW
            0.15 * bias
        )
    
        return score

    # =========================
    # 6. CONFIDENCE COMBINE
    # =========================

    def _combine(self, llm_score, local_score):
        return (
            self.config.llm_weight * llm_score +
            self.config.local_weight * local_score
        )

    # =========================
    # 7. STEP
    # =========================

    def step(self):

        self.step_count += 1
    
        nodes = self._select_nodes()
        strategy = self._choose_strategy(nodes)
    
        prompt = self._build_prompt(nodes, strategy)
    
        # =========================
        # 1. LLM CALL
        # =========================
        if self.llm_calls < self.config.max_llm_calls:
            res = self.llm(prompt)
            self.llm_calls += 1
        else:
            return None
    
        thought = res.get("thought", "").strip()
        used_nodes = res.get("used_nodes", nodes[:1])
        llm_score = res.get("confidence", 0.5)
    
        # =========================
        # 2. BASIC SANITY CHECK
        # =========================
    
        if not thought:
            self.stuck_counter += 1
            return "CONTINUE"
    
        norm = self._normalize(thought)

        if "if" in norm and "then" in norm:
            for prev in self.previous_thoughts:
                if norm == prev:
                    self.stuck_counter += 1
                    return "CONTINUE"
    
        # =========================
        # 3. REPETITION CHECK (VERY IMPORTANT)
        # =========================
    
        if norm in self.previous_thoughts:
            self.stuck_counter += 1
            return "CONTINUE"
    
        # store it so we don't repeat later
        self.previous_thoughts.add(norm)
    
        # =========================
        # 4. LOCAL + FINAL SCORE
        # =========================
    
        local_score = self._local_score(thought)
        final_score = self._combine(llm_score, local_score)
    
        # =========================
        # 5. ACCEPT / REJECT
        # =========================
    
        if final_score > self.config.min_accept_score:
    
            node_id = self.gs.add_derived_node(thought)
    
            for src in used_nodes:
                if src in self.gs.nodes:
                    self.gs.add_edge(src, node_id, "derives")
    
            self.last_node = node_id
            self.stuck_counter = 0
    
            if self.gs.check_goal_reached(node_id):
                return "SOLVED"
    
        else:
            self.stuck_counter += 1
    
        return "CONTINUE"

    # =========================
    # 8. SOLVE LOOP
    # =========================

    def solve(self):
        final_node_id = None
    
        while self.step_count < self.config.max_steps:
    
            result = self.step()
    
            if result == "SOLVED":
                final_node_id = self.last_node
                break
    
        return {
            "goal_reached": final_node_id is not None,
            "final_node_id": final_node_id,
            "steps": [],  # (you can add later)
            "graph_state_summary": {
                "num_nodes": len(self.gs.nodes),
                "num_edges": len(self.gs.edges),
            }
        }