from typing import Dict, List, Any, Optional, Tuple


class GraphState:
    """
    Runtime workspace for reasoning.
    Wraps a standardized MasterExample and allows dynamic graph mutation.
    """

    def __init__(self, master_example: Dict[str, Any]):
        self.raw_example = master_example
        self.example_id = master_example.get("example_id")

        # =========================
        # Core graph structures
        # =========================
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []

        # =========================
        # Load initial nodes
        # =========================

        # Premises → nodes
        for premise in master_example["input"]["premises"]:
            self.nodes[premise["id"]] = premise

        # Query → node (IMPORTANT)
        query_node = master_example["input"]["query"]
        self.query_id = "q1"

        self.nodes[self.query_id] = {
            "id": self.query_id,
            "text": query_node["text"],
            "formal": query_node.get("formal"),
            "role": "goal",
            "kind": "query",
            "attrs": {}
        }

        # =========================
        # Runtime tracking
        # =========================
        self.derived_counter = 0
        self.step_history: List[str] = []
        self.visited_pairs: set = set()  # avoid re-checking same pairs

    # =========================
    # Node operations
    # =========================

    def add_derived_node(self, text: str, formal: Optional[str] = None) -> str:
        """
        Add a new derived node (LLM-generated thought).
        """
        self.derived_counter += 1
        node_id = f"d{self.derived_counter}"

        node = {
            "id": node_id,
            "text": text,
            "formal": formal,
            "role": "derived",
            "kind": "derived",
            "attrs": {}
        }

        self.nodes[node_id] = node
        self.step_history.append(f"[NODE] {node_id}: {text}")

        return node_id

    # =========================
    # Edge operations
    # =========================

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: str,
        weight: float = 1.0
    ):
        """
        Add an edge between nodes.
        edge_type: candidate | applicable | derives
        """

        if source_id not in self.nodes or target_id not in self.nodes:
            raise ValueError(f"Invalid edge: {source_id} -> {target_id}")

        edge = {
            "source": source_id,
            "target": target_id,
            "type": edge_type,
            "weight": weight
        }

        self.edges.append(edge)
        self.step_history.append(
            f"[EDGE] {source_id} -[{edge_type}]-> {target_id}"
        )

    # =========================
    # Access helpers
    # =========================

    def get_node(self, node_id: str) -> Dict[str, Any]:
        return self.nodes[node_id]

    def get_all_nodes(self) -> List[Dict[str, Any]]:
        return list(self.nodes.values())

    def get_text(self, node_id: str) -> str:
        return self.nodes[node_id]["text"]

    def get_query_text(self) -> str:
        return self.nodes[self.query_id]["text"]

    # =========================
    # Candidate generation
    # =========================

    def get_candidate_pairs(self) -> List[Tuple[str, str]]:
        """
        Generate node pairs for LLM reasoning.
        Avoids already visited pairs.
        """
        node_ids = list(self.nodes.keys())
        pairs = []

        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                pair = (node_ids[i], node_ids[j])

                if pair not in self.visited_pairs:
                    pairs.append(pair)

        return pairs

    def mark_pair_visited(self, n1: str, n2: str):
        self.visited_pairs.add((n1, n2))

    # =========================
    # Goal checking
    # =========================

    def check_goal_reached(self, node_id: str) -> bool:
        """
        Basic goal check (string-level).
        Later → replace with semantic / LLM check.
        """
        node_text = self.get_text(node_id).lower().strip()
        query_text = self.get_query_text().lower().strip()

        return (
            node_text == query_text
            or query_text in node_text
            or node_text in query_text
        )

    # =========================
    # Debug / tracing
    # =========================

    def print_state(self):
        print("\n=== GRAPH STATE ===")
        print(f"Nodes: {len(self.nodes)}")
        print(f"Edges: {len(self.edges)}")
        print("Recent Steps:")
        for step in self.step_history[-5:]:
            print(step)
        print("===================\n")

    def get_history(self) -> List[str]:
        return self.step_history

    # =========================
    # (Future) Subgraph extraction
    # =========================

    def extract_winning_path(self, final_node_id: str) -> Dict[str, Any]:
        """
        Placeholder: will extract reasoning chain later.
        """
        return {
            "final_node": final_node_id,
            "message": "Not implemented yet"
        }
    
    # ==========================================
    # Return original premise nodes
    # Used by RL features
    # ==========================================

    def get_premises(self):
        return [nid for nid in self.nodes if str(nid).startswith("p")]