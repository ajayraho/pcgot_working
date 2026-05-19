import xgboost as xgb
import numpy as np
import joblib

MODEL_PATH = "train/outputs/pcgot_policy.xgb"

FEATURE_ORDER = [

    "confidence",
    "relevance",
    "progress",
    "logic_score",
    "trust_decay",

    "branch_depth",
    "beam_size",
    "current_streak",

    "graph_node_count",
    "graph_edge_count",

    "num_used_nodes",
    "thought_length",
    "num_facts",

    "is_got_merge",

    "avg_branch_score",
    "max_branch_score",

    "min_branch_score_runtime",

    "beam_x_progress",
    "beam_x_logic",
    "beam_x_relevance",
    "beam_x_depth",

    "got_x_logic",
    "got_x_progress"
]

class PolicyModel:

    def __init__(self):
        # ==========================================
        # Load trained RL value model
        # saved via joblib.dump(...)
        # ==========================================

        self.model = joblib.load(
            MODEL_PATH
        )

    def build_feature_vector(self, state):

        beam = state["beam_size"]
        logic = state["logic_score"]
        progress = state["progress"]
        relevance = state["relevance"]
        depth = state["branch_depth"]
        got = int(state["is_got_merge"])

        avg_branch = state.get("avg_branch_score", 0.0)
        max_branch = state.get("max_branch_score", 0.0)
        beam_x_progress = (beam * progress)
        beam_x_logic = (beam * logic)
        beam_x_relevance = (beam * relevance)
        beam_x_depth = (beam * depth)
        got_x_logic = (got * logic)
        got_x_progress = (got * progress)

        return np.array([
            state["confidence"],
            relevance,
            progress,
            logic,
            state["trust_decay"],

            depth,
            beam,
            state["current_streak"],

            state["graph_node_count"],
            state["graph_edge_count"],

            state["num_used_nodes"],
            state["thought_length"],
            state["num_facts"],

            got,

            avg_branch,
            max_branch,
            state.get(
                "min_branch_score_runtime",
                0.0
            ),
            beam_x_progress,
            beam_x_logic,
            beam_x_relevance,
            beam_x_depth,

            got_x_logic,
            got_x_progress,
        ]).reshape(1, -1)

    def predict_value(self, state):
        vec = self.build_feature_vector(state)
        print(
            f"Feature vector shape: {vec.shape}"
        )

        print(
            f"Expected model features: "
            f"{self.model.n_features_in_}"
        )

        assert (
            vec.shape[1]
            ==
            self.model.n_features_in_
        )
        assert vec.shape[1] == len(FEATURE_ORDER)
        try:
            return float(self.model.predict(vec)[0])
        except Exception as e:
            print("Error during policy model prediction. Returning default value of 0.0", e)
            return 0.0