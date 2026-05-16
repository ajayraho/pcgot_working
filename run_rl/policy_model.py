import xgboost as xgb
import numpy as np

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
    "is_got_merge"
]

class PolicyModel:

    def __init__(self):
        self.model = xgb.XGBRegressor()
        self.model.load_model(MODEL_PATH)

    def build_feature_vector(self, state):
        return np.array([
            state["confidence"],
            state["relevance"],
            state["progress"],
            state["logic_score"],
            state["trust_decay"],
            state["branch_depth"],
            state["beam_size"],
            state["current_streak"],
            state["graph_node_count"],
            state["graph_edge_count"],
            state["num_used_nodes"],
            state["thought_length"],
            state["num_facts"],
            int(state["is_got_merge"])
        ]).reshape(1, -1)

    def predict_value(self, state):
        vec = self.build_feature_vector(state)
        try:
            return float(self.model.predict(vec)[0])
        except Exception:
            print("Error during policy model prediction. Returning default value of 0.0")
            return 0.0