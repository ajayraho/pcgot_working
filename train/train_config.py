
# ============================================================
# RL TRAINING CONFIG
# ============================================================

RL_CSV_GLOB = "train/rl_trajectories*.csv"

USE_ACCEPTED_ONLY = True
IGNORE_TRANSLATION_FAILURES = True

DISCOUNT_GAMMA = 0.90

ENABLE_BRANCH_SURVIVAL_BONUS = True
BRANCH_SURVIVAL_WEIGHT = 0.30

XGB_NUM_ESTIMATORS = 300
XGB_MAX_DEPTH = 4
XGB_LEARNING_RATE = 0.03
XGB_SUBSAMPLE = 0.70
XGB_COLSAMPLE = 0.70
XGB_REG_LAMBDA = 2.0
XGB_MIN_CHILD_WEIGHT = 3
XGB_GAMMA = 0.2

TEST_SIZE = 0.20
RANDOM_SEED = 42

HEURISTIC_WEIGHT = 0.70
POLICY_WEIGHT = 0.30

MODEL_OUTPUT_PATH = "train/outputs/pcgot_policy.xgb"
FEATURES_OUTPUT_PATH = "train/outputs/feature_columns.json"
IMPORTANCE_PLOT_PATH = "train/outputs/feature_importance.png"

SUCCESS_SAMPLE_WEIGHT = 1.0

FAILURE_SAMPLE_WEIGHT = 5