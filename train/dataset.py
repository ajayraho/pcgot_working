
import glob
import pandas as pd

from train_config import *

FEATURE_COLUMNS = [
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
    "is_got_merge",

    "thought_length",
    "num_facts",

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

def load_rl_dataset():

    files = glob.glob(RL_CSV_GLOB)

    if len(files) == 0:
        raise ValueError("No RL trajectory CSVs found.")

    dfs = []

    for fp in files:
        print(f"Loading: {fp}")
        dfs.append(pd.read_csv(fp))

    df = pd.concat(dfs, ignore_index=True)

    print(f"Total rows before filtering: {len(df)}")

    if USE_ACCEPTED_ONLY:
        df = df[df["accepted"] == 1]

    if IGNORE_TRANSLATION_FAILURES:
        df = df[df["translation_failed"] == 0]

    # ============================================================
    # RUTHLESS FILTERING: PURE SIGNAL ONLY
    # Drop 'UNKNOWN' / noisy rewards. Keep ONLY absolute logic outcomes.
    # ============================================================
    if "reward_source" in df.columns:
        df = df[df["reward_source"].isin(["SYMBOLIC_SUCCESS", "SYMBOLIC_FAILURE"])]
    else:
        # Fallback if reward_source isn't logged: keep only 1.0 and -0.75
        print("'reward_source' column not found. Falling back to filtering by reward values.")
        df = df[df["reward"].isin([1.0, -0.75])]

    print(f"Rows after filtering (Clean Signal): {len(df)}")

    if len(df) < 10:
        print("\n❌ CRITICAL: Not enough pure signal data left after dropping UNKNOWNs.")

    # ============================================================
    # Curriculum balancing
    # Keep ALL failures
    # Downsample easy successes
    # ============================================================

    success_df = df[
        df["reward_source"]
        == "SYMBOLIC_SUCCESS"
    ]

    failure_df = df[
        df["reward_source"]
        == "SYMBOLIC_FAILURE"
    ]

    print(
        "\nBefore balancing:"
    )

    print(
        success_df["reward_source"]
        .value_counts()
    )

    print(
        failure_df["reward_source"]
        .value_counts()
    )

    # keep harder successes
    # smaller reward-side trajectories first

    success_df = success_df.sort_values(
        by=[
            "branch_depth",
            "logic_score",
            "progress"
        ],

        ascending=[
            True,
            True,
            True
        ]
    )

    target_success = min(
        len(success_df),

        len(failure_df) * 2
    )

    success_df = success_df.iloc[
        :target_success
    ]

    df = pd.concat([

        success_df,

        failure_df

    ]).sample(

        frac=1,

        random_state=RANDOM_SEED

    ).reset_index(
        drop=True
    )

    print(
        "\nAfter balancing:"
    )

    print(
        df["reward_source"]
        .value_counts()
    )

    df["beam_x_progress"] = (
        df["beam_size"]
        * df["progress"]
    )

    df["beam_x_logic"] = (
        df["beam_size"]
        * df["logic_score"]
    )

    df["beam_x_relevance"] = (
        df["beam_size"]
        * df["relevance"]
    )

    df["beam_x_depth"] = (
        df["beam_size"]
        * df["branch_depth"]
    )

    df["got_x_logic"] = (
        df["is_got_merge"]
        * df["logic_score"]
    )

    df["got_x_progress"] = (
        df["is_got_merge"]
        * df["progress"]
    )
    
    return df

def compute_discounted_returns(df):

    df = df.sort_values(
        by=["example_id", "step_index"]
    ).copy()

    df["target_value"] = 0.0

    for example_id in df["example_id"].unique():

        sub = df[df["example_id"] == example_id]

        rewards = sub["reward"].tolist()

        returns = [0.0] * len(rewards)

        running_return = 0.0

        for i in reversed(range(len(rewards))):

            running_return = rewards[i] + (
                DISCOUNT_GAMMA * running_return
            )

            returns[i] = running_return

        if ENABLE_BRANCH_SURVIVAL_BONUS:

            max_depth = max(
                sub["branch_depth"].max(),
                1
            )

            normalized_depths = (
                sub["branch_depth"] / max_depth
            )

            returns = [
                r + (
                    BRANCH_SURVIVAL_WEIGHT * d
                )
                for r, d in zip(
                    returns,
                    normalized_depths
                )
            ]

        df.loc[sub.index, "target_value"] = returns

    return df
