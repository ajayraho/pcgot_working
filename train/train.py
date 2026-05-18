
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from xgboost import XGBRegressor
import os
from dataset import *
from train_config import *

df = load_rl_dataset()

df = compute_discounted_returns(df)

print("\n" + "=" * 60)
print("RL DATASET SUMMARY")
print("=" * 60)

print(f"Total rows : {len(df)}")

print("\nReward Statistics:")
print(df["reward"].describe())

print("\nTarget Statistics:")
print(df["target_value"].describe())

print("\nAccepted Rows:")
print(df["accepted"].value_counts())

print("\nReward Sources:")
print(df["reward_source"].value_counts())


os.makedirs(
    "train/outputs",
    exist_ok=True
)

print("\nSample Targets:")
print(df[[
    "example_id",
    "step_index",
    "reward",
    "target_value"
]].head())

X = df[FEATURE_COLUMNS]
y = df["target_value"]

failure_mask = (
    y < 0
).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,

    test_size=TEST_SIZE,

    random_state=RANDOM_SEED,

    stratify=failure_mask
)


print("\nTRAIN DISTRIBUTION")

print(
    "Positive:",
    np.sum(y_train > 0)
)

print(
    "Negative:",
    np.sum(y_train < 0)
)

print(
    "\nNegative target stats:"
)

print(
    y_train[y_train < 0].describe()
)


num_pos = np.sum(
    y_train > 0
)

num_neg = np.sum(
    y_train < 0
)

failure_weight = (
    num_pos / max(num_neg,1)
)

sample_weights = np.where(
    y_train < 0,
    failure_weight,
    1.0
)

print(
    f"Failure weight: {failure_weight}"
)

FAILURE_SAMPLE_WEIGHT = failure_weight

model = XGBRegressor(
    n_estimators=XGB_NUM_ESTIMATORS,
    max_depth=XGB_MAX_DEPTH,
    learning_rate=XGB_LEARNING_RATE,
    subsample=XGB_SUBSAMPLE,
    colsample_bytree=XGB_COLSAMPLE,
    random_state=RANDOM_SEED,
    eval_metric="rmse",
    verbosity=1,
    reg_lambda=5.0
)

print("\n" + "=" * 60)
print("TRAINING XGBOOST POLICY MODEL")
print("=" * 60)

print(f"Training rows : {len(X_train)}")
print(f"Validation rows : {len(X_test)}")
print(f"Features : {len(FEATURE_COLUMNS)}")

print("\nStarting training...\n")

# ==================================================
# Failure-aware weighting
# Symbolic failures are rare but valuable negatives
# ==================================================

sample_weights = [

    FAILURE_SAMPLE_WEIGHT
    if y < 0
    else SUCCESS_SAMPLE_WEIGHT

    for y in y_train
]

print("\nSample Weights:")

print(
    f"Failures weight = {FAILURE_SAMPLE_WEIGHT}"
)

print(
    f"Success weight = {SUCCESS_SAMPLE_WEIGHT}"
)

model.fit(
    X_train,
    y_train,

    sample_weight=sample_weights,

    eval_set=[
        (X_train, y_train),
        (X_test, y_test)
    ],

    verbose=True
)

print("\n✅ Training complete.")

preds = model.predict(X_test)

from sklearn.metrics import r2_score

r2 = r2_score(y_test, preds)

print(f"Validation R² Score : {r2:.4f}")

mse = mean_squared_error(y_test, preds)

print(f"\nValidation MSE: {mse:.6f}")

print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS")
print("=" * 60)

sample_df = pd.DataFrame({
    "actual": y_test.values[:10],
    "predicted": preds[:10]
})

print(sample_df)


importance = model.feature_importances_

importance_df = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "importance": importance
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("FEATURE IMPORTANCE")

print(
    importance_df.head(15)
)

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["feature"],
    importance_df["importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(IMPORTANCE_PLOT_PATH)

joblib.dump(
    model,
    MODEL_OUTPUT_PATH
)

with open(FEATURES_OUTPUT_PATH, "w") as f:
    json.dump(FEATURE_COLUMNS, f, indent=4)

print(f"\nSaved model to: {MODEL_OUTPUT_PATH}")
print(f"Saved feature list to: {FEATURES_OUTPUT_PATH}")
print(f"Saved importance plot to: {IMPORTANCE_PLOT_PATH}")
