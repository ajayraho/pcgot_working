import pandas as pd
from pathlib import Path

ROOT = Path("final_test_results/fake")

rows = []

for csv_path in ROOT.glob("*.csv"):

    if csv_path.name == "full_metrics.csv":
        continue

    df = pd.read_csv(csv_path)

    total = len(df)

    accuracy = df["correct"].mean()

    pred = (
        df["prediction"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    coverage = (pred != "UNKNOWN").mean()

    answered = df[pred != "UNKNOWN"]

    answered_acc = (
        answered["correct"].mean()
        if len(answered) > 0 else 0.0
    )

    y_true = (
        df["gold"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    y_pred = (
        df["prediction"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    tp = ((y_true == "TRUE") &
          (y_pred == "TRUE")).sum()

    fp = ((y_true != "TRUE") &
          (y_pred == "TRUE")).sum()

    fn = ((y_true == "TRUE") &
          (y_pred != "TRUE")).sum()

    precision_true = tp / max(tp + fp, 1)
    recall_true = tp / max(tp + fn, 1)

    f1_true = (
        2 * precision_true * recall_true
        / max(precision_true + recall_true, 1e-9)
    )

    tn = ((y_true == "FALSE") &
          (y_pred == "FALSE")).sum()

    fp_false = ((y_true != "FALSE") &
                (y_pred == "FALSE")).sum()

    fn_false = ((y_true == "FALSE") &
                (y_pred != "FALSE")).sum()

    precision_false = tn / max(tn + fp_false, 1)
    recall_false = tn / max(tn + fn_false, 1)

    f1_false = (
        2 * precision_false * recall_false
        / max(precision_false + recall_false, 1e-9)
    )

    macro_f1 = (f1_true + f1_false) / 2

    config_name = csv_path.stem

    rows.append({
        "config": config_name,
        "examples": total,
        "accuracy": round(accuracy * 100, 2),
        "coverage": round(coverage * 100, 2),
        "answered_acc": round(answered_acc * 100, 2),
        "unknown": round(100 - coverage * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "runtime": round(df["runtime"].mean(), 2),
        "llm_calls": round(df["llm_calls"].mean(), 2),
        "branches": round(df["branches"].mean(), 2),
        "depth": round(df["depth"].mean(), 2),
    })

summary = pd.DataFrame(rows)

summary = summary.sort_values(
    "accuracy",
    ascending=False
)

print(summary)

summary.to_csv(
    ROOT / "full_metrics.csv",
    index=False
)