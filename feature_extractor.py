# feature_extractor.py
import numpy as np
import pandas as pd


SKILLS = ["magnitude_compare", "operator_select", "number_line", "arithmetic", "pattern"]

ERROR_TYPES = [
    "none",
    "digit_reversal_confusion",
    "magnitude_confusion",
    "operator_confusion",
    "calculation_error",
    "number_line_misunderstanding",
    "pattern_gap_error",
    "unknown",
]


def safe_mean(x):
    x = [i for i in x if i is not None]
    return float(np.mean(x)) if len(x) > 0 else 0.0


def safe_var(x):
    x = [i for i in x if i is not None]
    return float(np.var(x)) if len(x) > 0 else 0.0


def build_features_from_logs(responses):
    """
    Input: list of log rows (your frontend responses)
    Output: pandas DataFrame with 1 row (feature vector)
    """

    df = pd.DataFrame(responses)

    # ---------- Accuracy ----------
    df["is_correct"] = df["is_correct"].fillna(0).astype(int)
    acc_total = df["is_correct"].mean() if len(df) else 0.0

    acc_by_skill = {}
    for s in SKILLS:
        sub = df[df["skill"] == s]
        acc_by_skill[f"acc_{s}"] = sub["is_correct"].mean() if len(sub) else 0.0

    # ---------- Timing ----------
    df["response_time_ms"] = df["response_time_ms"].fillna(0).astype(float)
    avg_rt = safe_mean(df["response_time_ms"].tolist())
    var_rt = safe_var(df["response_time_ms"].tolist())

    # slow attempt ratio (>4 sec)
    slow_ratio = float((df["response_time_ms"] > 4000).mean()) if len(df) else 0.0

    # ---------- Error fingerprint ----------
    df["error_type"] = df["error_type"].fillna("unknown").astype(str)

    err_rates = {}
    for e in ERROR_TYPES:
        err_rates[f"err_{e}"] = float((df["error_type"] == e).mean()) if len(df) else 0.0

    # ---------- Behavior ----------
    df["attempt_count"] = df.get("attempt_count", 0)
    df["changed_answer"] = df.get("changed_answer", 0)

    avg_attempts = safe_mean(df["attempt_count"].tolist())
    changed_ratio = float((df["changed_answer"] == 1).mean()) if len(df) else 0.0

    # ---------- Feature row ----------
    feature_row = {
        "acc_total": acc_total,
        "avg_response_time": avg_rt,
        "response_time_variance": var_rt,
        "slow_attempt_ratio": slow_ratio,
        "avg_attempts": avg_attempts,
        "changed_answer_ratio": changed_ratio,
    }

    feature_row.update(acc_by_skill)
    feature_row.update(err_rates)

    X = pd.DataFrame([feature_row])
    return X
