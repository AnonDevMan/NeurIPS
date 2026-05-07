import re
from typing import Optional

import numpy as np
from sklearn.metrics import mean_squared_error


BENCHMARK_RUL_CAPS = {
    "FD001": 125,
    "FD002": 130,
    "FD003": 125,
    "FD004": 130,
}


def infer_dataset_id_from_path(*paths: str) -> Optional[str]:
    """Infer a C-MAPSS dataset id from one or more file paths."""
    for path in paths:
        if not path:
            continue
        match = re.search(r"FD00[1-4]", str(path), flags=re.IGNORECASE)
        if match:
            return match.group(0).upper()
    return None


def resolve_rul_cap(dataset_id: Optional[str] = None,
                    requested_cap: Optional[int] = None,
                    default_cap: int = 125,
                    *paths: str) -> int:
    """Return the benchmark RUL cap/Rmax for labels and evaluation."""
    if requested_cap is not None:
        if requested_cap <= 0:
            raise ValueError("RUL cap must be a positive integer.")
        return int(requested_cap)

    resolved_dataset = dataset_id or infer_dataset_id_from_path(*paths)
    if resolved_dataset in BENCHMARK_RUL_CAPS:
        return BENCHMARK_RUL_CAPS[resolved_dataset]
    return int(default_cap)


def apply_rul_cap_for_evaluation(true_rul: np.ndarray,
                                 pred_rul: np.ndarray,
                                 rul_cap: Optional[int]) -> tuple[np.ndarray, np.ndarray]:
    """Apply benchmark-style cap to true values and clip predictions to the same range."""
    true_eval = np.asarray(true_rul, dtype=np.float32)
    pred_eval = np.asarray(pred_rul, dtype=np.float32)
    if rul_cap is None:
        return true_eval, pred_eval
    return np.minimum(true_eval, rul_cap), np.clip(pred_eval, 0, rul_cap)


def compute_s_score(rul_true: np.ndarray, rul_pred: np.ndarray) -> float:
    """Compute the standard asymmetric C-MAPSS S-score."""
    diff = np.asarray(rul_pred) - np.asarray(rul_true)
    score_early = np.sum(np.exp(-diff[diff < 0] / 13.0) - 1)
    score_late = np.sum(np.exp(diff[diff >= 0] / 10.0) - 1)
    return float(score_early + score_late)


def compute_benchmark_metrics(true_rul: np.ndarray,
                              pred_rul: np.ndarray,
                              rul_cap: Optional[int],
                              s_score_fn=compute_s_score) -> dict:
    """Compute capped benchmark metrics plus raw uncapped reference metrics."""
    true_raw = np.asarray(true_rul, dtype=np.float32)
    pred_raw = np.asarray(pred_rul, dtype=np.float32)
    true_eval, pred_eval = apply_rul_cap_for_evaluation(true_raw, pred_raw, rul_cap)
    return {
        "rmse": float(np.sqrt(mean_squared_error(true_eval, pred_eval))),
        "s_score": float(s_score_fn(true_eval, pred_eval)),
        "rmse_raw": float(np.sqrt(mean_squared_error(true_raw, pred_raw))),
        "s_score_raw": float(s_score_fn(true_raw, pred_raw)),
        "rul_cap": rul_cap,
    }
