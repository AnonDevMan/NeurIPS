import argparse
import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from train import CNN1D
from benchmark_utils import apply_rul_cap_for_evaluation, infer_dataset_id_from_path, resolve_rul_cap


def compute_s_score(rul_true: np.ndarray, rul_pred: np.ndarray) -> float:
    diff = np.array(rul_pred) - np.array(rul_true)
    score_early = np.sum(np.exp(-diff[diff < 0] / 13.0) - 1)
    score_late = np.sum(np.exp(diff[diff >= 0] / 10.0) - 1)
    return float(score_early + score_late)


def load_sequences(
    train_path: str,
    test_path: str,
    early_rul: Optional[int],
) -> Tuple[List[Dict[str, np.ndarray]], List[str]]:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    all_cols = list(train_df.columns)
    start_idx = all_cols.index("T24")
    end_idx = all_cols.index("W32") + 1
    feature_cols = all_cols[start_idx:end_idx]

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(train_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])

    sequences = []
    for engine_id, engine_data in test_df.groupby("id"):
        engine_data = engine_data.sort_values("cycle")
        features = engine_data[feature_cols].values
        rul_raw = engine_data["RUL"].values.astype(float)
        rul = rul_raw.copy()
        if early_rul is not None and early_rul > 0:
            rul = np.minimum(rul, early_rul)
        class_labels = engine_data["fm_label"].values
        cycles = engine_data["cycle"].values
        sequences.append(
            {
                "id": int(engine_id),
                "features": features,
                "rul": rul,
                "rul_raw": rul_raw,
                "class": class_labels,
                "cycles": cycles,
            }
        )

    return sequences, feature_cols


def load_model(
    model_path: str,
    input_channels: int,
    num_classes: Optional[int],
    require_class_head: bool,
) -> Tuple[CNN1D, bool, Optional[int]]:
    state = torch.load(model_path, map_location="cpu")
    if not any(key.startswith("fc_rul") for key in state.keys()):
        raise ValueError("Checkpoint missing fc_rul; likely a TD (RUL-only) model.")

    conv1_weight = state.get("conv1.weight")
    if conv1_weight is not None and conv1_weight.shape[1] != input_channels:
        raise ValueError(
            f"Input channel mismatch: checkpoint has {conv1_weight.shape[1]}, data has {input_channels}."
        )

    has_class_head = any(key.startswith("fc_class") for key in state.keys())
    if require_class_head and not has_class_head:
        raise ValueError("Checkpoint missing fc_class; expected joint model.")

    inferred_classes = None
    if has_class_head:
        weight = state.get("fc_class.weight")
        if weight is not None:
            inferred_classes = int(weight.shape[0])
        elif num_classes is not None:
            inferred_classes = int(num_classes)
        else:
            inferred_classes = 2

    if has_class_head:
        model = CNN1D(input_channels=input_channels, num_classes=inferred_classes)
    else:
        model = CNN1D(input_channels=input_channels)

    model.load_state_dict(state)
    model.eval()

    return model, has_class_head, inferred_classes


def make_windows(features: np.ndarray, window_size: int) -> np.ndarray:
    num_windows = features.shape[0] - window_size + 1
    if num_windows <= 0:
        return np.empty((0, window_size, features.shape[1]), dtype=features.dtype)
    return np.stack([features[i : i + window_size] for i in range(num_windows)], axis=0)


def predict_windows(
    model: CNN1D,
    windows: np.ndarray,
    batch_size: int,
    has_class_head: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    device = model.device
    rul_preds = []
    class_preds = []
    class_probs = []

    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            xb = torch.tensor(windows[i : i + batch_size], dtype=torch.float32).to(device)
            outputs = model(xb)
            if isinstance(outputs, tuple):
                rul_out, class_logits = outputs
                rul_out = rul_out.reshape(-1).detach().cpu().numpy()
                probs = torch.softmax(class_logits, dim=1).detach().cpu().numpy()
                preds = probs.argmax(axis=1)
                rul_preds.append(rul_out)
                if has_class_head:
                    class_preds.append(preds)
                    class_probs.append(probs)
            else:
                rul_out = outputs.reshape(-1).detach().cpu().numpy()
                rul_preds.append(rul_out)

    rul_preds = np.concatenate(rul_preds) if rul_preds else np.array([])
    if has_class_head and class_preds:
        class_preds = np.concatenate(class_preds)
        class_probs = np.concatenate(class_probs)
    else:
        class_preds = None
        class_probs = None

    return rul_preds, class_preds, class_probs


def compute_detection_time(
    pred_classes: np.ndarray,
    true_class: int,
    cycles: np.ndarray,
    rul_targets: np.ndarray,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if pred_classes.size == 0:
        return None, None, None
    if pred_classes[-1] != true_class:
        return None, None, None

    all_correct_after = True
    earliest_idx = None
    for idx in range(len(pred_classes) - 1, -1, -1):
        if pred_classes[idx] != true_class:
            all_correct_after = False
        if all_correct_after and pred_classes[idx] == true_class:
            earliest_idx = idx

    if earliest_idx is None:
        return None, None, None

    detection_cycle = float(cycles[earliest_idx])
    detection_rul = float(rul_targets[earliest_idx])
    if cycles[-1] > 0:
        detection_fraction = float(detection_cycle / cycles[-1])
    else:
        detection_fraction = float((earliest_idx + 1) / len(pred_classes))
    return detection_cycle, detection_rul, detection_fraction


def update_ece_bins(
    confidences: np.ndarray,
    correct: np.ndarray,
    bin_counts: np.ndarray,
    bin_conf_sums: np.ndarray,
    bin_acc_sums: np.ndarray,
    num_bins: int,
) -> None:
    if confidences.size == 0:
        return
    bins = np.minimum((confidences * num_bins).astype(int), num_bins - 1)
    for b in range(num_bins):
        mask = bins == b
        if not mask.any():
            continue
        bin_counts[b] += mask.sum()
        bin_conf_sums[b] += confidences[mask].sum()
        bin_acc_sums[b] += correct[mask].sum()


def compute_classification_metrics(confusion: np.ndarray) -> Dict[str, float]:
    total = confusion.sum()
    if total == 0:
        return {
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
        }

    accuracy = float(np.trace(confusion) / total)
    num_classes = confusion.shape[0]
    support = confusion.sum(axis=1)

    precision_per_class = np.zeros(num_classes)
    recall_per_class = np.zeros(num_classes)
    f1_per_class = np.zeros(num_classes)

    for c in range(num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = precision + recall
        f1 = 2 * precision * recall / denom if denom > 0 else 0.0
        precision_per_class[c] = precision
        recall_per_class[c] = recall
        f1_per_class[c] = f1

    weighted_precision = float((precision_per_class * support).sum() / total)
    weighted_recall = float((recall_per_class * support).sum() / total)
    weighted_f1 = float((f1_per_class * support).sum() / total)

    return {
        "accuracy": accuracy,
        "precision": weighted_precision,
        "recall": weighted_recall,
        "f1": weighted_f1,
    }


def compute_ece(bin_counts: np.ndarray, bin_conf_sums: np.ndarray, bin_acc_sums: np.ndarray) -> float:
    total = bin_counts.sum()
    if total == 0:
        return float("nan")
    ece = 0.0
    for count, conf_sum, acc_sum in zip(bin_counts, bin_conf_sums, bin_acc_sums):
        if count == 0:
            continue
        avg_conf = conf_sum / count
        avg_acc = acc_sum / count
        ece += abs(avg_acc - avg_conf) * (count / total)
    return float(ece)


def evaluate_fraction(
    model: CNN1D,
    sequences: List[Dict[str, np.ndarray]],
    window_size: int,
    fraction: float,
    batch_size: int,
    has_class_head: bool,
    num_classes: Optional[int],
    num_bins: int,
    rul_cap: Optional[int],
) -> Dict[str, float]:
    se_sum = 0.0
    ae_sum = 0.0
    se_sum_raw = 0.0
    ae_sum_raw = 0.0
    num_samples = 0
    num_engines = 0
    s_score_total = 0.0
    s_score_total_raw = 0.0

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64) if has_class_head else None
    bin_counts = np.zeros(num_bins, dtype=np.int64)
    bin_conf_sums = np.zeros(num_bins, dtype=np.float64)
    bin_acc_sums = np.zeros(num_bins, dtype=np.float64)

    last_rul_true = []
    last_rul_pred = []
    last_rul_true_raw = []
    last_rul_pred_raw = []
    last_class_true = []
    last_class_pred = []
    last_confidences = []
    last_correct = []

    detection_cycles = []
    detection_ruls = []
    detection_fracs = []

    for seq in sequences:
        total_len = seq["features"].shape[0]
        trunc_len = total_len if fraction >= 1.0 else int(np.ceil(fraction * total_len))
        if trunc_len < window_size:
            continue
        num_engines += 1

        features = seq["features"][:trunc_len]
        rul_targets = seq["rul"][:trunc_len]
        rul_targets_raw = seq.get("rul_raw", seq["rul"])[:trunc_len]
        class_targets = seq["class"][:trunc_len]
        cycles = seq["cycles"][:trunc_len]

        windows = make_windows(features, window_size)
        rul_window_targets = rul_targets[window_size - 1 : trunc_len]
        rul_window_targets_raw = rul_targets_raw[window_size - 1 : trunc_len]
        class_window_targets = class_targets[window_size - 1 : trunc_len]
        cycle_targets = cycles[window_size - 1 : trunc_len]

        pred_rul, pred_class, pred_probs = predict_windows(
            model, windows, batch_size, has_class_head
        )

        if pred_rul.size == 0:
            continue

        rul_window_targets_eval, pred_rul_eval = apply_rul_cap_for_evaluation(
            rul_window_targets,
            pred_rul,
            rul_cap,
        )
        errors = pred_rul_eval - rul_window_targets_eval
        errors_raw = pred_rul - rul_window_targets_raw
        se_sum += float(np.sum(errors ** 2))
        ae_sum += float(np.sum(np.abs(errors)))
        se_sum_raw += float(np.sum(errors_raw ** 2))
        ae_sum_raw += float(np.sum(np.abs(errors_raw)))
        s_score_total += compute_s_score(rul_window_targets_eval, pred_rul_eval)
        s_score_total_raw += compute_s_score(rul_window_targets_raw, pred_rul)
        num_samples += int(len(pred_rul_eval))

        last_rul_true.append(float(rul_window_targets_eval[-1]))
        last_rul_pred.append(float(pred_rul_eval[-1]))
        last_rul_true_raw.append(float(rul_window_targets_raw[-1]))
        last_rul_pred_raw.append(float(pred_rul[-1]))

        if has_class_head and pred_class is not None:
            valid = class_window_targets >= 0
            if not valid.any():
                continue
            true_labels = class_window_targets[valid].astype(int)
            pred_labels = pred_class[valid].astype(int)

            np.add.at(confusion, (true_labels, pred_labels), 1)

            conf = pred_probs[valid].max(axis=1)
            correct = (pred_labels == true_labels).astype(float)
            update_ece_bins(conf, correct, bin_counts, bin_conf_sums, bin_acc_sums, num_bins)

            last_true = class_window_targets[-1]
            if last_true >= 0:
                last_true = int(last_true)
                last_pred = int(pred_class[-1])
                last_class_true.append(last_true)
                last_class_pred.append(last_pred)
                last_confidences.append(float(pred_probs[-1].max()))
                last_correct.append(float(last_pred == last_true))

            unique, counts = np.unique(true_labels, return_counts=True)
            true_class = int(unique[np.argmax(counts)])
            det_cycle, det_rul, det_frac = compute_detection_time(
                pred_labels, true_class, cycle_targets[valid], rul_window_targets[valid]
            )
            if det_cycle is not None:
                detection_cycles.append(det_cycle)
                detection_ruls.append(det_rul)
                detection_fracs.append(det_frac)

    rmse = float(np.sqrt(se_sum / num_samples)) if num_samples > 0 else float("nan")
    mae = float(ae_sum / num_samples) if num_samples > 0 else float("nan")
    s_score = float(s_score_total) if num_samples > 0 else float("nan")
    rmse_raw = float(np.sqrt(se_sum_raw / num_samples)) if num_samples > 0 else float("nan")
    mae_raw = float(ae_sum_raw / num_samples) if num_samples > 0 else float("nan")
    s_score_raw = float(s_score_total_raw) if num_samples > 0 else float("nan")

    metrics = {
        "rmse": rmse,
        "mae": mae,
        "s_score": s_score,
        "rmse_raw": rmse_raw,
        "mae_raw": mae_raw,
        "s_score_raw": s_score_raw,
        "rul_cap": rul_cap,
        "num_samples": num_samples,
        "num_engines": num_engines,
    }

    if last_rul_true:
        last_true_arr = np.array(last_rul_true, dtype=np.float64)
        last_pred_arr = np.array(last_rul_pred, dtype=np.float64)
        last_errors = last_pred_arr - last_true_arr
        metrics["last_rmse"] = float(np.sqrt(np.mean(last_errors**2)))
        metrics["last_mae"] = float(np.mean(np.abs(last_errors)))
        metrics["last_s_score"] = compute_s_score(last_true_arr, last_pred_arr)
        metrics["last_num_engines"] = int(len(last_true_arr))

        last_true_raw_arr = np.array(last_rul_true_raw, dtype=np.float64)
        last_pred_raw_arr = np.array(last_rul_pred_raw, dtype=np.float64)
        last_errors_raw = last_pred_raw_arr - last_true_raw_arr
        metrics["last_rmse_raw"] = float(np.sqrt(np.mean(last_errors_raw**2)))
        metrics["last_mae_raw"] = float(np.mean(np.abs(last_errors_raw)))
        metrics["last_s_score_raw"] = compute_s_score(last_true_raw_arr, last_pred_raw_arr)
    else:
        metrics["last_rmse"] = float("nan")
        metrics["last_mae"] = float("nan")
        metrics["last_s_score"] = float("nan")
        metrics["last_rmse_raw"] = float("nan")
        metrics["last_mae_raw"] = float("nan")
        metrics["last_s_score_raw"] = float("nan")
        metrics["last_num_engines"] = 0

    if has_class_head and confusion is not None:
        cls_metrics = compute_classification_metrics(confusion)
        ece = compute_ece(bin_counts, bin_conf_sums, bin_acc_sums)
        metrics.update(cls_metrics)
        metrics["ece"] = ece

        if last_class_true:
            last_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
            last_true_arr = np.array(last_class_true, dtype=int)
            last_pred_arr = np.array(last_class_pred, dtype=int)
            np.add.at(last_confusion, (last_true_arr, last_pred_arr), 1)
            last_cls_metrics = compute_classification_metrics(last_confusion)
            last_bin_counts = np.zeros(num_bins, dtype=np.int64)
            last_bin_conf_sums = np.zeros(num_bins, dtype=np.float64)
            last_bin_acc_sums = np.zeros(num_bins, dtype=np.float64)
            update_ece_bins(
                np.array(last_confidences, dtype=np.float64),
                np.array(last_correct, dtype=np.float64),
                last_bin_counts,
                last_bin_conf_sums,
                last_bin_acc_sums,
                num_bins,
            )
            metrics["last_accuracy"] = last_cls_metrics["accuracy"]
            metrics["last_precision"] = last_cls_metrics["precision"]
            metrics["last_recall"] = last_cls_metrics["recall"]
            metrics["last_f1"] = last_cls_metrics["f1"]
            metrics["last_ece"] = compute_ece(last_bin_counts, last_bin_conf_sums, last_bin_acc_sums)
        else:
            metrics["last_accuracy"] = float("nan")
            metrics["last_precision"] = float("nan")
            metrics["last_recall"] = float("nan")
            metrics["last_f1"] = float("nan")
            metrics["last_ece"] = float("nan")

        if detection_cycles:
            metrics["detection_cycle_mean"] = float(np.mean(detection_cycles))
            metrics["detection_cycle_std"] = float(np.std(detection_cycles))
            metrics["detection_rul_mean"] = float(np.mean(detection_ruls))
            metrics["detection_rul_std"] = float(np.std(detection_ruls))
            metrics["detection_fraction_mean"] = float(np.mean(detection_fracs))
            metrics["detection_fraction_std"] = float(np.std(detection_fracs))
            metrics["detection_coverage"] = float(len(detection_cycles) / max(num_engines, 1))
        else:
            metrics["detection_cycle_mean"] = float("nan")
            metrics["detection_cycle_std"] = float("nan")
            metrics["detection_rul_mean"] = float("nan")
            metrics["detection_rul_std"] = float("nan")
            metrics["detection_fraction_mean"] = float("nan")
            metrics["detection_fraction_std"] = float("nan")
            metrics["detection_coverage"] = 0.0
    else:
        metrics.update(
            {
                "accuracy": float("nan"),
                "precision": float("nan"),
                "recall": float("nan"),
                "f1": float("nan"),
                "ece": float("nan"),
                "last_accuracy": float("nan"),
                "last_precision": float("nan"),
                "last_recall": float("nan"),
                "last_f1": float("nan"),
                "last_ece": float("nan"),
                "detection_cycle_mean": float("nan"),
                "detection_cycle_std": float("nan"),
                "detection_rul_mean": float("nan"),
                "detection_rul_std": float("nan"),
                "detection_fraction_mean": float("nan"),
                "detection_fraction_std": float("nan"),
                "detection_coverage": float("nan"),
            }
        )

    return metrics


def parse_fractions(fractions: str) -> List[float]:
    return [float(x.strip()) for x in fractions.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate models on full trajectories and partial observation fractions."
    )
    parser.add_argument(
        "--train_path",
        type=str,
        default="./Data/FD003-train_with_FMlabel.csv",
        help="Path to training CSV for scaling.",
    )
    parser.add_argument(
        "--test_path",
        type=str,
        default="./Data/FD003-test_with_FMlabel.csv",
        help="Path to test CSV for evaluation.",
    )
    parser.add_argument("--window_size", type=int, default=30, help="Window size for evaluation.")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for inference.")
    parser.add_argument(
        "--fractions",
        type=str,
        default="0.1,0.25,0.5,0.75,1.0",
        help="Comma-separated list of observation fractions.",
    )
    parser.add_argument(
        "--early_rul",
        type=int,
        default=None,
        help="RUL cap to match training. Use -1 to disable.",
    )
    parser.add_argument(
        "--rul_cap",
        type=int,
        default=None,
        help="Alias for --early_rul.",
    )
    parser.add_argument(
        "--num_bins",
        type=int,
        default=10,
        help="Number of bins for ECE.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="",
        help="Path to a single model to evaluate.",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "saved_models")),
        help="Directory to scan for models when model_path is not provided.",
    )
    parser.add_argument(
        "--allow_rul_only",
        action="store_true",
        help="Allow evaluating checkpoints without a classification head.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.pth",
        help="Glob pattern for model files.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="evaluation_full_suite_results.csv",
        help="CSV file to write results.",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=None,
        help="Override number of classes for models with classification head.",
    )

    args = parser.parse_args()
    if args.rul_cap is not None:
        args.early_rul = args.rul_cap

    inferred_dataset_id = infer_dataset_id_from_path(args.train_path, args.test_path)
    early_rul = (
        None
        if args.early_rul is not None and args.early_rul <= 0
        else resolve_rul_cap(dataset_id=inferred_dataset_id, requested_cap=args.early_rul)
    )
    fractions = parse_fractions(args.fractions)
    sequences, feature_cols = load_sequences(args.train_path, args.test_path, early_rul)
    input_channels = len(feature_cols)

    if args.model_path:
        model_paths = [args.model_path]
    else:
        model_paths = glob.glob(os.path.join(args.model_dir, args.pattern))

    if not model_paths:
        print("No model files found.")
        return

    all_results = []

    for model_path in sorted(model_paths):
        model_name = os.path.basename(model_path)
        print(f"Evaluating {model_name}")
        try:
            model, has_class_head, inferred_classes = load_model(
                model_path,
                input_channels,
                args.num_classes,
                require_class_head=not args.allow_rul_only,
            )
        except (ValueError, RuntimeError) as exc:
            print(f"Skipping {model_name}: {exc}")
            continue
        num_classes = inferred_classes if inferred_classes is not None else args.num_classes

        for frac in fractions:
            metrics = evaluate_fraction(
                model=model,
                sequences=sequences,
                window_size=args.window_size,
                fraction=frac,
                batch_size=args.batch_size,
                has_class_head=has_class_head,
                num_classes=num_classes if has_class_head else None,
                num_bins=args.num_bins,
                rul_cap=early_rul,
            )
            metrics.update(
                {
                    "model": model_name,
                    "fraction": frac,
                    "has_class_head": has_class_head,
                }
            )
            all_results.append(metrics)
            print(
                f"  fraction={frac:.2f} rmse={metrics['rmse']:.4f} "
                f"mae={metrics['mae']:.4f} acc={metrics.get('accuracy', float('nan')):.4f} "
                f"f1={metrics.get('f1', float('nan')):.4f} ece={metrics.get('ece', float('nan')):.4f} "
                f"last_rmse={metrics.get('last_rmse', float('nan')):.4f}"
            )

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(args.output_csv, index=False)
    print(f"Wrote results to {args.output_csv}")


if __name__ == "__main__":
    main()
