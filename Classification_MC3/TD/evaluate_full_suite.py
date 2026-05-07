import argparse
import glob
import importlib.util
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from preprocessing import prepare_data, process_input_data_with_targets
from cmapss_paths import get_cmapss_data_dir
from benchmark_utils import apply_rul_cap_for_evaluation


def compute_s_score(rul_true: np.ndarray, rul_pred: np.ndarray) -> float:
    diff = rul_pred - rul_true
    score_early = np.sum(np.exp(-diff[diff < 0] / 13.0) - 1)
    score_late = np.sum(np.exp(diff[diff >= 0] / 10.0) - 1)
    return float(score_early + score_late)


def parse_fractions(fractions: str) -> List[float]:
    return [float(x.strip()) for x in fractions.split(",") if x.strip()]


def predict_windows(model, windows: np.ndarray, batch_size: int) -> np.ndarray:
    device = model.device
    preds = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            xb = torch.tensor(windows[i : i + batch_size], dtype=torch.float32).to(device)
            out = model(xb)
            if isinstance(out, tuple):
                out = out[0]
            out = out.reshape(-1).detach().cpu().numpy()
            preds.append(out)
    return np.concatenate(preds) if preds else np.array([])


def build_rul_sequence(length: int, final_rul: float, early_rul: Optional[int]) -> np.ndarray:
    rul = np.arange(length - 1, -1, -1) + float(final_rul)
    if early_rul is not None and early_rul > 0:
        rul = np.minimum(rul, early_rul)
    return rul


def load_cnn_class(train_path: str, class_name: str = "CNN1D"):
    module_name = f"_cnn_{abs(hash(train_path))}"
    spec = importlib.util.spec_from_file_location(module_name, train_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {train_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def load_model_robust(
    model_path: str,
    input_channels: int,
    skip_joint: bool = False,
) -> Tuple[torch.nn.Module, bool]:
    state = torch.load(model_path, map_location="cpu")
    has_joint_head = any(key.startswith("fc_rul") for key in state.keys())
    if skip_joint and has_joint_head:
        raise ValueError("Joint model detected (fc_rul). Skipping TD-only evaluation.")

    conv1_weight = state.get("conv1.weight")
    if conv1_weight is not None and conv1_weight.shape[1] != input_channels:
        raise ValueError(
            f"Input channel mismatch: checkpoint has {conv1_weight.shape[1]}, data has {input_channels}."
        )

    td_root = os.path.dirname(__file__)

    if has_joint_head:
        num_classes = 2
        class_weight = state.get("fc_class.weight")
        if class_weight is not None:
            num_classes = int(class_weight.shape[0])

        td_cls_path = os.path.normpath(os.path.join(td_root, "..", "TD and Classification"))
        joint_train_path = os.path.join(td_cls_path, "train.py")
        JointCNN = load_cnn_class(joint_train_path)
        model = JointCNN(input_channels=input_channels, num_classes=num_classes)
    else:
        td_train_path = os.path.join(td_root, "train.py")
        RULCNN = load_cnn_class(td_train_path)
        model = RULCNN(input_channels=input_channels)

    model.load_state_dict(state)
    model.eval()
    return model, has_joint_head


def evaluate_fraction(
    model,
    test_data: pd.DataFrame,
    true_rul: np.ndarray,
    window_size: int,
    shift: int,
    fraction: float,
    batch_size: int,
    early_rul: Optional[int],
) -> Dict[str, float]:
    se_sum = 0.0
    ae_sum = 0.0
    se_sum_raw = 0.0
    ae_sum_raw = 0.0
    num_samples = 0
    num_engines = 0
    s_score_total = 0.0
    s_score_total_raw = 0.0
    last_rul_true = []
    last_rul_pred = []
    last_rul_true_raw = []
    last_rul_pred_raw = []

    engine_ids = test_data[0].unique()
    for engine_id in engine_ids:
        engine_data = test_data[test_data[0] == engine_id].drop(columns=[0]).values
        total_len = engine_data.shape[0]
        trunc_len = total_len if fraction >= 1.0 else int(np.ceil(fraction * total_len))
        if trunc_len < window_size:
            continue

        final_rul = true_rul[int(engine_id) - 1]
        rul_seq = build_rul_sequence(total_len, final_rul, early_rul)[:trunc_len]
        rul_seq_raw = build_rul_sequence(total_len, final_rul, None)[:trunc_len]

        windows, rul_targets = process_input_data_with_targets(
            engine_data[:trunc_len],
            target_data=rul_seq,
            window_length=window_size,
            shift=shift,
            target_for_all_timestamps=False,
        )

        if windows.size == 0:
            continue

        preds = predict_windows(model, windows, batch_size)
        if preds.size == 0:
            continue

        target_indices = np.arange(window_size - 1, trunc_len, shift)
        rul_targets_raw = rul_seq_raw[target_indices]

        rul_targets_eval, preds_eval = apply_rul_cap_for_evaluation(rul_targets, preds, early_rul)
        errors = preds_eval - rul_targets_eval
        errors_raw = preds - rul_targets_raw
        se_sum += float(np.sum(errors ** 2))
        ae_sum += float(np.sum(np.abs(errors)))
        se_sum_raw += float(np.sum(errors_raw ** 2))
        ae_sum_raw += float(np.sum(np.abs(errors_raw)))
        num_samples += int(len(preds_eval))
        s_score_total += compute_s_score(rul_targets_eval, preds_eval)
        s_score_total_raw += compute_s_score(rul_targets_raw, preds)
        num_engines += 1
        last_rul_true.append(float(rul_targets_eval[-1]))
        last_rul_pred.append(float(preds_eval[-1]))
        last_rul_true_raw.append(float(rul_targets_raw[-1]))
        last_rul_pred_raw.append(float(preds[-1]))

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
        "rul_cap": early_rul,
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

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RUL-only models across observation fractions (full trajectories)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="FD003",
        choices=["FD001", "FD002", "FD003", "FD004"],
        help="Dataset ID.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="",
        help="Directory containing CMAPSS train/test/RUL files.",
    )
    parser.add_argument("--window_size", type=int, default=None, help="Window size for evaluation.")
    parser.add_argument("--shift", type=int, default=1, help="Shift for sliding windows.")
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
        help="RUL cap to match training; set -1 to disable.",
    )
    parser.add_argument(
        "--rul_cap",
        type=int,
        default=None,
        help="Alias for --early_rul.",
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
        "--include_joint",
        action="store_true",
        help="Include joint (TD+Classification) checkpoints in TD evaluation.",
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

    args = parser.parse_args()
    if args.rul_cap is not None:
        args.early_rul = args.rul_cap

    data_dir = args.data_dir
    if not data_dir:
        data_dir = get_cmapss_data_dir(args.dataset)

    train_path = os.path.join(data_dir, f"train_{args.dataset}.txt")
    test_path = os.path.join(data_dir, f"test_{args.dataset}.txt")
    rul_path = os.path.join(data_dir, f"RUL_{args.dataset}.txt")

    (
        _,
        _,
        test_data,
        true_rul,
        default_window,
        shift,
        actual_early_rul,
    ) = prepare_data(train_path, test_path, rul_path, args.dataset)

    window_size = args.window_size if args.window_size is not None else default_window
    shift = args.shift if args.shift is not None else shift
    early_rul = actual_early_rul
    if args.early_rul is not None:
        early_rul = None if args.early_rul <= 0 else args.early_rul

    if args.model_path:
        model_paths = [args.model_path]
    else:
        model_paths = glob.glob(os.path.join(args.model_dir, args.pattern))

    if not model_paths:
        print("No model files found.")
        return

    fractions = parse_fractions(args.fractions)
    all_results = []

    for model_path in sorted(model_paths):
        model_name = os.path.basename(model_path)
        print(f"Evaluating {model_name}")
        input_channels = test_data.drop(columns=[0]).shape[1]
        try:
            model, _ = load_model_robust(
                model_path,
                input_channels=input_channels,
                skip_joint=not args.include_joint,
            )
        except (ValueError, RuntimeError) as exc:
            print(f"Skipping {model_name}: {exc}")
            continue

        for frac in fractions:
            metrics = evaluate_fraction(
                model=model,
                test_data=test_data,
                true_rul=true_rul,
                window_size=window_size,
                shift=shift,
                fraction=frac,
                batch_size=args.batch_size,
                early_rul=early_rul,
            )
            metrics.update({"model": model_name, "fraction": frac})
            all_results.append(metrics)
            print(
                f"  fraction={frac:.2f} rmse={metrics['rmse']:.4f} "
                f"mae={metrics['mae']:.4f} s_score={metrics['s_score']:.4f} "
                f"last_rmse={metrics.get('last_rmse', float('nan')):.4f}"
            )

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(args.output_csv, index=False)
    print(f"Wrote results to {args.output_csv}")


if __name__ == "__main__":
    main()
