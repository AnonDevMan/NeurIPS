import argparse
import argparse
import datetime
import os

import numpy as np
import torch
from sklearn.model_selection import train_test_split

import td_algorithm_zero as base
from model_variants import model_info_lines
from variant_trainers import build_td_train_fn


def main(backbone_name: str, variant_tag: str, variant_label: str, model_kwargs: dict):
    parser = argparse.ArgumentParser(
        description=f"Train TD(0) RUL model with a simple {variant_label} backbone."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="FD003",
        choices=["FD001", "FD002", "FD003", "FD004"],
        help="Dataset ID to use",
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=30,
        help="Sliding window size for feature extraction (input to model)",
    )
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor for TD learning")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.001,
        help="Learning rate for optimizer",
    )
    parser.add_argument(
        "--use_piecewise",
        type=lambda x: x.lower() in ("true", "1", "yes"),
        default=True,
        metavar="BOOL",
        help="Use piecewise reward structure (default: True). Set to False for linear.",
    )
    parser.add_argument(
        "--full_traj_percentage",
        type=float,
        default=1.0,
        help="Percentage of trajectories to use in full (0.0 to 1.0)",
    )
    parser.add_argument(
        "--partial_traj_ratio",
        type=float,
        default=0.0,
        help="Ratio of lifetime to observe for partial trajectories (0.0 to < 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=83,
        help="Random seed for train/validation split and trajectory selection",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="saved_models",
        help="Directory to save trained models and info files",
    )
    parser.add_argument(
        "--rul_cap",
        type=int,
        default=None,
        help="RUL cap/Rmax for benchmark-style labels and evaluation.",
    )
    parser.add_argument(
        "--engine_wise_split",
        type=lambda x: x.lower() in ("true", "1", "yes"),
        default=True,
        metavar="BOOL",
        help="Use engine-wise train/val split (default: True).",
    )

    args = parser.parse_args()
    args.rul_cap = base.resolve_rul_cap(dataset_id=args.dataset, requested_cap=args.rul_cap)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)

    dataset_id = args.dataset
    train_path, test_path, rul_path = base.get_cmapss_paths(dataset_id)

    (
        train_data,
        _test_data,
        _true_rul,
        actual_window_length,
        _shift,
        actual_early_rul,
        _full_traj_pct,
        _partial_ratio,
        _seed_used,
    ) = base.prepare_data(
        train_path=train_path,
        test_path=test_path,
        rul_path=rul_path,
        dataset_id=dataset_id,
        window_length=args.window_size,
        shift=1,
        early_rul=args.rul_cap if args.use_piecewise else None,
        full_trajectory_percentage=args.full_traj_percentage,
        partial_trajectory_ratio=args.partial_traj_ratio,
        random_seed=args.seed,
    )

    if args.engine_wise_split:
        engine_ids = train_data[0].unique()
        train_engines, val_engines = train_test_split(
            engine_ids, test_size=0.2, random_state=args.seed
        )

        print(
            f"Using ENGINE-WISE split: Training engines: {len(train_engines)}, "
            f"Validation engines: {len(val_engines)}"
        )

        num_full_trajectories = int(np.ceil(len(train_engines) * args.full_traj_percentage))
        if num_full_trajectories > 0:
            np.random.seed(args.seed)
            full_trajectory_engines = np.random.choice(
                train_engines, size=num_full_trajectories, replace=False
            )
        else:
            full_trajectory_engines = np.array([])

        x_train_list = []
        y_train_list = []
        for engine_id in train_engines:
            temp_train_data = train_data[train_data[0] == engine_id].drop(columns=[0]).values

            if engine_id in full_trajectory_engines:
                partial_ratio_for_engine = 0.0
            else:
                partial_ratio_for_engine = args.partial_traj_ratio

            if partial_ratio_for_engine == 0.0 and engine_id not in full_trajectory_engines:
                continue

            data_for_machine, targets_for_machine = base.process_engine_data(
                temp_train_data,
                window_length=actual_window_length,
                shift=1,
                early_rul=actual_early_rul if args.use_piecewise else None,
                partial_ratio=partial_ratio_for_engine,
                padding_length=0,
                target_for_all_timestamps=True,
            )

            x_train_list.append(data_for_machine)
            y_train_list.append(targets_for_machine)

        x_val_list = []
        y_val_list = []
        for engine_id in val_engines:
            temp_val_data = train_data[train_data[0] == engine_id].drop(columns=[0]).values

            data_for_machine, targets_for_machine = base.process_engine_data(
                temp_val_data,
                window_length=actual_window_length,
                shift=1,
                early_rul=actual_early_rul if args.use_piecewise else None,
                partial_ratio=0.0,
                padding_length=0,
                target_for_all_timestamps=True,
            )

            x_val_list.append(data_for_machine)
            y_val_list.append(targets_for_machine)

        if x_train_list:
            x_train = np.concatenate(x_train_list)
            y_train = np.concatenate(y_train_list)
        else:
            print("Warning: No training data generated. Check percentages.")
            x_train = np.array([])
            y_train = np.array([])

        if x_val_list:
            x_val = np.concatenate(x_val_list)
            y_val = np.concatenate(y_val_list)
        else:
            print("Warning: No validation data generated.")
            x_val = np.array([])
            y_val = np.array([])
    else:
        print("Using WINDOW-LEVEL split (no engine-wise separation)")

        engine_ids = train_data[0].unique()
        num_full_trajectories = int(np.ceil(len(engine_ids) * args.full_traj_percentage))
        if num_full_trajectories > 0:
            np.random.seed(args.seed)
            full_trajectory_engines = np.random.choice(
                engine_ids, size=num_full_trajectories, replace=False
            )
        else:
            full_trajectory_engines = np.array([])

        x_all_list = []
        y_all_list = []
        for engine_id in engine_ids:
            temp_train_data = train_data[train_data[0] == engine_id].drop(columns=[0]).values

            if engine_id in full_trajectory_engines:
                partial_ratio_for_engine = 0.0
            else:
                partial_ratio_for_engine = args.partial_traj_ratio

            if partial_ratio_for_engine == 0.0 and engine_id not in full_trajectory_engines:
                continue

            data_for_machine, targets_for_machine = base.process_engine_data(
                temp_train_data,
                window_length=actual_window_length,
                shift=1,
                early_rul=actual_early_rul if args.use_piecewise else None,
                partial_ratio=partial_ratio_for_engine,
                padding_length=0,
                target_for_all_timestamps=True,
            )

            x_all_list.append(data_for_machine)
            y_all_list.append(targets_for_machine)

        if x_all_list:
            x_all = np.concatenate(x_all_list)
            y_all = np.concatenate(y_all_list)
            x_train, x_val, y_train, y_val = train_test_split(
                x_all, y_all, test_size=0.2, random_state=args.seed
            )
        else:
            print("Warning: No data generated. Check percentages.")
            x_train = np.array([])
            x_val = np.array([])
            y_train = np.array([])
            y_val = np.array([])

    print(f"Processed Train Data Shape (after split): {x_train.shape}")
    print(f"Processed Train Targets Shape (after split): {y_train.shape}")
    print(f"Processed Val Data Shape (after split): {x_val.shape}")
    print(f"Processed Val Targets Shape (after split): {y_val.shape}")

    base.train_td_model = build_td_train_fn(
        backbone_name=backbone_name,
        model_kwargs=model_kwargs,
        compute_val_error_fn=base.compute_true_val_error,
    )

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = (
        f"{run_id}_td_td0_{variant_tag}_{dataset_id}_"
        f"f{args.full_traj_percentage}_p{args.partial_traj_ratio}_s{args.seed}"
    )

    td_model = base.train_td_model(
        x_train,
        y_train,
        val_data=x_val,
        val_targets=y_val,
        model_name=model_name,
        use_piecewise=args.use_piecewise,
        early_rul=actual_early_rul,
        window_size=args.window_size,
        use_oversampling=False,
        gamma=args.gamma,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        model_save_path=model_dir,
    )

    print("\n" + "=" * 60)
    print("LAST-WINDOW EVALUATION (Final Window Per Engine)")
    print("=" * 60)
    cmapss_metrics = base.compute_cmapss_style_metrics(td_model, dataset_id, args.window_size, args.rul_cap)
    if cmapss_metrics:
        print(f"Benchmark RUL cap/Rmax: {cmapss_metrics['rul_cap']}")
        print(f"Benchmark capped RMSE: {cmapss_metrics['rmse']:.4f}")
        print(f"Benchmark capped S-Score: {cmapss_metrics['s_score']:.4f}")
        print(f"Raw NASA RMSE (uncapped reference): {cmapss_metrics['rmse_raw']:.4f}")
        print(f"Raw NASA S-Score (uncapped reference): {cmapss_metrics['s_score_raw']:.4f}")
        print(f"Number of test engines: {cmapss_metrics['num_engines']}")
        print("=" * 60)

    print(f"TD(0) training completed for dataset {dataset_id} with config: {args}")
    info_path = os.path.join(model_dir, f"{model_name}_info.txt")
    metrics = {}
    if cmapss_metrics:
        metrics = {
            "last_window_rmse": cmapss_metrics["rmse"],
            "last_window_s_score": cmapss_metrics["s_score"],
            "last_window_rmse_raw": cmapss_metrics["rmse_raw"],
            "last_window_s_score_raw": cmapss_metrics["s_score_raw"],
            "rul_cap": cmapss_metrics["rul_cap"],
            "num_engines": cmapss_metrics["num_engines"],
        }

    extra_lines = [
        f"model_name: {model_name}",
        f"dataset: {dataset_id}",
        f"rul_cap: {args.rul_cap}",
        f"best_model_path: {os.path.join(model_dir, f'{model_name}.pth')}",
    ]
    extra_lines.extend(model_info_lines(backbone_name, model_kwargs))
    base.append_run_info(info_path, args=args, metrics=metrics, extra_lines=extra_lines)
    return td_model
