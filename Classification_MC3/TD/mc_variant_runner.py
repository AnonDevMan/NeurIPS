import argparse
import argparse
import datetime
import os

import numpy as np
import torch
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

import mc_algorithm as base
from model_variants import model_info_lines
from variant_trainers import build_mc_train_fn


def main(backbone_name: str, variant_tag: str, variant_label: str, model_kwargs: dict):
    parser = argparse.ArgumentParser(
        description=(
            f"Train and evaluate Monte Carlo RUL model with a simple {variant_label} backbone."
        )
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="FD002",
        choices=["FD001", "FD002", "FD003", "FD004"],
        help="Dataset ID to use",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument(
        "--full_traj_percentage",
        type=float,
        default=1.0,
        help="Percentage of training trajectories to use in full (0.0 to 1.0)",
    )
    parser.add_argument(
        "--partial_traj_ratio",
        type=float,
        default=0.0,
        help="Ratio of lifetime for partial training trajectories (0.0 to < 1.0)",
    )
    parser.add_argument("--seed", type=int, default=83, help="Base random seed for experiments")
    parser.add_argument(
        "--num_experiments",
        type=int,
        default=1,
        help="Number of experiments to run with different seeds",
    )
    parser.add_argument(
        "--window_length",
        type=int,
        default=None,
        help="Specify window length (optional, uses dataset default if None)",
    )
    parser.add_argument(
        "--rul_cap",
        type=int,
        default=None,
        help="RUL cap/Rmax for benchmark-style labels and evaluation.",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="saved_models",
        help="Directory to save trained models and info files",
    )
    args = parser.parse_args()
    args.rul_cap = base.resolve_rul_cap(dataset_id=args.dataset, requested_cap=args.rul_cap)

    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    if args.num_experiments == 1:
        random_seeds = [args.seed]
    else:
        np.random.seed(args.seed)
        random_seeds = np.random.randint(low=1, high=10000, size=args.num_experiments)

    base.model_dir = model_dir
    base.train_mc_model = build_mc_train_fn(
        backbone_name=backbone_name,
        model_kwargs=model_kwargs,
        compute_val_error_fn=base.compute_true_val_error,
    )

    rmse_list = []
    sscore_list = []
    run_infos = []

    for n in range(args.num_experiments):
        current_seed = random_seeds[n]
        print(f"\n--- Experiment {n + 1}/{args.num_experiments} (Seed: {current_seed}) ---")
        torch.manual_seed(current_seed)
        np.random.seed(current_seed)

        print(f"Preparing data for {args.dataset}...")
        print(
            "DEBUG: Calling prepare_data with "
            f"dataset_id={args.dataset}, window_length={args.window_length}, seed={current_seed}"
        )
        train_path, test_path, rul_path = base.get_cmapss_paths(args.dataset)
        (
            train_data,
            test_data_df,
            true_rul,
            actual_window_length,
            shift,
            early_rul,
            _full_traj_pct,
            _partial_ratio,
            _seed_used,
        ) = base.prepare_data(
            train_path=train_path,
            test_path=test_path,
            rul_path=rul_path,
            dataset_id=args.dataset,
            window_length=args.window_length,
            early_rul=args.rul_cap,
            full_trajectory_percentage=args.full_traj_percentage,
            partial_trajectory_ratio=args.partial_traj_ratio,
            random_seed=current_seed,
        )

        engine_ids = train_data[0].unique()
        train_engines, val_engines = train_test_split(
            engine_ids, test_size=0.2, random_state=current_seed
        )

        print(f"Training engines: {len(train_engines)}, Validation engines: {len(val_engines)}")

        num_full_trajectories = int(np.ceil(len(train_engines) * args.full_traj_percentage))
        if num_full_trajectories > 0:
            np.random.seed(current_seed)
            full_trajectory_engines = np.random.choice(
                train_engines, size=num_full_trajectories, replace=False
            )
        else:
            full_trajectory_engines = np.array([])

        processed_train_data_list = []
        processed_train_targets_list = []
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
                shift=shift,
                early_rul=early_rul,
                partial_ratio=partial_ratio_for_engine,
                padding_length=0,
                target_for_all_timestamps=True,
            )

            processed_train_data_list.append(data_for_machine)
            processed_train_targets_list.append(targets_for_machine)

        processed_val_data_list = []
        processed_val_targets_list = []
        for engine_id in val_engines:
            temp_val_data = train_data[train_data[0] == engine_id].drop(columns=[0]).values

            data_for_machine, targets_for_machine = base.process_engine_data(
                temp_val_data,
                window_length=actual_window_length,
                shift=shift,
                early_rul=early_rul,
                partial_ratio=0.0,
                padding_length=0,
                target_for_all_timestamps=True,
            )

            processed_val_data_list.append(data_for_machine)
            processed_val_targets_list.append(targets_for_machine)

        if processed_train_data_list:
            processed_train_data = np.concatenate(processed_train_data_list)
            processed_train_targets = np.concatenate(processed_train_targets_list)
        else:
            print("Warning: No training data generated. Check percentages.")
            processed_train_data = np.array([])
            processed_train_targets = np.array([])

        if processed_val_data_list:
            processed_val_data = np.concatenate(processed_val_data_list)
            processed_val_targets = np.concatenate(processed_val_targets_list)
        else:
            print("Warning: No validation data generated.")
            processed_val_data = np.array([])
            processed_val_targets = np.array([])

        print(
            "Data prepared. "
            f"Training data shape: {processed_train_data.shape}, "
            f"Validation data shape: {processed_val_data.shape}, "
            f"Actual window length: {actual_window_length}"
        )

        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = (
            f"{run_id}_td_mc_{variant_tag}_{args.dataset}_"
            f"f{args.full_traj_percentage}_p{args.partial_traj_ratio}_s{current_seed}"
        )

        true_rul_eval, pred_rul_eval = base.train_and_evaluate(
            processed_train_data,
            processed_train_targets,
            processed_val_data=processed_val_data,
            processed_val_targets=processed_val_targets,
            test_data=test_data_df,
            true_rul=true_rul,
            window_length=actual_window_length,
            shift=shift,
            model_name=model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )

        if len(pred_rul_eval) > 0:
            raw_rmse = np.sqrt(mean_squared_error(true_rul_eval, pred_rul_eval))
            raw_s_score = base.compute_s_score(true_rul_eval, pred_rul_eval)
            true_rul_eval_capped, pred_rul_eval_capped = base.apply_rul_cap_for_evaluation(
                true_rul_eval,
                pred_rul_eval,
                args.rul_cap,
            )
            rmse = np.sqrt(mean_squared_error(true_rul_eval_capped, pred_rul_eval_capped))
            s_score = base.compute_s_score(true_rul_eval_capped, pred_rul_eval_capped)

            print("\n" + "=" * 60)
            print("LAST-WINDOW EVALUATION (Final Window Per Engine)")
            print("=" * 60)
            print(f"Benchmark RUL cap/Rmax: {args.rul_cap}")
            print(f"Benchmark capped RMSE: {rmse:.4f}")
            print(f"Benchmark capped S-Score: {s_score:.4f}")
            print(f"Raw NASA RMSE (uncapped reference): {raw_rmse:.4f}")
            print(f"Raw NASA S-Score (uncapped reference): {raw_s_score:.4f}")
            print(f"Number of test engines: {len(true_rul_eval)}")
            print("=" * 60)

            rmse_list.append(rmse)
            sscore_list.append(s_score)

            info_path = os.path.join(model_dir, f"{model_name}_info.txt")
            extra_lines = [
                f"model_name: {model_name}",
                f"dataset: {args.dataset}",
                f"seed: {current_seed}",
                f"rul_cap: {args.rul_cap}",
                f"best_model_path: {os.path.join(model_dir, f'{model_name}.pth')}",
            ]
            extra_lines.extend(model_info_lines(backbone_name, model_kwargs))
            run_infos.append(
                {
                    "info_path": info_path,
                    "metrics": {
                        "last_window_rmse": rmse,
                        "last_window_s_score": s_score,
                        "last_window_rmse_raw": raw_rmse,
                        "last_window_s_score_raw": raw_s_score,
                        "rul_cap": args.rul_cap,
                        "num_engines": len(true_rul_eval),
                    },
                    "extra_lines": extra_lines,
                }
            )
        else:
            print(f"Experiment {n + 1} - Evaluation failed or produced no results.")

    if rmse_list:
        print(
            f"\n--- Overall Results ({args.num_experiments} experiments) ---\n"
            f"Dataset: {args.dataset}, Full %: {args.full_traj_percentage}, "
            f"Partial Ratio: {args.partial_traj_ratio}"
        )
        print(f"Final Mean RMSE: {np.mean(rmse_list):.4f} (Std: {np.std(rmse_list):.4f})")
        print(f"Final Mean S-Score: {np.mean(sscore_list):.4f} (Std: {np.std(sscore_list):.4f})")
    else:
        print("\nNo successful experiments completed.")

    for run_info in run_infos:
        base.append_run_info(
            run_info["info_path"],
            args=args,
            metrics=run_info["metrics"],
            extra_lines=run_info["extra_lines"],
        )
