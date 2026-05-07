import argparse
import os
import re
import subprocess
import sys
from typing import List, Optional

import numpy as np
import pandas as pd


def parse_list(values: Optional[str]) -> List[float]:
    if not values:
        return []
    return [float(v.strip()) for v in values.split(",") if v.strip()]


def parse_int_list(values: Optional[str]) -> List[int]:
    if not values:
        return []
    items = []
    for part in values.split(","):
        part = part.strip()
        if not part:
            continue
        items.append(int(part))
    return items


def strip_seed_suffix(model_name: str) -> str:
    if not model_name:
        return model_name
    name = str(model_name)
    name = re.sub(r"^best_", "", name)
    name = re.sub(r"^\d{8}_\d{6}_", "", name)
    return re.sub(r"_s\d+(?=\.[^.]+$|$)", "", name)


def load_results(path: str, source: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()
    df["source"] = source
    if "fraction" in df.columns:
        df["fraction"] = pd.to_numeric(df["fraction"], errors="coerce")
    for col in (
        "rul_cap",
        "rmse",
        "rmse_raw",
        "mae",
        "mae_raw",
        "s_score",
        "s_score_raw",
        "last_rmse",
        "last_rmse_raw",
        "last_mae",
        "last_mae_raw",
        "last_s_score",
        "last_s_score_raw",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def has_data_rows(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return False
    return not df.empty


def filter_fraction(df: pd.DataFrame, fractions: List[float]) -> pd.DataFrame:
    if not fractions or "fraction" not in df.columns:
        return df
    mask = np.zeros(len(df), dtype=bool)
    for frac in fractions:
        mask |= np.isclose(df["fraction"].values, frac)
    return df[mask]


def filter_models(df: pd.DataFrame, pattern: Optional[str]) -> pd.DataFrame:
    if not pattern or "model" not in df.columns:
        return df
    regex = re.compile(pattern)
    return df[df["model"].astype(str).apply(lambda v: bool(regex.search(v)))]


def build_paper_table(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "last":
        cols = [
            "model",
            "fraction",
            "last_rmse",
            "last_rmse_raw",
            "last_mae",
            "last_mae_raw",
            "last_s_score",
            "last_s_score_raw",
            "rul_cap",
            "last_accuracy",
            "last_f1",
            "source",
            "seed",
        ]
        rename = {
            "last_rmse": "RMSE_capped",
            "last_rmse_raw": "RMSE_raw",
            "last_mae": "MAE_capped",
            "last_mae_raw": "MAE_raw",
            "last_s_score": "S_score_capped",
            "last_s_score_raw": "S_score_raw",
            "last_accuracy": "Accuracy",
            "last_f1": "F1",
        }
    elif mode == "per":
        cols = [
            "model",
            "fraction",
            "rmse",
            "rmse_raw",
            "mae",
            "mae_raw",
            "s_score",
            "s_score_raw",
            "rul_cap",
            "accuracy",
            "f1",
            "source",
            "seed",
        ]
        rename = {
            "rmse": "RMSE_capped",
            "rmse_raw": "RMSE_raw",
            "mae": "MAE_capped",
            "mae_raw": "MAE_raw",
            "s_score": "S_score_capped",
            "s_score_raw": "S_score_raw",
            "accuracy": "Accuracy",
            "f1": "F1",
        }
    else:
        return pd.DataFrame()

    cols_present = [c for c in cols if c in df.columns]
    table = df[cols_present].copy()
    table = table.rename(columns=rename)
    return table


def run_eval_command(cmd: List[str]) -> None:
    print("Running:", " ".join(cmd), flush=True)
    completed = subprocess.run(cmd)
    if completed.returncode != 0:
        raise RuntimeError(f"Evaluation failed: {' '.join(cmd)}")


def resolve_eval_patterns(args: argparse.Namespace) -> tuple[str, str]:
    if args.pattern:
        shared_pattern = args.pattern
    else:
        shared_pattern = ""

    td_pattern = args.td_pattern or shared_pattern or f"*_td_*{args.dataset.upper()}*.pth"
    td_cls_pattern = args.td_cls_pattern or shared_pattern or "*_tdcls_*.pth"
    return td_pattern, td_cls_pattern


def run_single_merge(
    *,
    td_csv: str,
    td_cls_csv: str,
    output_csv: str,
    paper_csv: str,
    model_dir: str,
    args: argparse.Namespace,
    fractions: List[float],
    seed: Optional[int] = None,
    write_outputs: bool = True,
) -> pd.DataFrame:
    td_has_data = has_data_rows(td_csv)
    td_cls_has_data = has_data_rows(td_cls_csv)
    should_eval = not args.skip_eval and (args.run_eval or not td_has_data or not td_cls_has_data)

    if should_eval:
        root = os.path.dirname(os.path.abspath(__file__))
        td_script = args.td_eval_script
        td_cls_script = args.td_cls_eval_script
        if not os.path.isabs(td_script):
            td_script = os.path.join(root, td_script)
        if not os.path.isabs(td_cls_script):
            td_cls_script = os.path.join(root, td_cls_script)
        eval_model_dir = model_dir
        if not os.path.isabs(eval_model_dir):
            eval_model_dir = os.path.join(root, eval_model_dir)
        td_pattern, td_cls_pattern = resolve_eval_patterns(args)

        td_out_dir = os.path.dirname(td_csv)
        if td_out_dir:
            os.makedirs(td_out_dir, exist_ok=True)
        td_cls_out_dir = os.path.dirname(td_cls_csv)
        if td_cls_out_dir:
            os.makedirs(td_cls_out_dir, exist_ok=True)

        td_cmd = [
            args.python,
            td_script,
            "--dataset",
            args.dataset,
            "--model_dir",
            eval_model_dir,
            "--pattern",
            td_pattern,
            "--output_csv",
            td_csv,
        ]
        if args.fractions:
            td_cmd.extend(["--fractions", args.fractions])
        if args.data_dir:
            td_cmd.extend(["--data_dir", args.data_dir])
        if args.window_size is not None:
            td_cmd.extend(["--window_size", str(args.window_size)])
        if args.batch_size is not None:
            td_cmd.extend(["--batch_size", str(args.batch_size)])
        if args.early_rul is not None:
            td_cmd.extend(["--early_rul", str(args.early_rul)])

        td_cls_cmd = [
            args.python,
            td_cls_script,
            "--model_dir",
            eval_model_dir,
            "--pattern",
            td_cls_pattern,
            "--output_csv",
            td_cls_csv,
        ]
        if args.fractions:
            td_cls_cmd.extend(["--fractions", args.fractions])
        if args.train_path:
            td_cls_cmd.extend(["--train_path", args.train_path])
        if args.test_path:
            td_cls_cmd.extend(["--test_path", args.test_path])
        if args.window_size is not None:
            td_cls_cmd.extend(["--window_size", str(args.window_size)])
        if args.batch_size is not None:
            td_cls_cmd.extend(["--batch_size", str(args.batch_size)])
        if args.early_rul is not None:
            td_cls_cmd.extend(["--early_rul", str(args.early_rul)])
        if args.num_bins is not None:
            td_cls_cmd.extend(["--num_bins", str(args.num_bins)])
        if args.num_classes is not None:
            td_cls_cmd.extend(["--num_classes", str(args.num_classes)])

        run_td = args.run_eval or not td_has_data
        run_td_cls = args.run_eval or not td_cls_has_data

        if run_td:
            run_eval_command(td_cmd)
        if run_td_cls:
            run_eval_command(td_cls_cmd)

    frames = []
    missing = []
    if os.path.exists(td_csv):
        td_df = load_results(td_csv, "td")
        if td_df.empty:
            missing.append(f"TD results CSV is empty: {td_csv}")
        else:
            frames.append(td_df)
    else:
        missing.append(f"TD results CSV not found: {td_csv}")
    if os.path.exists(td_cls_csv):
        td_cls_df = load_results(td_cls_csv, "td_cls")
        if td_cls_df.empty:
            missing.append(f"TD+Classification results CSV is empty: {td_cls_csv}")
        else:
            frames.append(td_cls_df)
    else:
        missing.append(f"TD+Classification results CSV not found: {td_cls_csv}")

    if missing and args.require_all:
        raise FileNotFoundError(" | ".join(missing))
    if missing and not args.require_all:
        for msg in missing:
            print(f"Warning: {msg}")

    if not frames:
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True, sort=False)
    merged = filter_fraction(merged, fractions)
    merged = filter_models(merged, args.model_filter)
    if seed is not None:
        merged["seed"] = seed

    if write_outputs and output_csv:
        output_dir = os.path.dirname(output_csv)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        merged.to_csv(output_csv, index=False)
        print(f"Wrote merged results to {output_csv}")

        if args.paper_mode != "none":
            final_paper_csv = paper_csv
            if not final_paper_csv:
                base, _ = os.path.splitext(output_csv)
                final_paper_csv = f"{base}_paper_{args.paper_mode}.csv"
            paper_table = build_paper_table(merged, args.paper_mode)
            if not paper_table.empty:
                paper_table.to_csv(final_paper_csv, index=False)
                print(f"Wrote paper table to {final_paper_csv}")
            else:
                print("Paper table not generated: no matching columns.")

    return merged


def pick_best_seed_rows(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    priorities = [
        ("last_rmse", "min"),
        ("last_s_score", "min"),
        ("rmse", "min"),
        ("s_score", "min"),
        ("last_f1", "max"),
        ("last_accuracy", "max"),
        ("f1", "max"),
        ("accuracy", "max"),
    ]
    available = [p for p in priorities if p[0] in df.columns]
    if not available:
        return pd.DataFrame()

    def score_value(val: object, mode: str) -> float:
        try:
            num = float(val)
        except (TypeError, ValueError):
            return float("inf")
        if np.isnan(num):
            return float("inf")
        return num if mode == "min" else -num

    rows = []
    for _, group in df.groupby(group_cols, dropna=False):
        if "seed" not in group.columns or group["seed"].isna().all():
            rows.append(group.copy())
            continue

        selection_group = group
        if "fraction" in group.columns:
            frac_vals = pd.to_numeric(group["fraction"], errors="coerce")
            full_mask = np.isclose(frac_vals, 1.0)
            if full_mask.any():
                selection_group = group.loc[full_mask]

        best_idx = None
        best_key = None
        for idx, row in selection_group.iterrows():
            key = tuple(score_value(row.get(metric), mode) for metric, mode in available)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        if best_idx is None:
            continue

        best_seed = selection_group.loc[best_idx, "seed"]
        seed_rows = group[group["seed"] == best_seed].copy()
        seed_rows["selected_seed"] = best_seed
        rows.append(seed_rows)

    if not rows:
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True, sort=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge TD and TD+Classification evaluation CSVs into a single table."
    )
    parser.add_argument(
        "--td_csv",
        type=str,
        default=os.path.join("results", "td_full_suite_fd003.csv"),
        help="CSV from TD/evaluate_full_suite.py",
    )
    parser.add_argument(
        "--td_cls_csv",
        type=str,
        default=os.path.join("results", "tdc_full_suite_fd003.csv"),
        help="CSV from TD and Classification/evaluate_full_suite.py",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="results/merged_eval_results.csv",
        help="Output CSV for merged results (long form).",
    )
    parser.add_argument(
        "--paper_csv",
        type=str,
        default="",
        help="Optional output CSV for paper table.",
    )
    parser.add_argument(
        "--paper_mode",
        type=str,
        choices=["last", "per", "none"],
        default="last",
        help="Choose last-window or per-timestep metrics for paper table.",
    )
    parser.add_argument(
        "--fractions",
        type=str,
        default="",
        help="Comma-separated list of fractions to keep (e.g., 0.1,0.25,0.5,0.75,1.0).",
    )
    parser.add_argument(
        "--model_filter",
        type=str,
        default="",
        help="Regex filter for model names (optional).",
    )
    parser.add_argument(
        "--require_all",
        action="store_true",
        help="Fail if any expected CSV is missing.",
    )
    parser.add_argument(
        "--run_eval",
        action="store_true",
        help="Force running evaluation scripts before merging results.",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        help="Skip running evaluation scripts even if CSVs are missing.",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python executable to use for evaluation.",
    )
    parser.add_argument(
        "--td_eval_script",
        type=str,
        default=os.path.join("TD", "evaluate_full_suite.py"),
        help="Path to TD evaluation script.",
    )
    parser.add_argument(
        "--td_cls_eval_script",
        type=str,
        default=os.path.join("TD and Classification", "evaluate_full_suite.py"),
        help="Path to TD+Classification evaluation script.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="FD003",
        choices=["FD001", "FD002", "FD003", "FD004"],
        help="Dataset ID for TD evaluation.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="",
        help="CMAPSS data directory for TD evaluation (optional).",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="saved_models",
        help="Model directory to scan for evaluation.",
    )
    parser.add_argument(
        "--model_root",
        type=str,
        default="saved_models",
        help="Root directory containing per-seed model subfolders.",
    )
    parser.add_argument(
        "--results_root",
        type=str,
        default="results",
        help="Root directory for per-seed evaluation outputs.",
    )
    parser.add_argument(
        "--seed_subdir",
        type=str,
        default="seed_{seed}",
        help="Subdirectory pattern for each seed under model/results roots.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="83,97,121,145,169",
        help="Comma-separated list of seeds to evaluate across per-seed folders.",
    )
    parser.add_argument(
        "--best_results_dir",
        type=str,
        default="",
        help="Directory for best-across-seeds summary outputs.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="",
        help="Legacy shared glob pattern for both evaluators. Overrides default TD/TDC routing.",
    )
    parser.add_argument(
        "--td_pattern",
        type=str,
        default="",
        help="Glob pattern for TD-only checkpoints. Default: *_td_*<dataset>*.pth.",
    )
    parser.add_argument(
        "--td_cls_pattern",
        type=str,
        default="",
        help="Glob pattern for TD+Classification checkpoints. Default: *_tdcls_*.pth.",
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=None,
        help="Window size override for evaluation (optional).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size override for evaluation (optional).",
    )
    parser.add_argument(
        "--early_rul",
        type=int,
        default=None,
        help="RUL cap override for evaluation (optional).",
    )
    parser.add_argument(
        "--rul_cap",
        type=int,
        default=None,
        help="Alias for --early_rul; use the benchmark Rmax cap for evaluation.",
    )
    parser.add_argument(
        "--train_path",
        type=str,
        default="",
        help="Train CSV path for TD+Classification evaluation (optional).",
    )
    parser.add_argument(
        "--test_path",
        type=str,
        default="",
        help="Test CSV path for TD+Classification evaluation (optional).",
    )
    parser.add_argument(
        "--num_bins",
        type=int,
        default=None,
        help="ECE bins for TD+Classification evaluation (optional).",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=None,
        help="Override number of classes for TD+Classification evaluation.",
    )

    args = parser.parse_args()
    if args.rul_cap is not None:
        args.early_rul = args.rul_cap

    fractions = parse_list(args.fractions)
    seed_list = parse_int_list(args.seeds)

    if seed_list:
        dataset_tag = args.dataset.lower()
        all_frames: List[pd.DataFrame] = []
        for seed in seed_list:
            seed_tag = args.seed_subdir.format(seed=seed)
            seed_model_dir = os.path.join(args.model_root, seed_tag)
            seed_results_dir = os.path.join(args.results_root, seed_tag)
            td_csv = os.path.join(seed_results_dir, f"td_full_suite_{dataset_tag}.csv")
            td_cls_csv = os.path.join(seed_results_dir, f"tdc_full_suite_{dataset_tag}.csv")
            output_csv = os.path.join(seed_results_dir, "merged_eval_results.csv")

            merged = run_single_merge(
                td_csv=td_csv,
                td_cls_csv=td_cls_csv,
                output_csv=output_csv,
                paper_csv="",
                model_dir=seed_model_dir,
                args=args,
                fractions=fractions,
                seed=seed,
                write_outputs=True,
            )
            if not merged.empty:
                all_frames.append(merged)

        if not all_frames:
            raise FileNotFoundError(
                "No results rows available. Run evaluation or provide CSVs with data."
            )

        combined = pd.concat(all_frames, ignore_index=True, sort=False)
        output_dir = os.path.dirname(args.output_csv)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        combined.to_csv(args.output_csv, index=False)
        print(f"Wrote merged results to {args.output_csv}")

        if seed_list:
            best_dir = args.best_results_dir
            if not best_dir:
                best_dir = os.path.join(args.results_root, "best_results")
            os.makedirs(best_dir, exist_ok=True)
            if "model" in combined.columns:
                combined["model_base"] = combined["model"].apply(strip_seed_suffix)
            group_cols = [col for col in ["model_base", "source"] if col in combined.columns]
            if group_cols:
                best_rows = pick_best_seed_rows(combined, group_cols)
                best_path = os.path.join(best_dir, "best_across_seeds.csv")
                best_rows.to_csv(best_path, index=False)
                print(f"Wrote best-across-seeds rows to {best_path}")

        if args.paper_mode != "none":
            paper_csv = args.paper_csv
            if not paper_csv:
                base, _ = os.path.splitext(args.output_csv)
                paper_csv = f"{base}_paper_{args.paper_mode}.csv"
            paper_table = build_paper_table(combined, args.paper_mode)
            if not paper_table.empty:
                paper_table.to_csv(paper_csv, index=False)
                print(f"Wrote paper table to {paper_csv}")
            else:
                print("Paper table not generated: no matching columns.")
        return

    merged = run_single_merge(
        td_csv=args.td_csv,
        td_cls_csv=args.td_cls_csv,
        output_csv=args.output_csv,
        paper_csv=args.paper_csv,
        model_dir=args.model_dir,
        args=args,
        fractions=fractions,
        seed=None,
        write_outputs=True,
    )

    if merged.empty:
        raise FileNotFoundError(
            "No results rows available. Run evaluation or provide CSVs with data."
        )


if __name__ == "__main__":
    main()
