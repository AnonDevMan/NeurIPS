import argparse
import datetime
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import List


SUCCESS_MARKERS = (
    "--- Overall Results",
    "training completed",
    "completed with config",
)

FAILURE_MARKERS = (
    "Traceback (most recent call last):",
    "RuntimeError:",
    "ValueError:",
    "KeyboardInterrupt",
)


@dataclass
class RunConfig:
    name: str
    script: str
    args: List[str]


def write_params(path: str, cmd: List[str], cwd: str) -> None:
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"timestamp: {timestamp}\n")
        f.write(f"cwd: {cwd}\n")
        f.write("command:\n")
        f.write(" ".join(cmd) + "\n")


def parse_seeds(values: str) -> List[int]:
    if not values:
        return []
    seeds = []
    for part in values.split(","):
        part = part.strip()
        if not part:
            continue
        seeds.append(int(part))
    return seeds


def ensure_cmapss_data_dir(root: str) -> None:
    expected_dir = os.path.join(root, "CMAPSSData")
    fallback_dir = os.path.join(root, "Data", "CMAPSSData")

    if os.path.isdir(expected_dir):
        return

    if os.path.lexists(expected_dir):
        raise RuntimeError(f"Path exists but is not a directory: {expected_dir}")

    if not os.path.isdir(fallback_dir):
        return

    try:
        os.symlink(fallback_dir, expected_dir, target_is_directory=True)
        print(f"[INFO] Linked CMAPSSData -> {fallback_dir}")
        return
    except OSError:
        pass

    print(f"[INFO] Copying CMAPSSData from {fallback_dir} to {expected_dir}")
    shutil.copytree(fallback_dir, expected_dir)


def is_successful_log(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except OSError:
        return False

    if any(marker in text for marker in FAILURE_MARKERS):
        return False

    text_lower = text.lower()
    return any(marker.lower() in text_lower for marker in SUCCESS_MARKERS)


def find_successful_run_log(log_dir: str, name: str) -> str:
    if not os.path.isdir(log_dir):
        return ""

    suffix = f"_{name}.log"
    candidates = [
        os.path.join(log_dir, filename)
        for filename in os.listdir(log_dir)
        if filename.endswith(suffix)
    ]
    candidates.sort(key=os.path.getmtime, reverse=True)

    for path in candidates:
        if is_successful_log(path):
            return path
    return ""


def run_command(
    name: str,
    cmd: List[str],
    cwd: str,
    log_dir: str,
    dry_run: bool,
    resume: bool,
) -> None:
    os.makedirs(log_dir, exist_ok=True)

    if resume:
        completed_log = find_successful_run_log(log_dir, name)
        if completed_log:
            print(f"[SKIP] {name}")
            print(f"Completed log found: {completed_log}")
            return

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    params_path = os.path.join(log_dir, f"{run_id}_{name}_params.txt")
    log_path = os.path.join(log_dir, f"{run_id}_{name}.log")

    write_params(params_path, cmd, cwd)
    print(f"[RUN] {name}")
    print(" ".join(cmd))

    if dry_run:
        return

    with open(log_path, "w", encoding="utf-8") as log_file:
        env = os.environ.copy()
        env["RUN_LOG_PATH"] = log_path
        env["RUN_PARAMS_PATH"] = params_path
        env["RUN_NAME"] = name
        completed = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        return_code = completed.returncode
    if return_code != 0:
        raise RuntimeError(f"Run failed ({name}). See log: {log_path}")


def build_runs(
    include_full: bool,
    include_partial: bool,
    seed: int,
    model_dir: str,
    rul_cap: int,
) -> List[RunConfig]:
    runs: List[RunConfig] = []
    seed_str = str(seed)
    name_suffix = f"_s{seed}"

    if include_full:
        # RUL-only (TD folder)
        runs.extend(
            [
                RunConfig(
                    name=f"td_mc_fd004_full{name_suffix}",
                    script=os.path.join("TD", "mc_algorithm.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--lr",
                        "0.001",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                        "--num_experiments",
                        "1",
                        "--window_length",
                        "30",
                    ],
                ),
                RunConfig(
                    name=f"td_td0_fd004_full{name_suffix}",
                    script=os.path.join("TD", "td_algorithm_zero.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--window_size",
                        "30",
                        "--gamma",
                        "0.995",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--use_piecewise",
                        "true",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                        "--engine_wise_split",
                        "true",
                    ],
                ),
                RunConfig(
                    name=f"td_tdn_fd004_full{name_suffix}",
                    script=os.path.join("TD", "tdn_algorithm.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--gamma",
                        "0.995",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                        "--engine_wise_split",
                        "true",
                    ],
                ),
                RunConfig(
                    name=f"td_tdn_weighted_03_fd004_full{name_suffix}",
                    script=os.path.join("TD", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.3",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                        "--engine_wise_split",
                        "true",
                    ],
                ),
                RunConfig(
                    name=f"td_tdn_weighted_08_fd004_full{name_suffix}",
                    script=os.path.join("TD", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.8",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                        "--engine_wise_split",
                        "true",
                    ],
                ),
            ]
        )

        # Joint (TD and Classification)
        runs.extend(
            [
                RunConfig(
                    name=f"tdc_mc_fd004_full{name_suffix}",
                    script=os.path.join("TD and Classification", "mc_algorithm - full labels.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--window_size",
                        "30",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--use_piecewise",
                        "--lambda_rul",
                        "1",
                        "--lambda_class",
                        "5000",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_td0_fd004_full{name_suffix}",
                    script=os.path.join("TD and Classification", "td_algorithm_zero.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--use_piecewise",
                        "true",
                        "--lambda_rul",
                        "1",
                        "--lambda_class",
                        "5000",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                        "--engine_wise_split",
                        "true",
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_fd004_full{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_algorithm.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1",
                        "--lambda_class",
                        "5000",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                        "--engine_wise_split",
                        "true",
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_03_fd004_full{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.3",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "mse",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_08_fd004_full{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.8",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "mse",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_03_ce_fd004_full{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.3",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "ce",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_05_fd004_full{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.5",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "mse",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_05_ce_fd004_full{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.5",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "ce",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_08_ce_fd004_full{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.8",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "ce",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "1.0",
                        "--partial_traj_ratio",
                        "0.0",
                        "--seed",
                        seed_str,
                    ],
                ),
            ]
        )

    if include_partial:
        runs.extend(
            [
                RunConfig(
                    name=f"tdc_mc_fd004_partial{name_suffix}",
                    script=os.path.join("TD and Classification", "mc_algorithm - full labels.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--window_size",
                        "30",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--use_piecewise",
                        "--lambda_rul",
                        "1",
                        "--lambda_class",
                        "5000",
                        "--full_traj_percentage",
                        "0.5",
                        "--partial_traj_ratio",
                        "0.8",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_td0_fd004_partial{name_suffix}",
                    script=os.path.join("TD and Classification", "td_algorithm_zero.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--use_piecewise",
                        "true",
                        "--lambda_rul",
                        "1",
                        "--lambda_class",
                        "5000",
                        "--full_traj_percentage",
                        "0.5",
                        "--partial_traj_ratio",
                        "0.8",
                        "--seed",
                        seed_str,
                        "--engine_wise_split",
                        "true",
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_fd004_partial{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_algorithm.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1",
                        "--lambda_class",
                        "5000",
                        "--full_traj_percentage",
                        "0.5",
                        "--partial_traj_ratio",
                        "0.8",
                        "--seed",
                        seed_str,
                        "--engine_wise_split",
                        "true",
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_08_fd004_partial{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.8",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "mse",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "0.5",
                        "--partial_traj_ratio",
                        "0.8",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_03_fd004_partial{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.3",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "mse",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "0.5",
                        "--partial_traj_ratio",
                        "0.8",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_03_ce_fd004_partial{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.3",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "ce",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "0.5",
                        "--partial_traj_ratio",
                        "0.8",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_05_fd004_partial{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.5",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "mse",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "0.5",
                        "--partial_traj_ratio",
                        "0.8",
                        "--seed",
                        seed_str,
                    ],
                ),
                RunConfig(
                    name=f"tdc_tdn_weighted_08_ce_fd004_partial{name_suffix}",
                    script=os.path.join("TD and Classification", "tdn_weighted.py"),
                    args=[
                        "--dataset",
                        "FD004",
                        "--train_path",
                        "./Data/FD004-train_with_FMlabel.csv",
                        "--test_path",
                        "./Data/FD004-test_with_FMlabel.csv",
                        "--n_steps",
                        "4",
                        "--window_size",
                        "30",
                        "--stride",
                        "1",
                        "--gamma",
                        "0.995",
                        "--true_rul_weight",
                        "0.8",
                        "--true_class_weight",
                        "0.3",
                        "--class_mc_loss",
                        "ce",
                        "--epochs",
                        "20",
                        "--batch_size",
                        "64",
                        "--learning_rate",
                        "0.001",
                        "--lambda_rul",
                        "1.0",
                        "--lambda_class",
                        "5000.0",
                        "--full_traj_percentage",
                        "0.5",
                        "--partial_traj_ratio",
                        "0.8",
                        "--seed",
                        seed_str,
                    ],
                ),
            ]
        )

    for run in runs:
        if "--rul_cap" not in run.args:
            run.args.extend(["--rul_cap", str(rul_cap)])
        if "--model_dir" not in run.args:
            run.args.extend(["--model_dir", model_dir])

    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FD004 batch training and evaluation.")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without executing.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip runs that already have a successful log in the seed log directory.",
    )
    parser.add_argument("--skip_train", action="store_true", help="Skip training runs.")
    parser.add_argument(
        "--include_full",
        action="store_true",
        help="Include full-trajectory runs (default: True).",
    )
    parser.add_argument(
        "--include_partial",
        action="store_true",
        help="Include partial-trajectory runs (default: True).",
    )
    parser.add_argument(
        "--log_root",
        type=str,
        default=os.path.join("results FD004", "run_logs_fd004"),
        help="Root directory for per-seed run logs and parameter files.",
    )
    parser.add_argument(
        "--model_root",
        type=str,
        default="saved_models FD004",
        help="Root directory for per-seed saved model outputs.",
    )
    parser.add_argument(
        "--rul_cap",
        type=int,
        default=130,
        help="Benchmark RUL cap/Rmax passed to each FD004 run.",
    )
    parser.add_argument(
        "--seed_subdir",
        type=str,
        default="seed_{seed}",
        help="Subdirectory pattern for each seed under model/log roots.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="83,97,121,145,169",
        help="Comma-separated list of random seeds to run.",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python executable to use.",
    )

    args = parser.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    log_root = args.log_root if os.path.isabs(args.log_root) else os.path.join(root, args.log_root)
    model_root = args.model_root if os.path.isabs(args.model_root) else os.path.join(root, args.model_root)

    include_full = True if not (args.include_full or args.include_partial) else args.include_full
    include_partial = True if not (args.include_full or args.include_partial) else args.include_partial

    seeds = parse_seeds(args.seeds)
    if not seeds:
        seeds = [83]

    if not args.skip_train:
        ensure_cmapss_data_dir(root)
        for seed in seeds:
            seed_tag = args.seed_subdir.format(seed=seed)
            model_dir = os.path.join(model_root, seed_tag)
            log_dir = os.path.join(log_root, seed_tag)
            runs = build_runs(
                include_full=include_full,
                include_partial=include_partial,
                seed=seed,
                model_dir=model_dir,
                rul_cap=args.rul_cap,
            )
            for run in runs:
                cmd = [args.python, run.script] + run.args
                run_command(run.name, cmd, root, log_dir, args.dry_run, args.resume)


if __name__ == "__main__":
    main()
