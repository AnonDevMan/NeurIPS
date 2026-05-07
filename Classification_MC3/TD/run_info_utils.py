import datetime
import os
import sys
from typing import Dict, Iterable, Optional


def append_run_info(
    info_path: str,
    args: Optional[object] = None,
    metrics: Optional[Dict[str, object]] = None,
    extra_lines: Optional[Iterable[str]] = None,
) -> None:
    os.makedirs(os.path.dirname(info_path) or ".", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_name = os.environ.get("RUN_NAME")
    params_path = os.environ.get("RUN_PARAMS_PATH")
    log_path = os.environ.get("RUN_LOG_PATH")

    with open(info_path, "a", encoding="utf-8") as f:
        f.write("\n=== run_summary ===\n")
        f.write(f"timestamp: {timestamp}\n")
        f.write(f"cwd: {os.getcwd()}\n")
        f.write(f"script: {os.path.basename(sys.argv[0])}\n")
        f.write(f"python: {sys.executable}\n")
        if run_name:
            f.write(f"run_name: {run_name}\n")
        if params_path:
            f.write(f"params_path: {params_path}\n")
        if args is not None:
            f.write("args:\n")
            for key, value in sorted(vars(args).items()):
                f.write(f"  {key}: {value}\n")
            true_rul_weight = getattr(args, "true_rul_weight", "N/A")
            true_class_weight = getattr(args, "true_class_weight", "N/A")
            f.write("true_weights:\n")
            f.write(f"  true_rul_weight: {true_rul_weight}\n")
            f.write(f"  true_class_weight: {true_class_weight}\n")
        if metrics:
            f.write("metrics:\n")
            for key, value in sorted(metrics.items()):
                f.write(f"  {key}: {value}\n")
        if extra_lines:
            f.write("extra:\n")
            for line in extra_lines:
                f.write(f"  {line}\n")
        if log_path:
            f.write(f"run_log_path: {log_path}\n")
            if os.path.exists(log_path):
                f.write("---- run_log_start ----\n")
                with open(log_path, "r", encoding="utf-8", errors="backslashreplace") as log_f:
                    for line in log_f:
                        f.write(line)
                f.write("\n---- run_log_end ----\n")
            else:
                f.write("run_log_missing: true\n")
