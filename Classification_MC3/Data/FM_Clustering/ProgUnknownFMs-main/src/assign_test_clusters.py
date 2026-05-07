import argparse
from pathlib import Path

import pandas as pd
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.utils import to_time_series_dataset


def _ensure_expected_columns(df_2d: pd.DataFrame, orig_df: pd.DataFrame, split: str) -> pd.DataFrame:
    if "y1" not in df_2d.columns or "y2" not in df_2d.columns:
        if "x1" in df_2d.columns and "x2" in df_2d.columns:
            df_2d = df_2d.rename(columns={"x1": "y1", "x2": "y2"})
        else:
            raise ValueError(f"{split} 2D file must contain y1/y2 or x1/x2 columns.")

    if "id" not in df_2d.columns or "cycle" not in df_2d.columns:
        if len(df_2d) != len(orig_df):
            raise ValueError(
                f"Cannot backfill id/cycle for {split}: row count mismatch "
                f"({len(df_2d)} != {len(orig_df)})."
            )
        df_2d = df_2d.copy()
        df_2d["id"] = orig_df["id"].values
        df_2d["cycle"] = orig_df["cycle"].values

    return df_2d


def assign_test_clusters(ds_name: str, save_dir: Path, n_clusters: int) -> tuple[Path, Path]:
    train_2d_path = save_dir / f"{ds_name}-2d-train.csv"
    test_2d_path = save_dir / f"{ds_name}-2d-test.csv"
    train_orig_path = save_dir / f"{ds_name}-train.csv"
    test_orig_path = save_dir / f"{ds_name}-test.csv"

    train_2d = pd.read_csv(train_2d_path)
    test_2d = pd.read_csv(test_2d_path)
    train_orig = pd.read_csv(train_orig_path)
    test_orig = pd.read_csv(test_orig_path)

    train_2d = _ensure_expected_columns(train_2d, train_orig, "train")
    test_2d = _ensure_expected_columns(test_2d, test_orig, "test")

    train_trajectories = []
    for _, unit_df in train_2d.groupby("id", sort=False):
        train_trajectories.append(unit_df[["y1", "y2"]].values)
    train_trajectories = to_time_series_dataset(train_trajectories)

    scaler = TimeSeriesScalerMeanVariance()
    train_scaled = scaler.fit_transform(train_trajectories)

    model = TimeSeriesKMeans(
        n_clusters=n_clusters, metric="dtw", max_iter=100, n_init=5, random_state=42
    )
    model.fit(train_scaled)

    id_to_label = {}
    for unit_id, unit_df in test_2d.groupby("id", sort=False):
        test_traj = to_time_series_dataset([unit_df[["y1", "y2"]].values])
        id_to_label[unit_id] = int(model.predict(test_traj)[0])

    test_2d = test_2d.copy()
    test_2d["fm_label"] = test_2d["id"].map(id_to_label).astype(int)

    out_2d_path = save_dir / f"{ds_name}-2d-test_with_FMlabel.csv"
    test_2d.to_csv(out_2d_path, index=False)

    merged = pd.merge(
        test_orig, test_2d[["id", "cycle", "fm_label"]], on=["id", "cycle"], how="left"
    )
    out_test_path = save_dir / f"{ds_name}-test_with_FMlabel.csv"
    merged.to_csv(out_test_path, index=False)

    return out_2d_path, out_test_path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(description="Assign FM labels to test units using DTW k-means.")
    parser.add_argument("--ds-name", default="FD003", help="Dataset name, e.g. FD004")
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Directory containing <ds>-train/test and <ds>-2d-train/test CSV files",
    )
    parser.add_argument("--n-clusters", type=int, default=2, help="Number of DTW k-means clusters")
    args = parser.parse_args()

    save_dir = (
        Path(args.save_dir)
        if args.save_dir
        else repo_root / "result" / "figures-0722-supervised-False-align-False-linear" / args.ds_name
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    out_2d_path, out_test_path = assign_test_clusters(
        ds_name=args.ds_name, save_dir=save_dir, n_clusters=args.n_clusters
    )
    print(f"Saved: {out_2d_path}")
    print(f"Saved: {out_test_path}")


if __name__ == "__main__":
    main()
