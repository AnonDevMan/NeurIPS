from pathlib import Path


def _candidate_dirs():
    script_dir = Path(__file__).resolve().parent
    roots = [
        script_dir.parent,
        Path.cwd(),
        Path.cwd().resolve(),
    ]

    seen = set()
    for root in roots:
        for candidate in (root / "Data" / "CMAPSSData", root / "CMAPSSData"):
            normalized = candidate.resolve(strict=False)
            if normalized in seen:
                continue
            seen.add(normalized)
            yield normalized


def get_cmapss_data_dir(dataset_id=None) -> str:
    required_files = None
    if dataset_id is not None:
        required_files = (
            f"train_{dataset_id}.txt",
            f"test_{dataset_id}.txt",
            f"RUL_{dataset_id}.txt",
        )

    searched = []
    for candidate in _candidate_dirs():
        searched.append(str(candidate))
        if not candidate.is_dir():
            continue
        if required_files is None or all((candidate / name).is_file() for name in required_files):
            return str(candidate)

    if dataset_id is None:
        raise FileNotFoundError(
            "Could not find a CMAPSS data directory. Checked: "
            + ", ".join(searched)
        )

    raise FileNotFoundError(
        f"Could not find CMAPSS files for {dataset_id}. Checked: " + ", ".join(searched)
    )


def get_cmapss_paths(dataset_id: str):
    data_dir = Path(get_cmapss_data_dir(dataset_id))
    return (
        str(data_dir / f"train_{dataset_id}.txt"),
        str(data_dir / f"test_{dataset_id}.txt"),
        str(data_dir / f"RUL_{dataset_id}.txt"),
    )
