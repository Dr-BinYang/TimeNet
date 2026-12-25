from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_THEMES = {
    "config.json": "config",
    "history.csv": "logs",
    "best.pt": "weights",
    "last.pt": "weights",
    "metrics.json": "metrics",
    "predictions.npz": "predictions",
    "loss.png": "figures",
    "forecast.png": "figures",
}


def dataset_key(dataset):
    name = dataset.casefold()
    if name == "exchange":
        name = "exchange_rate"
    return name


def output_directory(root, dataset, mode):
    if not dataset:
        raise ValueError("The dataset name cannot be empty.")
    # Keep distinct dataset names from resolving to the same output folder.
    label = "".join(char if char.isalnum() or char in "_-" else f"~{ord(char):x}~" for char in dataset)
    if Path(label).is_reserved():
        label = f"~{label}"
    return Path(root) / label / mode


def artifact_directory(output_dir, theme, pred_len):
    return output_dir / theme / f"pred_{pred_len}"


def artifact_path(output_dir, name, pred_len=None):
    if pred_len is None:
        return output_dir / name
    return artifact_directory(output_dir, ARTIFACT_THEMES[name], pred_len) / name
