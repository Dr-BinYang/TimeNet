from fractions import Fraction
from math import isclose
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from utils.artifacts import PROJECT_ROOT, dataset_key

DEFAULT_BATCH_SIZE = 16


class DatasetSpec(NamedTuple):

    path: str
    freq: str
    split: str = "standard"
    batch_size: int = DEFAULT_BATCH_SIZE


DATASETS = {
    "etth1": DatasetSpec("ETT-small/ETTh1.csv", "h", "ett_hour"),
    "etth2": DatasetSpec("ETT-small/ETTh2.csv", "h", "ett_hour"),
    "ettm1": DatasetSpec("ETT-small/ETTm1.csv", "15min", "ett_minute"),
    "ettm2": DatasetSpec("ETT-small/ETTm2.csv", "15min", "ett_minute"),
    "electricity": DatasetSpec("electricity/electricity.csv", "h"),
    "exchange_rate": DatasetSpec("exchange_rate/exchange_rate.csv", "D"),
    "illness": DatasetSpec("illness/national_illness.csv", "7D"),
    "traffic": DatasetSpec("traffic/traffic.csv", "h", batch_size=4),
    "weather": DatasetSpec("weather/weather.csv", "10min"),
    "solar": DatasetSpec("solar/solar_AL.txt", "10min"),
    "pems03": DatasetSpec("PEMS/PEMS03.npz", "5min", "pems"),
    "pems04": DatasetSpec("PEMS/PEMS04.npz", "5min", "pems"),
    "pems07": DatasetSpec("PEMS/PEMS07.npz", "5min", "pems", batch_size=4),
    "pems08": DatasetSpec("PEMS/PEMS08.npz", "5min", "pems"),
}


def dataset_spec(dataset):
    return DATASETS.get(dataset_key(dataset))


def resolve_data_path(dataset, data_path):
    if dataset.casefold() == "m4":
        raise ValueError("M4 has separate univariate series and requires its own forecasting protocol.")
    if data_path is not None:
        return Path(data_path)
    spec = dataset_spec(dataset)
    if spec is None:
        available = ", ".join(DATASETS)
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from {available}, or supply --data_path.")
    return PROJECT_ROOT / "Datasets" / spec.path


def load_csv(dataset, data_path, time_col, freq):
    path = resolve_data_path(dataset, data_path)
    if freq is None:
        spec = dataset_spec(dataset)
        freq = spec.freq if spec is not None else "h"
    frame = pd.read_csv(path)
    if time_col not in frame or len(frame.columns) < 2 or frame.empty:
        raise ValueError("CSV must contain rows, a time column and at least one numeric variable.")

    # ETT timestamps appear in more than one format.
    timestamps = pd.DatetimeIndex(pd.to_datetime(frame.pop(time_col), format="mixed", errors="raise"))
    expected = pd.date_range(start=timestamps[0], periods=len(timestamps), freq=freq)
    # Keep duplicate timestamps and gaps in the published Weather row order.
    if dataset.casefold() == "weather" and len(timestamps) > 1:
        interval = expected[1] - expected[0]
        increments = timestamps[1:] - timestamps[:-1]
        if (timestamps.hasnans or not timestamps.is_monotonic_increasing
                or (increments % interval != pd.Timedelta(0)).any() or not (increments == interval).any()):
            raise ValueError("Weather timestamps must be ordered and aligned with freq.")
    elif not timestamps.equals(expected):
        raise ValueError("Timestamps must be ordered, unique and regularly sampled at freq.")
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("CSV variables must contain only finite numeric values.")
    return values, timestamps, frame.columns.tolist()


def load_dataset(dataset, data_path, time_col, freq):
    """Return values [rows, F], optional timestamps, and variable names."""
    path = resolve_data_path(dataset, data_path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_csv(dataset, path, time_col, freq)
    if suffix == ".txt":
        values = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            # The first PEMS channel is traffic flow.
            values = archive["data"][:, :, 0]
    else:
        raise ValueError(f"Unsupported dataset file {path}. Use CSV, numeric TXT or PEMS NPZ.")
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"{path} must contain nonempty, finite numeric data.")
    columns = [str(index) for index in range(values.shape[1])]
    return values, None, columns


def retained_row_count(num_rows, data_ratio):
    if not 0 < data_ratio <= 1:
        raise ValueError("--data_ratio must be greater than 0 and at most 1.")
    retained = int(num_rows * Fraction(str(data_ratio)))
    if retained == 0:
        raise ValueError("--data_ratio retained no rows. Choose a larger ratio.")
    return retained


def split_boundaries(dataset, split_points, num_rows, *, split_ratios=None, subset=False):
    """Return the exclusive label boundaries for train, validation, and test."""
    if split_ratios is not None:
        if split_points is not None:
            raise ValueError("Use either --split_points or --split_ratios.")
        if (len(split_ratios) != 3 or not all(0 < ratio < 1 for ratio in split_ratios)
                or not isclose(sum(split_ratios), 1.0, rel_tol=0.0, abs_tol=1e-9)):
            raise ValueError("--split_ratios requires positive train, validation and test ratios that sum to 1.")
        train_ratio, _, test_ratio = split_ratios
        # Validation takes the remainder after rounding train and test.
        train_end = int(num_rows * Fraction(str(train_ratio)))
        test_rows = int(num_rows * Fraction(str(test_ratio)))
        split_points = (train_end, num_rows - test_rows, num_rows)
    elif split_points is None:
        spec = dataset_spec(dataset)
        if spec is None:
            raise ValueError("Supply --split_points or --split_ratios for an external dataset.")
        if spec.split == "ett_hour" and not subset:
            split_points = (8640, 11520, 14400)
        elif spec.split == "ett_minute" and not subset:
            split_points = (34560, 46080, 57600)
        elif spec.split in ("pems", "ett_hour", "ett_minute"):
            # For cropped ETT data, keep the benchmark's 60/20/20 split.
            split_points = (num_rows * 3 // 5, num_rows * 4 // 5, num_rows)
        else:
            split_points = (num_rows * 7 // 10, num_rows - num_rows // 5, num_rows)
    train_end, val_end, test_end = split_points
    if not 0 < train_end < val_end < test_end <= num_rows:
        raise ValueError(f"Split ends {split_points} must be strictly increasing within the {num_rows} retained rows.")
    return train_end, val_end, test_end


def standardize(values, train_end, statistics=None):
    """Apply training-set statistics or reuse those saved with a checkpoint."""
    if statistics is None:
        train = values[:train_end]
        mean = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale == 0] = 1.0
        statistics = {"mean": mean.tolist(), "scale": scale.tolist()}
    # Scale in place to avoid a second full-size float64 array.
    centered = np.subtract(values, statistics["mean"], dtype=np.float64)
    centered /= statistics["scale"]
    normalized = centered.astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Standardized values must be finite in float32.")
    return torch.from_numpy(normalized), statistics


class ForecastWindows(Dataset):
    """Build stride-one windows whose labels stay inside the split."""

    def __init__(self, values, label_start, label_end, seq_len, pred_len):
        self.values = values
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.first_origin = max(seq_len, label_start)
        self.last_origin = label_end - pred_len
        if self.last_origin < self.first_origin:
            raise ValueError(
                f"Selected split [{label_start}, {label_end}) is too short for "
                f"seq_len={seq_len}, pred_len={pred_len}. Increase the retained rows or adjust the split."
            )

    def __len__(self):
        return self.last_origin - self.first_origin + 1

    def __getitem__(self, index):
        """Return history [L, F], targets [T, F], and the first target row."""
        origin = self.first_origin + index
        history = self.values[origin - self.seq_len:origin]
        future = self.values[origin:origin + self.pred_len]
        return history, future, origin


class PreparedData(NamedTuple):

    config: dict
    path: Path
    timestamps: Optional[pd.DatetimeIndex]
    input_columns: list
    target_index: slice
    target_columns: list
    statistics: dict
    train_loader: Optional[DataLoader]
    train_eval_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader


def prepare_data(args, device, checkpoint=None):
    if checkpoint is None:
        config = {"dataset": args.dataset, "data_path": None,
                  "time_col": args.time_col, "freq": args.freq,
                  "data_ratio": args.data_ratio, "split_ratios": args.split_ratios,
                  "split_points": args.split_points, "target": args.target}
        seq_len, pred_len = args.seq_len, args.pred_len
    else:
        config = checkpoint["data"].copy()
        seq_len = checkpoint["model"]["seq_len"]
        pred_len = checkpoint["model"]["pred_len"]
    if args.data_path is not None:
        config["data_path"] = str(Path(args.data_path).resolve())

    dataset = config["dataset"]
    spec = dataset_spec(dataset)
    path = resolve_data_path(dataset, config["data_path"])
    if config["freq"] is None:
        config["freq"] = spec.freq if spec is not None else "h"
    values, timestamps, input_columns = load_dataset(dataset, path, config["time_col"], config["freq"])
    total_rows = len(values)
    if checkpoint is None:
        selected_rows = retained_row_count(total_rows, config["data_ratio"])
        boundaries = split_boundaries(dataset, config["split_points"], selected_rows,
                                      split_ratios=config["split_ratios"], subset=selected_rows < total_rows)
        statistics = None
    else:
        selected_rows = config.get("selected_rows", total_rows)
        if selected_rows > total_rows:
            raise ValueError(f"Checkpoint requires {selected_rows} rows, but the file contains {total_rows}.")
        boundaries = split_boundaries(dataset, config["split_points"], selected_rows)
        if input_columns != checkpoint["input_columns"]:
            raise ValueError("Input column names and order must match the checkpoint.")
        statistics = checkpoint["statistics"]
    config["selected_rows"] = selected_rows
    config["total_rows"] = total_rows
    config["split_points"] = list(boundaries)
    if timestamps is not None:
        timestamps = timestamps[:selected_rows]

    target = config["target"]
    if target is None:
        target_index = slice(None)
        target_columns = input_columns
    else:
        if target not in input_columns:
            raise ValueError(f"Target column {target!r} is missing.")
        index = input_columns.index(target)
        target_index = slice(index, index + 1)
        target_columns = [target]

    train_end, val_end, test_end = boundaries
    normalized, statistics = standardize(values[:selected_rows], train_end, statistics)
    del values
    # PEMS windows stay inside each split, including their history.
    history_offset = seq_len if spec is not None and spec.split == "pems" else 0
    train_windows = ForecastWindows(normalized, 0, train_end, seq_len, pred_len)
    val_windows = ForecastWindows(normalized, train_end + history_offset, val_end, seq_len, pred_len)
    test_windows = ForecastWindows(normalized, val_end + history_offset, test_end, seq_len, pred_len)

    batch_size = args.batch_size
    if batch_size is None:
        batch_size = spec.batch_size if spec is not None else DEFAULT_BATCH_SIZE
    loader_options = {"batch_size": batch_size, "num_workers": args.num_workers,
                      "pin_memory": device.type == "cuda"}
    train_eval_loader = DataLoader(train_windows, shuffle=False, **loader_options)
    val_loader = DataLoader(val_windows, shuffle=False, **loader_options)
    # Use a separate generator for evaluation loaders.
    test_generator = torch.Generator().manual_seed(args.seed)
    test_loader = DataLoader(test_windows, shuffle=False, generator=test_generator, **loader_options)
    train_loader = None
    if checkpoint is None:
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(train_windows, shuffle=True, generator=generator, **loader_options)

    return PreparedData(config, path, timestamps, input_columns, target_index, target_columns,
                        statistics, train_loader, train_eval_loader, val_loader, test_loader)
