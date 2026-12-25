import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

# The training script launches this file as a subprocess.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.artifacts import artifact_directory, artifact_path


def plot_results(output_dir, pred_len=None):
    history_path = artifact_path(output_dir, "history.csv", pred_len)
    forecast_path = artifact_path(output_dir, "forecast.png", pred_len)
    forecast_path.parent.mkdir(parents=True, exist_ok=True)
    if history_path.is_file():
        epochs, loss, validation = [], [], []
        with history_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                epochs.append(int(row["epoch"]))
                loss.append(float(row["train_loss"]))
                validation.append(float(row["val_mse"]))
        figure, axis = plt.subplots()
        axis.plot(epochs, loss, label="Training loss", color="#2563EB")
        axis.plot(epochs, validation, label="Validation MSE", color="#16845B")
        axis.set(xlabel="Epoch", ylabel="Standardized loss")
        axis.legend()
        figure.savefig(artifact_path(output_dir, "loss.png", pred_len), dpi=160, bbox_inches="tight")
        plt.close(figure)

    with np.load(artifact_path(output_dir, "predictions.npz", pred_len)) as saved:
        name = saved["columns"][0]
        if "preview" in saved:
            forecast, truth = saved["preview"]
        else:
            # Copy the preview so the full prediction arrays can be freed.
            forecast = saved["forecast"][0, :, 0].copy()
            truth = saved["truth"][0, :, 0].copy()
    figure, axis = plt.subplots()
    steps = np.arange(1, len(forecast) + 1)
    axis.plot(steps, truth, label="Observed")
    axis.plot(steps, forecast, label="Forecast")
    axis.set(xlabel="Forecast step", ylabel=str(name))
    axis.legend()
    figure.savefig(forecast_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def draw_epoch_forecasts(forecasts, truths, origins, title, output_path):
    samples_per_split, pred_len = forecasts.shape[1:]
    columns = 5 if samples_per_split == 10 else 4
    rows = 2 * samples_per_split // columns
    width = 3.75 * columns + min(12, max(0, (pred_len - 96) / 32))
    figure, axes = plt.subplots(rows, columns, figsize=(width, 3.25 * rows), layout="constrained")
    steps = np.arange(1, pred_len + 1)
    panels = axes.reshape(2, samples_per_split)
    for split_index, split in enumerate(("Train", "Test")):
        for index, axis in enumerate(panels[split_index]):
            axis.plot(steps, truths[split_index, index], color="#273B52", label="Observed")
            axis.plot(steps, forecasts[split_index, index], color="#D26A24", label="Forecast")
            origin = origins[split_index, index]
            axis.set(title=f"{split} {index + 1} · row {origin}", xlabel="Forecast step")
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            axis.grid(alpha=0.2)
    axes[0, 0].legend(loc="best", frameon=False)
    figure.suptitle(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_epoch_forecasts(snapshot, output_dir, pred_len=None):
    source = BytesIO(sys.stdin.buffer.read()) if snapshot == Path("-") else snapshot
    with np.load(source) as saved:
        epoch = saved["epoch"].item()
        for prefix, theme in (("", "epoch_forecasts"), ("fixed_", "fixed_epoch_forecasts")):
            key = f"{prefix}forecast"
            if key not in saved:
                continue
            forecasts = saved[key]
            truths = saved[f"{prefix}truth"]
            origins = saved[f"{prefix}origins"]
            title = f"{saved['dataset']}  |  Epoch {epoch:03d}  |  {saved['target']}  |  T={forecasts.shape[-1]}"
            if prefix:
                title = f"{title}  |  Fixed samples"
            figure_dir = output_dir
            if pred_len is not None:
                figure_dir = artifact_directory(output_dir, theme, pred_len)
            elif prefix:
                figure_dir = output_dir / theme
            draw_epoch_forecasts(forecasts, truths, origins, title, figure_dir / f"epoch_{epoch:03d}.png")


def main():
    parser = argparse.ArgumentParser(description="Plot saved experiment results and forecast samples.")
    parser.add_argument("output_dir", type=Path, help="Directory containing the saved forecasts")
    parser.add_argument("--pred-len", type=int, default=None, help="Forecast length for grouped results")
    parser.add_argument("--epoch-snapshot", type=Path, default=None,
                        help="Preview arrays for a single training epoch (use - for stdin)")
    args = parser.parse_args()
    config_dir = args.output_dir
    if args.epoch_snapshot is not None and args.pred_len is None:
        config_dir = config_dir.parent
        if config_dir.name in ("epoch_forecasts", "fixed_epoch_forecasts"):
            config_dir = config_dir.parent
    config_path = artifact_path(config_dir, "config.json", args.pred_len)
    if config_path.is_file():
        with config_path.open(encoding="utf-8") as stream:
            config = json.load(stream)
        if not config.get("runtime", {}).get("visualize", True):
            print("Plots are disabled for this run.")
            return
    if args.epoch_snapshot is None:
        plot_results(args.output_dir, args.pred_len)
    else:
        plot_epoch_forecasts(args.epoch_snapshot, args.output_dir, args.pred_len)


if __name__ == "__main__":
    main()
