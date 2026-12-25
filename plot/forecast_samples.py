from io import BytesIO
import random

import numpy as np
import torch
from torch.utils.data import default_collate

from utils.artifacts import PROJECT_ROOT
from utils.console import emit_console, run_plot


def sample_window_indices(dataset, count, rng, excluded=()):
    """Use replacement only when the split cannot fill the grid."""
    candidates = range(len(dataset))
    drawn = rng.sample(candidates, min(count + len(excluded), len(dataset)))
    indices = [index for index in drawn if index not in excluded][:count]
    if len(indices) < count:
        indices.extend(rng.choices(candidates, k=count - len(indices)))
    return indices


def select_fixed_forecast_origins(train_windows, test_windows, requested_origins, seed):
    if requested_origins is None:
        requested_origins = []
    elif len(requested_origins) not in (16, 20):
        raise ValueError("--fixed_forecast_origins requires 20 row numbers (10 train then 10 test), "
                         "or 16 legacy row numbers (8 train then 8 test).")
    # Keep fixed-sample draws independent of per-epoch sampling.
    rng = random.Random(seed)
    fixed_origins = {}
    provided_per_split = len(requested_origins) // 2
    for split_index, (split, windows) in enumerate((("train", train_windows), ("test", test_windows))):
        start = split_index * provided_per_split
        origins = list(requested_origins[start:start + provided_per_split])
        for origin in origins:
            if not isinstance(origin, int) or not windows.first_origin <= origin <= windows.last_origin:
                raise ValueError(f"Invalid {split} forecast origin {origin!r}. Choose a row from "
                                 f"{windows.first_origin} to {windows.last_origin}, inclusive.")
        if len(origins) < 10:
            excluded = {origin - windows.first_origin for origin in origins}
            indices = sample_window_indices(windows, 10 - len(origins), rng, excluded)
            origins.extend(sorted(windows.first_origin + index for index in indices))
        fixed_origins[split] = origins
    return fixed_origins


@torch.inference_mode()
def save_epoch_forecasts(model, loaders, device, target_index, column, statistics,
                         dataset_name, epoch, output_dir, rng, fixed_origins, save_random,
                         emit=emit_console):
    model.eval()
    variable = target_index.start if target_index.start is not None else 0
    mean = statistics["mean"][variable]
    scale = statistics["scale"][variable]
    forecasts = []
    truths = []
    origins = []
    for split, loader in zip(("train", "test"), loaders):
        dataset = loader.dataset
        panel_indices = [origin - dataset.first_origin for origin in fixed_origins[split]]
        if save_random:
            panel_indices.extend(sample_window_indices(dataset, 4, rng))
        # Reuse predictions for windows shared by the two grids.
        indices = list(dict.fromkeys(panel_indices))
        offsets = {index: offset for offset, index in enumerate(indices)}
        panel_order = [offsets[index] for index in panel_indices]
        split_forecasts = []
        split_truths = []
        split_origins = []
        for start in range(0, len(indices), loader.batch_size):
            batch_indices = indices[start:start + loader.batch_size]
            history, future, origin = default_collate([dataset[index] for index in batch_indices])
            pred = model(history.to(device))[..., variable]
            split_forecasts.append(pred.cpu().numpy())
            split_truths.append(future[..., variable].numpy())
            split_origins.append(origin.numpy())
        forecasts.append(np.concatenate(split_forecasts)[panel_order] * scale + mean)
        truths.append(np.concatenate(split_truths)[panel_order] * scale + mean)
        origins.append(np.concatenate(split_origins)[panel_order])

    pred_len = forecasts[0].shape[-1]
    fixed_count = len(fixed_origins["train"])
    payload = {"target": column, "dataset": dataset_name, "epoch": epoch}
    for key, values in (("forecast", forecasts), ("truth", truths), ("origins", origins)):
        panels = np.stack(values)
        payload[f"fixed_{key}"] = panels[:, :fixed_count]
        if save_random:
            payload[key] = panels[:, fixed_count:]
    snapshot = BytesIO()
    np.savez(snapshot, **payload)
    script = PROJECT_ROOT / "plot" / "curves.py"
    status = run_plot(script, [str(output_dir), "--pred-len", str(pred_len), "--epoch-snapshot", "-"],
                      emit, input_bytes=snapshot.getvalue())
    if status:
        emit(f"Epoch {epoch} forecast plots failed with exit status {status}.")
