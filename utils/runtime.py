import json
import platform
import random

import numpy as np
import pandas as pd
import torch

from utils.artifacts import ARTIFACT_THEMES, artifact_directory, artifact_path


def configure_runtime(seed, device_name):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)


def prepare_output_directory(output_dir, pred_len=None):
    if output_dir.is_symlink():
        raise ValueError(f"Output path must be a regular directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir.resolve()
    for name in ARTIFACT_THEMES:
        path = artifact_path(output_dir, name, pred_len)
        if path.parent.resolve() == root / path.parent.relative_to(output_dir):
            path.unlink(missing_ok=True)

    if pred_len is None:
        return
    for theme in ("epoch_forecasts", "fixed_epoch_forecasts"):
        forecast_dir = artifact_directory(output_dir, theme, pred_len)
        relative_forecast_dir = forecast_dir.relative_to(output_dir)
        if forecast_dir.is_dir() and forecast_dir.resolve() == root / relative_forecast_dir:
            for figure in forecast_dir.glob("epoch_*.png"):
                if figure.stem.removeprefix("epoch_").isdigit():
                    figure.unlink()
            if not any(forecast_dir.iterdir()):
                forecast_dir.rmdir()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)


def environment_info(device):
    info = {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "pandas": pd.__version__,
            "device": str(device), "cuda_runtime": torch.version.cuda}
    if device.type == "cuda":
        info["accelerator"] = torch.cuda.get_device_name(device)
    return info
