import os
import re
import subprocess
import sys


def emit_console(message):
    if "NO_COLOR" in os.environ or not (sys.stdout.isatty() or os.environ.get("PYCHARM_HOSTED") == "1"):
        message = re.sub(r"\x1b\[[0-9;]*m", "", message)
    encoding = sys.stdout.encoding or "utf-8"
    try:
        message.encode(encoding)
    except UnicodeEncodeError:
        message = message.replace("█", "#").replace("░", "-")
        message = message.encode(encoding, errors="replace").decode(encoding)
    print(message, flush=True)


def format_split_metrics(train, validation, test):
    items = []
    for label, metrics, color in (("Train", train, 94), ("Validation", validation, 32), ("Test", test, 33)):
        text = f"{label} MSE={metrics['mse']:.6f} MAE={metrics['mae']:.6f} RMSE={metrics['rmse']:.6f}"
        items.append(f"\033[{color}m{text}\033[0m")
    return " | ".join(items)


def format_epoch(epoch, epochs, elapsed, remaining_seconds, metrics, early_stop=False):
    filled = 12 * epoch // epochs
    bar = "█" * filled + "░" * (12 - filled)
    heading = f"Epoch {epoch:03d}/{epochs:03d} [{bar}] {100 * epoch // epochs:3d}%"
    hours, remainder = divmod(remaining_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    eta = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    status = " | Early stop" if early_stop else ""
    return f"{heading} | {elapsed:.2f}s | ETA {eta}{status} | {format_split_metrics(*metrics)}"


def format_run_config(data, model, runtime, data_path, output_dir):
    data_settings = {
        "dataset": data["dataset"],
        "data_path": data_path,
        "freq": data["freq"],
        "data_ratio": data.get("data_ratio", 1.0),
        "selected_rows": f"{data['selected_rows']} / {data['total_rows']}",
        "split_points": ", ".join(str(point) for point in data["split_points"]),
        "target": data["target"] if data["target"] is not None else "all variables",
    }
    if data.get("split_ratios") is not None:
        data_settings["split_ratios"] = " / ".join(str(ratio) for ratio in data["split_ratios"])
    environment = runtime["environment"]
    runtime_settings = {
        "mode": runtime["mode"],
        "device": environment["device"],
        "batch_size": runtime["batch_size"],
        "num_workers": runtime["num_workers"],
        "visualize": runtime["visualize"],
        "save_predictions": runtime["save_predictions"],
        "seed": runtime["seed"],
        "output_dir": output_dir,
    }
    if "accelerator" in environment:
        runtime_settings["accelerator"] = environment["accelerator"]
    if "fixed_forecast_origins" in runtime:
        origins = runtime["fixed_forecast_origins"]
        runtime_settings["fixed_train_rows"] = ", ".join(str(origin) for origin in origins["train"])
        runtime_settings["fixed_test_rows"] = ", ".join(str(origin) for origin in origins["test"])
    sections = [("Data", data_settings), ("Model", model)]
    if "training" in runtime:
        sections.append(("Training", runtime["training"]))
    if "checkpoint" in runtime:
        runtime_settings["checkpoint"] = runtime["checkpoint"]
    sections.append(("Runtime", runtime_settings))

    lines = ["", "==================== TimeNet ===================="]
    for heading, settings in sections:
        lines.append(f"[{heading}]")
        for key, value in settings.items():
            lines.append(f"  {key:<20} {value}")
    lines.extend(("=================================================", ""))
    return "\n".join(lines)


def run_plot(script, arguments, emit, input_bytes=None):
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, str(script), *arguments], input=input_bytes,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment, check=False)
    if result.stdout:
        output = result.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
        emit(output.rstrip("\r\n"))
    return result.returncode
