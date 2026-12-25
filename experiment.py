from math import isfinite
from pathlib import Path

import torch

from plot.forecast_samples import select_fixed_forecast_origins
from utils.artifacts import PROJECT_ROOT, artifact_path, dataset_key, output_directory
from utils.console import run_plot
from utils.runtime import environment_info, prepare_output_directory, write_json


def validate_run_args(args):
    if (args.batch_size is not None and args.batch_size < 1) or args.num_workers < 0:
        raise ValueError("Require a positive batch_size and a nonnegative num_workers.")
    if args.mode == "test":
        return
    if args.epochs < 1 or args.log_interval < 1:
        raise ValueError("Epochs and log interval must be positive.")
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if args.patience != -1 and args.patience < 1:
        raise ValueError("--patience must be a positive integer or -1 to disable early stopping.")
    if not isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError("grad_clip must be finite and positive.")
    if not isfinite(args.aux_weight) or args.aux_weight < 0:
        raise ValueError("aux_weight must be finite and nonnegative.")


def load_test_checkpoint(args, output_root):
    if args.checkpoint is None:
        train_dir = output_directory(output_root, dataset_key(args.dataset), "train")
        path = artifact_path(train_dir, "best.pt", args.pred_len)
        if not path.is_file() and (train_dir / "best.pt").is_file():
            path = train_dir / "best.pt"
    else:
        path = Path(args.checkpoint)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if args.checkpoint is None and checkpoint["model"]["pred_len"] != args.pred_len:
        raise ValueError(f"No checkpoint for pred_len={args.pred_len}. Train this horizon or set --checkpoint.")
    return path, checkpoint


def build_model_config(args, num_vars, device, checkpoint=None):
    supports_bf16 = False
    if device.type == "cuda":
        with torch.cuda.device(device):
            supports_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)

    if checkpoint is not None:
        config = checkpoint["model"].copy()
        config.setdefault("joint_attention", "full")
        if config["joint_attention"] == "bf16" and not supports_bf16:
            print("Evaluating this BF16 checkpoint with full-precision joint attention on the current device.", flush=True)
            config["joint_attention"] = "full"
        return config

    joint_attention = args.joint_attention
    if joint_attention == "auto":
        joint_attention = "bf16" if num_vars > 50 and supports_bf16 else "full"
    if joint_attention == "bf16" and not supports_bf16:
        raise ValueError("--joint_attention bf16 requires a CUDA device with native BF16 support.")
    return {
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "num_vars": num_vars,
        "num_scales": args.num_scales,
        "patch_len": args.patch_len,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "joint_attention": joint_attention,
        "moving_avg": args.moving_avg,
        "projection_window": args.projection_window,
        "graph_layers": args.graph_layers,
        "graph_lambda": args.graph_lambda,
        "graph_temperature": args.graph_temperature,
        "history_skip": args.history_skip,
    }


def prepare_run_outputs(args, data, model_config, device, output_dir, pred_len, checkpoint_path):
    runtime = {"mode": args.mode, "batch_size": data.train_eval_loader.batch_size, "seed": args.seed,
               "num_workers": args.num_workers, "visualize": args.visualize,
               "save_predictions": args.save_predictions,
               "environment": environment_info(device)}
    if args.mode == "train":
        runtime["training"] = {"epochs": args.epochs, "log_interval": args.log_interval,
                               "learning_rate": args.learning_rate,
                               "patience": args.patience, "grad_clip": args.grad_clip,
                               "mixed_loss": args.mixed_loss,
                               "deep_supervision": args.deep_supervision, "aux_weight": args.aux_weight}
        if args.visualize:
            runtime["fixed_forecast_origins"] = select_fixed_forecast_origins(
                data.train_loader.dataset, data.test_loader.dataset, args.fixed_forecast_origins, args.seed)
    else:
        runtime["checkpoint"] = str(checkpoint_path.resolve())
    prepare_output_directory(output_dir, pred_len)
    write_json(artifact_path(output_dir, "config.json", pred_len),
               {"data": data.config, "resolved_data_path": str(data.path),
                "model": model_config, "input_columns": data.input_columns,
                "target_columns": data.target_columns, "statistics": data.statistics, "runtime": runtime})
    return runtime


def plot_final_results(output_dir, pred_len, emit):
    arguments = [str(output_dir)]
    if pred_len is not None:
        arguments.extend(["--pred-len", str(pred_len)])
    script = PROJECT_ROOT / "plot" / "curves.py"
    status = run_plot(script, arguments, emit)
    if status:
        emit(f"{script.name} exited with status {status}. Training and evaluation results are in {output_dir}.")
