import argparse
import os


if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch

from data_provider.data import prepare_data
from experiment import (build_model_config, load_test_checkpoint, plot_final_results,
                        prepare_run_outputs, validate_run_args)
from models.timenet import TimeNet
from trainer import fit, test
from utils.artifacts import PROJECT_ROOT, artifact_directory, artifact_path, dataset_key, output_directory
from utils.console import emit_console, format_run_config
from utils.runtime import configure_runtime


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train or evaluate TimeNet.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Dataset and splits
    parser.add_argument("--dataset", type=str, default="ETTh1",
                        help="Dataset name. See Datasets/README.md for the benchmark list.")
    parser.add_argument("--data_ratio", type=float, default=1,
                        help="Fraction of raw rows to keep before splitting, e.g. 0.25 keeps one quarter")
    parser.add_argument("--data_path", type=str, default=None, help="Override the dataset file path")
    parser.add_argument("--time_col", type=str, default="date", help="Timestamp column")
    parser.add_argument("--freq", type=str, default=None, help="Override the dataset frequency, e.g. h or 15min")
    parser.add_argument("--split_ratios", type=float, nargs=3, default=None, metavar=("TRAIN", "VAL", "TEST"),
                        help="Ratios of retained rows, e.g. 0.7 0.1 0.2 (sum to 1; default uses dataset policy)")
    parser.add_argument("--split_points", type=int, nargs=3, default=None, metavar=("TRAIN", "VAL", "TEST"),
                        help="Exclusive end rows for the train, validation, and test splits")

    # History, horizon, and target
    parser.add_argument("--seq_len", type=int, default=96, help="Observed history length")
    parser.add_argument("--pred_len", type=int, default=96, help="Forecast length in time steps")
    parser.add_argument("--target", type=str, default=None, help="Score one named target instead of all variables")

    # Model
    parser.add_argument("--num_scales", type=int, default=4, help="Number of history scales")
    parser.add_argument("--patch_len", type=int, default=6, help="Patch length in scale time steps")
    parser.add_argument("--d_model", type=int, default=256, help="Hidden feature width")
    parser.add_argument("--n_heads", type=int, default=4, help="PFE attention heads")
    parser.add_argument("--joint_attention", type=str, choices=("auto", "full", "bf16"), default="auto",
                        help="PFE joint attention (auto: BF16 above 50 variables on native BF16 CUDA)")
    parser.add_argument("--moving_avg", type=int, default=5, help="Odd trend smoothing window")
    parser.add_argument("--projection_window", type=int, default=5, help="Trailing window for direction correction")
    parser.add_argument("--graph_layers", type=int, default=2, help="Graph message passing layers")
    parser.add_argument("--graph_lambda", type=float, default=0.25, help="Local graph score mix weight")
    parser.add_argument("--graph_temperature", type=float, default=0.1, help="Surrogate graph gradient temperature")
    parser.add_argument("--history_skip", action=argparse.BooleanOptionalAction, default=True,
                        help="Predict a correction to the last observation with a linear history skip")

    # Training and logging
    parser.add_argument("--epochs", type=int, default=300, help="Maximum training epochs")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override windows per batch (Traffic and PEMS07: 4, others: 16)")
    parser.add_argument("--log_interval", type=int, default=1, help="Save history.csv metrics every this many epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--patience", type=int, default=-1,
                        help="Epochs without validation MSE improvement (-1 disables early stopping)")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Maximum gradient norm")
    parser.add_argument("--mixed_loss", action=argparse.BooleanOptionalAction, default=False,
                        help="Add MAE to the final forecast's MSE loss")
    parser.add_argument("--deep_supervision", action=argparse.BooleanOptionalAction, default=False,
                        help="Include intermediate PFE forecasts in the training loss")
    parser.add_argument("--aux_weight", type=float, default=0.1, help="Weight of the mean intermediate MSE")

    # Runtime
    parser.add_argument("--mode", type=str, choices=("train", "test"), default="train", help="Run training or evaluation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda or a PyTorch device string")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker count")

    # Plots and sample selection
    parser.add_argument("--visualize", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable all visualization for this run")
    parser.add_argument("--fixed_forecast_origins", type=int, nargs="+", default=None, metavar="ROW",
                        help="Fixed panels: 10 train then 10 test forecast start rows")

    # Outputs and checkpoints
    parser.add_argument("--output_dir", type=str, default="outputs", help="Root for latest results per dataset")
    parser.add_argument("--save_predictions", action=argparse.BooleanOptionalAction, default=True,
                        help="Save all test forecasts along with metrics")
    parser.add_argument("--checkpoint", type=str, default=None, help="Override the training weights for the selected pred_len")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    validate_run_args(args)
    device = configure_runtime(args.seed, args.device)
    output_root = PROJECT_ROOT / args.output_dir
    training = args.mode == "train"
    checkpoint_path, checkpoint = None, None
    if not training:
        checkpoint_path, checkpoint = load_test_checkpoint(args, output_root)

    data = prepare_data(args, device, checkpoint)
    model_config = build_model_config(args, len(data.input_columns), device, checkpoint)
    model = TimeNet(**model_config).to(device)

    output_dir = output_directory(output_root, dataset_key(data.config["dataset"]), args.mode)
    artifact_pred_len = model_config["pred_len"] if training else None
    runtime = prepare_run_outputs(args, data, model_config, device, output_dir,
                                  artifact_pred_len, checkpoint_path)
    emit_console(format_run_config(data.config, model_config, runtime, data.path, output_dir))
    if training:
        if args.visualize:
            emit_console(f"Epoch forecast plots  {artifact_directory(output_dir, 'epoch_forecasts', artifact_pred_len)}")
            emit_console(f"Fixed-sample forecast plots  {artifact_directory(output_dir, 'fixed_epoch_forecasts', artifact_pred_len)}")
        checkpoint_data = {"data": data.config, "model": model_config,
                           "input_columns": data.input_columns, "statistics": data.statistics}
        checkpoint_path = fit(model, data.train_loader, data.val_loader, data.test_loader,
                              device, data.target_index, data.target_columns, checkpoint_data, output_dir,
                              args, fixed_forecast_origins=runtime.get("fixed_forecast_origins"))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model.load_state_dict(checkpoint["weights"])
    test(model, data.train_eval_loader, data.val_loader, data.test_loader, device, data.target_index,
         data.target_columns, checkpoint, data.timestamps, output_dir, artifact_pred_len,
         save_predictions=args.save_predictions)
    if training:
        emit_console(f"Best checkpoint  {checkpoint_path}")
        emit_console(f"Final checkpoint  {artifact_path(output_dir, 'last.pt', artifact_pred_len)}")
    if args.visualize:
        plot_final_results(output_dir, artifact_pred_len, emit_console)


if __name__ == "__main__":
    main()
