import csv
from math import ceil
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from plot.forecast_samples import save_epoch_forecasts
from utils.artifacts import artifact_path
from utils.console import emit_console, format_epoch, format_split_metrics
from utils.metrics import ForecastMetrics
from utils.runtime import write_json


def train_epoch(model, loader, optimizer, device, target_index, scale,
                deep_supervision, aux_weight, grad_clip, *, mixed_loss=False):
    model.train()
    metrics = ForecastMetrics(scale, device)
    loss_total = torch.zeros((), device=device)
    count = 0
    use_auxiliary_loss = deep_supervision and aux_weight > 0
    for history, future, _ in loader:
        history = history.to(device, non_blocking=True)
        truth = future[..., target_index].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if use_auxiliary_loss:
            forecast, stages, _ = model(history, return_stages=True)
        else:
            forecast = model(history)
            stages = []
        pred = forecast[..., target_index]
        loss = F.mse_loss(pred, truth)
        if mixed_loss:
            loss = loss + F.l1_loss(pred, truth)
        if stages:
            stage_loss = torch.zeros_like(loss)
            for prediction in stages:
                stage_loss = stage_loss + F.mse_loss(prediction[..., target_index], truth)
            loss = loss + aux_weight * stage_loss / len(stages)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        optimizer.step()
        metrics.update(pred, truth)
        loss_total += loss.detach() * truth.numel()
        count += truth.numel()
    return loss_total.item() / count, metrics.compute()


@torch.inference_mode()
def evaluate(model, loader, device, target_index, columns, statistics,
             prediction_limit=0, collect_details=True):
    """Score the full split and optionally retain forecasts in original units."""
    model.eval()
    scale = np.asarray(statistics["scale"])[target_index]
    metrics = ForecastMetrics(scale, device)
    if collect_details:
        counts = torch.zeros((len(model.pfe.stages), 3), dtype=torch.int64, device=device)
    predictions = None
    written = 0
    if prediction_limit:
        mean = np.asarray(statistics["mean"])[target_index]
    for history, future, origin in loader:
        history = history.to(device, non_blocking=True)
        if collect_details:
            pred, _, graph_stats = model(history, collect_graph_stats=True)
            counts += torch.stack(graph_stats)
        else:
            pred = model(history)
        pred = pred[..., target_index]
        future = future[..., target_index]
        truth = future.to(device, non_blocking=True)
        metrics.update(pred, truth)
        if written < prediction_limit:
            if predictions is None:
                shape = (prediction_limit, pred.size(1), pred.size(2))
                predictions = {"forecast": np.empty(shape, dtype=np.float32),
                               "truth": np.empty(shape, dtype=np.float32),
                               "origin": np.empty(prediction_limit, dtype=np.int64)}
            size = min(pred.size(0), prediction_limit - written)
            end = written + size
            predictions["forecast"][written:end] = pred[:size].cpu().numpy() * scale + mean
            predictions["truth"][written:end] = future[:size].numpy() * scale + mean
            predictions["origin"][written:end] = origin[:size].numpy()
            written = end

    result = metrics.compute(columns if collect_details else None)
    if collect_details:
        result["graph_by_scale"] = []
        # Pool node counts across batches before taking ratios.
        for m, (edges, self_only, total) in enumerate(counts.tolist()):
            result["graph_by_scale"].append({"scale": m, "mean_neighbors": edges / total,
                                             "self_only_fraction": self_only / total})
    if not np.isfinite(result["mse"]):
        raise FloatingPointError("Non-finite evaluation MSE.")
    if predictions is not None:
        for key in predictions:
            predictions[key] = predictions[key][:written]
        predictions["columns"] = np.asarray(columns)
    return result, predictions


def fit(model, train_loader, val_loader, test_loader, device, target_index, columns,
        checkpoint_data, output_dir, args, fixed_forecast_origins, emit=emit_console):
    """Select by validation MSE and save the best and final weights."""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    pred_len = checkpoint_data["model"]["pred_len"]
    checkpoint_path = artifact_path(output_dir, "best.pt", pred_len)
    history_path = artifact_path(output_dir, "history.csv", pred_len)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    best_mse = float("inf")
    best_epoch = None
    best_validation = None
    best_weights = None
    stale_epochs = 0
    elapsed_total = 0.0
    snapshot_rng = random.Random(args.seed)
    statistics = checkpoint_data["statistics"]
    scale = np.asarray(statistics["scale"])[target_index]
    fields = ("epoch", "train_loss", "val_mse", "val_mae", "epoch_seconds",
              "train_mae", "train_mse", "train_rmse", "val_rmse",
              "test_mae", "test_mse", "test_rmse")
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(fields)
        stream.flush()
        for epoch in range(1, args.epochs + 1):
            started = perf_counter()
            train_loss, train = train_epoch(model, train_loader, optimizer, device, target_index,
                                            scale, args.deep_supervision, args.aux_weight, args.grad_clip,
                                            mixed_loss=args.mixed_loss)
            val, _ = evaluate(model, val_loader, device, target_index, columns, statistics)
            if val["mse"] < best_mse:
                best_mse = val["mse"]
                best_epoch = epoch
                best_validation = val
                stale_epochs = 0
                # Copy the snapshot even when training on CPU.
                best_weights = model.state_dict()
                for name, tensor in best_weights.items():
                    best_weights[name] = tensor.detach().to(device="cpu", copy=True)
            else:
                stale_epochs += 1
            test_scores, _ = evaluate(model, test_loader, device, target_index, columns, statistics,
                                      collect_details=False)
            stop_early = args.patience > 0 and stale_epochs >= args.patience and epoch < args.epochs
            remaining_epochs = 0 if stop_early else args.epochs - epoch
            save_epoch = epoch % args.log_interval == 0 or remaining_epochs == 0
            if args.visualize:
                save_epoch_forecasts(model, (train_loader, test_loader), device, target_index,
                                     columns[0], statistics, checkpoint_data["data"]["dataset"],
                                     epoch, output_dir, snapshot_rng, fixed_forecast_origins, save_epoch, emit)
            elapsed = perf_counter() - started
            elapsed_total += elapsed
            remaining_seconds = ceil(elapsed_total / epoch * remaining_epochs)
            row = (epoch, train_loss, val["mse"], val["mae"], elapsed, train["mae"],
                   train["mse"], train["rmse"], val["rmse"], test_scores["mae"],
                   test_scores["mse"], test_scores["rmse"])
            if save_epoch:
                log.writerow(row)
                stream.flush()
            emit(format_epoch(epoch, args.epochs, elapsed, remaining_seconds,
                              (train, val, test_scores), early_stop=stop_early))
            if stop_early:
                break
    checkpoint_metadata = {**checkpoint_data, "best_epoch": best_epoch, "validation": best_validation}
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**checkpoint_metadata, "weights": best_weights, "epoch": best_epoch},
               checkpoint_path)
    torch.save({**checkpoint_metadata, "weights": model.state_dict(), "epoch": epoch},
               artifact_path(output_dir, "last.pt", pred_len))
    return checkpoint_path


def test(model, train_loader, val_loader, test_loader, device, target_index, columns,
         checkpoint, timestamps, output_dir, pred_len=None, emit=emit_console, save_predictions=True):
    statistics = checkpoint["statistics"]
    train, _ = evaluate(model, train_loader, device, target_index, columns, statistics)
    val, _ = evaluate(model, val_loader, device, target_index, columns, statistics)
    prediction_limit = len(test_loader.sampler) if save_predictions else 1
    test_scores, predictions = evaluate(model, test_loader, device, target_index, columns,
                                        statistics, prediction_limit=prediction_limit)
    # Keep test metrics at the top level for readers of metrics.json.
    result = test_scores.copy()
    result["best_epoch"] = checkpoint["best_epoch"]
    result["checkpoint_epoch"] = checkpoint.get("epoch", checkpoint["best_epoch"])
    result["validation_at_selection"] = checkpoint["validation"]
    result["splits"] = {"train": train, "validation": val, "test": test_scores}
    if save_predictions and timestamps is not None:
        predictions["origin_time"] = timestamps.to_numpy(dtype="datetime64[ns]")[predictions["origin"]]
    # Keep the first test forecast for the plot.
    preview = np.stack((predictions["forecast"][0, :, 0], predictions["truth"][0, :, 0]))
    if not save_predictions:
        predictions = {"columns": predictions["columns"]}
    predictions["preview"] = preview
    write_json(artifact_path(output_dir, "metrics.json", pred_len), result)
    predictions_path = artifact_path(output_dir, "predictions.npz", pred_len)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(predictions_path, **predictions)
    label = "Best epoch" if result["checkpoint_epoch"] == result["best_epoch"] else "Checkpoint epoch"
    emit(f"{label} {result['checkpoint_epoch']:03d} | {format_split_metrics(train, val, test_scores)}")
