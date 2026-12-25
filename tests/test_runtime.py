from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_provider.data import ForecastWindows
from experiment import validate_run_args
from plot.forecast_samples import select_fixed_forecast_origins
from run import parse_args
from trainer import evaluate
from utils.artifacts import artifact_directory, artifact_path, output_directory
from utils.runtime import prepare_output_directory


class DirectOutputTests(TestCase):

    def test_external_names_have_distinct_locations(self):
        self.assertNotEqual(output_directory(".", "lab 1", "train"),
                            output_directory(".", "lab1", "train"))

    def test_prediction_limit_preserves_metrics(self):
        values = torch.arange(20, dtype=torch.float32).square().reshape(-1, 1)
        windows = ForecastWindows(values, 0, len(values), 2, 2)
        loader = DataLoader(windows, batch_size=4)
        args = (torch.nn.Identity(), loader, torch.device("cpu"), slice(None), ["value"],
                {"mean": [2.0], "scale": [3.0]})
        all_metrics, all_predictions = evaluate(*args, prediction_limit=len(windows), collect_details=False)
        preview_metrics, preview = evaluate(*args, prediction_limit=1, collect_details=False)
        self.assertEqual(preview_metrics, all_metrics)
        self.assertEqual(preview["forecast"].shape, (1, 2, 1))
        for field in ("forecast", "truth", "origin"):
            np.testing.assert_array_equal(preview[field], all_predictions[field][:1])

    def test_nonfinite_training_settings_are_rejected(self):
        for flag in ("--learning_rate", "--grad_clip", "--aux_weight"):
            for value in ("inf", "nan"):
                with self.subTest(flag=flag, value=value):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        validate_run_args(parse_args([flag, value]))

    def test_restart_clears_only_generated_files(self):
        with TemporaryDirectory(dir=".") as folder:
            root = Path(folder)
            train = output_directory(root, "etth1", "train")
            test = output_directory(root, "etth1", "test")
            prepare_output_directory(train)
            prepare_output_directory(test)
            best = artifact_path(train, "best.pt", 96)
            best.parent.mkdir(parents=True)
            best.write_bytes(b"first")
            longer_best = artifact_path(train, "best.pt", 720)
            longer_best.parent.mkdir()
            longer_best.write_bytes(b"long forecast weights")
            loss_figure = artifact_path(train, "loss.png", 96)
            loss_figure.parent.mkdir(parents=True)
            loss_figure.write_bytes(b"old figure")
            (train / "notes.md").write_text("notes", encoding="utf-8")
            (test / "metrics.json").write_bytes(b"test")
            curves = artifact_directory(train, "epoch_forecasts", 96)
            curves.mkdir(parents=True)
            (curves / "epoch_002.png").write_bytes(b"figure")
            (curves / "notes.png").write_bytes(b"user image")
            longer_curves = artifact_directory(train, "epoch_forecasts", 720)
            longer_curves.mkdir()
            (longer_curves / "epoch_002.png").write_bytes(b"long forecast")
            fixed_curves = artifact_directory(train, "fixed_epoch_forecasts", 96)
            fixed_curves.mkdir(parents=True)
            (fixed_curves / "epoch_002.png").write_bytes(b"fixed figure")
            longer_fixed_curves = artifact_directory(train, "fixed_epoch_forecasts", 720)
            longer_fixed_curves.mkdir()
            (longer_fixed_curves / "epoch_002.png").write_bytes(b"long fixed forecast")
            prepare_output_directory(train, pred_len=96)
            self.assertFalse(best.exists())
            self.assertFalse(loss_figure.exists())
            self.assertEqual(longer_best.read_bytes(), b"long forecast weights")
            self.assertFalse((curves / "epoch_002.png").exists())
            self.assertTrue((curves / "notes.png").is_file())
            self.assertEqual((longer_curves / "epoch_002.png").read_bytes(), b"long forecast")
            self.assertFalse((fixed_curves / "epoch_002.png").exists())
            self.assertTrue((longer_fixed_curves / "epoch_002.png").is_file())
            self.assertTrue((train / "notes.md").is_file())
            self.assertEqual((test / "metrics.json").read_bytes(), b"test")
            self.assertEqual(sorted(child.name for child in train.parent.iterdir()), ["test", "train"])

    def test_partial_run_can_be_reset_at_same_path(self):
        with TemporaryDirectory(dir=".") as folder:
            train = output_directory(Path(folder), "etth1", "train")
            prepare_output_directory(train, 96)
            history = artifact_path(train, "history.csv", 96)
            config = artifact_path(train, "config.json", 96)
            history.parent.mkdir(parents=True)
            history.write_text("partial", encoding="utf-8")
            config.parent.mkdir(parents=True)
            config.write_text("{}", encoding="utf-8")
            self.assertEqual([child.name for child in train.parent.iterdir()], ["train"])
            prepare_output_directory(train, 96)
            self.assertFalse(history.exists())
            self.assertFalse(config.exists())

    def test_fixed_forecast_rows_can_be_reused(self):
        values = torch.zeros(80, 1)
        train = ForecastWindows(values, 0, 32, 8, 4)
        test = ForecastWindows(values, 48, 80, 8, 4)
        random_rows = select_fixed_forecast_origins(train, test, None, 42)
        self.assertEqual(random_rows, select_fixed_forecast_origins(train, test, None, 42))
        self.assertEqual(len(set(random_rows["train"])), 10)
        self.assertEqual(len(set(random_rows["test"])), 10)
        train_rows = list(reversed(random_rows["train"]))
        test_rows = random_rows["test"]
        manual = select_fixed_forecast_origins(train, test, train_rows + test_rows, 99)
        self.assertEqual(manual, {"train": train_rows, "test": test_rows})
        legacy_origins = train_rows[:8] + test_rows[:8]
        filled = select_fixed_forecast_origins(train, test, legacy_origins, 99)
        self.assertEqual(filled, select_fixed_forecast_origins(train, test, legacy_origins, 99))
        self.assertEqual(filled["train"][:8], train_rows[:8])
        self.assertEqual(filled["test"][:8], test_rows[:8])
        self.assertEqual(len(set(filled["train"])), 10)
        self.assertEqual(len(set(filled["test"])), 10)
        with self.assertRaisesRegex(ValueError, "Invalid test forecast origin"):
            select_fixed_forecast_origins(train, test, train_rows + [0] + test_rows[1:], 42)
        with self.assertRaisesRegex(ValueError, "requires 20"):
            select_fixed_forecast_origins(train, test, train_rows, 42)
