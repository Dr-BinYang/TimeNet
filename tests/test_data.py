from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from data_provider.data import (ForecastWindows, load_csv, load_dataset, resolve_data_path,
                                retained_row_count, split_boundaries, standardize)
from run import parse_args


class DataTests(TestCase):

    def test_both_ett_files_and_label_boundaries(self):
        for dataset in ("ETTh1", "ETTh2"):
            with self.subTest(dataset=dataset):
                values, timestamps, columns = load_csv(dataset, None, "date", "h")
                self.assertEqual(values.shape, (17420, 7))
                self.assertEqual(columns[-1], "OT")
                self.assertEqual(timestamps[0].isoformat(), "2016-07-01T00:00:00")
                cuts = split_boundaries(dataset, None, len(values))
                data, _ = standardize(values, cuts[0])
                self.assertEqual(data.dtype, torch.float32)
                for left, right, count in ((0, cuts[0], 8449), (cuts[0], cuts[1], 2785),
                                           (cuts[1], cuts[2], 2785)):
                    windows = ForecastWindows(data, left, right, 96, 96)
                    self.assertEqual(len(windows), count)
                    x, y, origin = windows[0]
                    self.assertEqual(origin, max(96, left))
                    torch.testing.assert_close(x, data[origin - 96:origin])
                    torch.testing.assert_close(y, data[origin:origin + 96])
                    self.assertEqual(windows[len(windows) - 1][2], right - 96)

    def test_scaler_does_not_fit_future_and_reuses_saved_statistics(self):
        values = np.array([[0.0, 1.0], [2.0, 1.0], [100.0, 100.0]])
        normalized, statistics = standardize(values, 2)
        self.assertEqual(statistics, {"mean": [1.0, 1.0], "scale": [1.0, 1.0]})
        torch.testing.assert_close(normalized[-1], torch.tensor([99.0, 99.0]))
        reapplied, _ = standardize(values, 1, statistics)
        torch.testing.assert_close(normalized, reapplied)

    def test_external_quarter_hour_csv_checks_order(self):
        with TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "series.csv"
            path.write_text("time,a\n2025-01-01 00:00,1\n2025-01-01 00:15,2\n2025-01-01 00:30,3\n",
                            encoding="utf-8")
            values, _, columns = load_csv("quarter_hour", path, "time", "15min")
            self.assertEqual((values.shape, columns), ((3, 1), ["a"]))
            self.assertEqual(split_boundaries("quarter_hour", [1, 2, 3], 3), (1, 2, 3))
            with self.assertRaisesRegex(ValueError, "regularly sampled"):
                load_csv("quarter_hour", path, "time", "h")

    def test_cli_defaults_and_overrides(self):
        args = parse_args([])
        self.assertEqual((args.dataset, args.seq_len, args.pred_len), ("ETTh1", 96, 96))
        args = parse_args(["--dataset", "ETTh2", "--seq_len", "120", "--pred_len", "336", "--deep_supervision",
                           "--no-visualize", "--data_ratio", "0.25", "--split_ratios", "0.7", "0.1", "0.2"])
        self.assertEqual((args.dataset, args.seq_len, args.pred_len), ("ETTh2", 120, 336))
        self.assertTrue(args.deep_supervision)
        self.assertFalse(args.visualize)
        self.assertEqual(args.data_ratio, 0.25)
        self.assertEqual(args.split_ratios, [0.7, 0.1, 0.2])

    def test_keep_prefix_then_split_by_ratio(self):
        selected = retained_row_count(101, 0.5)
        self.assertEqual(selected, 50)
        self.assertEqual(split_boundaries("ETTh1", None, selected, subset=True), (30, 40, 50))
        self.assertEqual(split_boundaries("external", None, selected, split_ratios=(0.58, 0.22, 0.2)),
                         (29, 40, 50))
        self.assertEqual(split_boundaries("ETTh1", [20, 35, 50], selected, subset=True), (20, 35, 50))

        x, y, origin = ForecastWindows(torch.arange(101)[:selected, None], 40, 50, 5, 3)[0]
        self.assertEqual(origin, 40)
        torch.testing.assert_close(x[:, 0], torch.arange(35, 40))
        torch.testing.assert_close(y[:, 0], torch.arange(40, 43))

    def test_invalid_subset_arguments(self):
        for ratio in (0, 1.1, float("nan")):
            with self.assertRaisesRegex(ValueError, "data_ratio"):
                retained_row_count(100, ratio)
        with self.assertRaisesRegex(ValueError, "no rows"):
            retained_row_count(10, 0.01)
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            split_boundaries("ETTh1", None, 100, split_ratios=(0.7, 0.2, 0.2))
        with self.assertRaisesRegex(ValueError, "either"):
            split_boundaries("ETTh1", (60, 80, 100), 100, split_ratios=(0.7, 0.1, 0.2))
        with self.assertRaisesRegex(ValueError, "retained rows"):
            split_boundaries("ETTh1", (60, 80, 100), 80, subset=True)

    def test_named_datasets_resolve_paths_and_protocols(self):
        for name, relative_path, rows, cuts in (
            ("ETTm1", "ETT-small/ETTm1.csv", 69680, (34560, 46080, 57600)),
            ("Exchange", "exchange_rate/exchange_rate.csv", 7588, (5311, 6071, 7588)),
            ("PEMS04", "PEMS/PEMS04.npz", 16992, (10195, 13593, 16992)),
        ):
            with self.subTest(dataset=name):
                self.assertTrue(resolve_data_path(name, None).as_posix().endswith(relative_path))
                self.assertEqual(split_boundaries(name, None, rows), cuts)
        with self.assertRaisesRegex(ValueError, "univariate"):
            resolve_data_path("m4", None)

    def test_source_formats_without_timestamps(self):
        with TemporaryDirectory(dir=".") as folder:
            root = Path(folder)
            solar_path = root / "solar.txt"
            solar_path.write_text("1,2\n3,4\n", encoding="utf-8")
            pems_path = root / "pems.npz"
            np.savez(pems_path, data=np.array([[[1, 5], [2, 6]], [[3, 7], [4, 8]]]))
            for dataset, path in (("Solar", solar_path), ("PEMS04", pems_path)):
                with self.subTest(dataset=dataset):
                    values, timestamps, columns = load_dataset(dataset, path, "date", None)
                    np.testing.assert_array_equal(values, [[1, 2], [3, 4]])
                    self.assertIsNone(timestamps)
                    self.assertEqual(columns, ["0", "1"])
