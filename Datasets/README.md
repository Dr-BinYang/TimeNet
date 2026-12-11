# Datasets

See [Benchmark downloads](#benchmark-downloads) for the exact files used by the preparation scripts.

## Dataset index

| Dataset (`--dataset`) | Variables | Total time steps | Interval | Original source | Benchmark download | Scripts | Prepared path under `Datasets/` |
|---|---:|---:|---|---|---|---|---|
| Weather | 21 | 52,696 | 10 min | [MPI-BGC Weather Station][weather] | [Benchmark CSV](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/weather/weather.csv) | [`weather/`](weather/) | `weather/weather.csv` |
| Solar | 137 | 52,560 | 10 min | [Solar-Energy data release][solar] | [Benchmark GZIP](https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/solar-energy/solar_AL.txt.gz) | [`solar/`](solar/) | `solar/solar_AL.txt` |
| Electricity | 321 | 26,304 | 1 h | [UCI ElectricityLoadDiagrams][uci] | [Benchmark CSV](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/electricity/electricity.csv) | [`electricity/`](electricity/) | `electricity/electricity.csv` |
| Traffic | 862 | 17,544 | 1 h | [Caltrans PeMS][caltrans] | [Benchmark CSV](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/traffic/traffic.csv) | [`traffic/`](traffic/) | `traffic/traffic.csv` |
| Exchange_rate | 8 | 7,588 | 1 day | [Exchange Rate data release][exchange] | [Benchmark CSV](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/exchange_rate/exchange_rate.csv) | [`exchange_rate/`](exchange_rate/) | `exchange_rate/exchange_rate.csv` |
| ETTh1 | 7 | 17,420 | 1 h | [ETDataset][ett] | [ETDataset CSV](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv) | [`ETTh1/`](ETTh1/) | `ETT-small/ETTh1.csv` |
| ETTh2 | 7 | 17,420 | 1 h | [ETDataset][ett] | [ETDataset CSV](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv) | [`ETTh2/`](ETTh2/) | `ETT-small/ETTh2.csv` |
| ETTm1 | 7 | 69,680 | 15 min | [ETDataset][ett] | [ETDataset CSV](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv) | [`ETTm1/`](ETTm1/) | `ETT-small/ETTm1.csv` |
| ETTm2 | 7 | 69,680 | 15 min | [ETDataset][ett] | [ETDataset CSV](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv) | [`ETTm2/`](ETTm2/) | `ETT-small/ETTm2.csv` |
| Illness | 7 | 966 | 1 week | [CDC FluView][cdc] | [Benchmark CSV](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/illness/national_illness.csv) | [`illness/`](illness/) | `illness/national_illness.csv` |
| PEMS03 | 358 | 26,208 | 5 min | [Caltrans PeMS][caltrans] | [Benchmark NPZ](https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS03.npz) | [`PEMS03/`](PEMS03/) | `PEMS/PEMS03.npz` |
| PEMS04 | 307 | 16,992 | 5 min | [Caltrans PeMS][caltrans] | [Benchmark NPZ](https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS04.npz) | [`PEMS04/`](PEMS04/) | `PEMS/PEMS04.npz` |
| PEMS07 | 883 | 28,224 | 5 min | [Caltrans PeMS][caltrans] | [Benchmark NPZ](https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS07.npz) | [`PEMS07/`](PEMS07/) | `PEMS/PEMS07.npz` |
| PEMS08 | 170 | 17,856 | 5 min | [Caltrans PeMS][caltrans] | [Benchmark NPZ](https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS08.npz) | [`PEMS08/`](PEMS08/) | `PEMS/PEMS08.npz` |

The Weather loader preserves repeated timestamps, sampling gaps, and row order. For PeMS, TimeNet uses feature 0 of the benchmark array as traffic flow.

## Benchmark downloads

| Dataset | Download URL |
| --- | --- |
| Weather | <https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/weather/weather.csv> |
| Solar | <https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/solar-energy/solar_AL.txt.gz> |
| Electricity | <https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/electricity/electricity.csv> |
| Traffic | <https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/traffic/traffic.csv> |
| Exchange_rate | <https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/exchange_rate/exchange_rate.csv> |
| ETTh1 | <https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv> |
| ETTh2 | <https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv> |
| ETTm1 | <https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv> |
| ETTm2 | <https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv> |
| Illness | <https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/illness/national_illness.csv> |
| PEMS03 | <https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS03.npz> |
| PEMS04 | <https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS04.npz> |
| PEMS07 | <https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS07.npz> |
| PEMS08 | <https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS08.npz> |

## Prepare a dataset

After installing the dependencies, run the download and preprocessing scripts from the repository root.

```bash
python Datasets/ETTh1/download.py
python Datasets/ETTh1/preprocess.py
```

The downloader saves the source under `Datasets/<script-folder>/raw/`. Preprocessing validates it and writes the prepared file to the path in the table.

### Use an existing download

Use `--source` for a local file. The scripts also accept ZIP archives containing the benchmark, and the Solar script accepts GZIP.

```bash
python Datasets/PEMS04/preprocess.py --source PEMS04.npz
```

Existing prepared files are validated and reused. Pass `--force` to replace a file after validation, or use `--output-dir` to prepare data under a different root.

Download and use the datasets under the terms provided by their original publishers and benchmark distributors.

[ett]: https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small
[uci]: https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
[exchange]: https://github.com/laiguokun/multivariate-time-series-data/tree/master/exchange_rate
[cdc]: https://gis.cdc.gov/grasp/fluview/FluPortalDashboard.html
[caltrans]: https://pems.dot.ca.gov/
[weather]: https://www.bgc-jena.mpg.de/wetter/
[solar]: https://github.com/laiguokun/multivariate-time-series-data/tree/master/solar-energy
