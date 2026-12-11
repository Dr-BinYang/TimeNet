# TimeNet

TimeNet is a PyTorch model for multivariate time series forecasting. Given a history window, it learns dependencies across time scales and variables to predict a fixed forecast horizon.

## Model

| Module | Role |
| --- | --- |
| [Multi-Scale Historical Evolution (MSHE)](models/mshe.py) | Decomposes history at several resolutions and exchanges seasonal and trend information between scales. |
| [Dynamic Sparse Graph Learning (DSGL)](models/dsgl.py) | Builds a sparse graph for each historical patch to model interactions between variables. |
| [Progressive Future Evolution (PFE)](models/pfe.py) | Retrieves temporal and graph features from coarse to fine to refine the forecast. |

[models/timenet.py](models/timenet.py) connects the three modules. It takes a tensor of shape `[batch, history, variables]` and returns `[batch, horizon, variables]`.

## Quick start

From the repository root, install the dependencies and prepare ETTh1. The example uses Python 3.11 and PyTorch 2.7.0.

```bash
python -m pip install -r requirements.txt
python Datasets/ETTh1/download.py
python Datasets/ETTh1/preprocess.py
python run.py --no-visualize
python run.py --mode test --no-visualize
```

The default run uses ETTh1 with 96 history steps and a 96-step forecast. Use `--dataset` to select another benchmark and `--pred_len` to change the horizon. Run `python run.py --help` for all options.

| Setting | Default |
| --- | --- |
| History / forecast length | 96 / 96 |
| History scales / patch length | 4 / 6 |
| Hidden width / attention heads | 256 / 4 |
| Moving-average / direction-correction windows | 5 / 5 |
| Graph layers / score mix / temperature | 2 / 0.25 / 0.1 |
| History skip | Enabled |
| Optimizer / loss | Adam / MSE |
| Epochs / learning rate / gradient clipping | 300 / 0.001 / 1.0 |
| Batch size / seed | 16 (4 for Traffic and PEMS07) / 42 |

## Datasets

The [dataset guide](Datasets/README.md) lists benchmark statistics and preparation steps. The [benchmark download list](Datasets/README.md#benchmark-downloads) shows the full URL for each of the 14 datasets.

## Evaluation

[data_provider/data.py](data_provider/data.py) creates chronological splits and fits standardization on the training split. [trainer.py](trainer.py) selects the checkpoint with the lowest validation MSE and reports MSE, MAE, and RMSE on all splits. Evaluation restores the saved model configuration and data statistics.

For the default run, the selected checkpoint is saved to `outputs/etth1/train/weights/pred_96/best.pt` and the final training metrics to `outputs/etth1/train/metrics/pred_96/metrics.json`. Standalone evaluation writes to `outputs/etth1/test/`. Use `--checkpoint` to evaluate a specific file.

## Tests

```bash
python -m unittest discover -s tests -p "test_timenet.py"
```

To run the full suite, prepare ETTh1 and ETTh2 first, then run `python -m unittest discover -s tests`.
