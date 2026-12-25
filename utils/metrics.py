import torch


class ForecastMetrics:
    """Accumulate per-variable errors for standardized and original-unit scores."""

    def __init__(self, scale, device):
        self.scale = torch.as_tensor(scale, dtype=torch.float64, device=device)
        self.squared = torch.zeros_like(self.scale)
        self.absolute = torch.zeros_like(self.scale)
        self.count = 0

    def update(self, pred, true):
        error = pred.detach().double() - true.detach().double()
        self.squared += error.square().sum(dim=(0, 1))
        self.absolute += error.abs().sum(dim=(0, 1))
        self.count += pred.shape[0] * pred.shape[1]

    def compute(self, columns=None):
        mse = self.squared / self.count
        mae = self.absolute / self.count
        overall_mse = mse.mean().item()
        result = {"mae": mae.mean().item(), "mse": overall_mse, "rmse": overall_mse ** 0.5}
        if columns is None:
            return result
        original_mse = (mse * self.scale.square()).tolist()
        original_mae = (mae * self.scale).tolist()
        per_variable = {}
        for index, name in enumerate(columns):
            per_variable[name] = {"mae": original_mae[index], "mse": original_mse[index],
                                  "rmse": original_mse[index] ** 0.5}
        result["original_scale_by_variable"] = per_variable
        return result
