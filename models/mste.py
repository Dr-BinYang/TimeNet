import torch
from torch import nn
from torch.nn import functional as F


def local_sum(values, window):
    channels_first = values.transpose(1, 2)
    padded = F.pad(channels_first, (window - 1, 0))
    return F.avg_pool1d(padded, window, stride=1).transpose(1, 2) * window


def common_direction(seasonal_delta, trend_delta, window):
    # Accumulate local dot products in float32 for half-precision inputs.
    seasonal = seasonal_delta
    trend = trend_delta
    if seasonal.dtype in (torch.float16, torch.bfloat16):
        seasonal = seasonal.float()
        trend = trend.float()
    dot = local_sum(seasonal * trend, window).relu()
    seasonal_energy = local_sum(seasonal.square(), window) + 1e-6
    trend_energy = local_sum(trend.square(), window) + 1e-6
    correction = 0.5 * (dot / trend_energy * trend + dot / seasonal_energy * seasonal)
    return correction.to(seasonal_delta.dtype)


def gated_increment(target, mapped, gate):
    gate_input = torch.stack((target, mapped, (target - mapped).abs()), dim=-1)
    strength = gate(gate_input).squeeze(-1).sigmoid()
    return strength * mapped


class MSTE(nn.Module):
    """Multi-Scale Temporal Evolution (MSTE).

    Pass seasonal changes from fine to coarse scales and trend changes from
    coarse to fine scales. Return the representations finest first.
    """

    def __init__(self, num_scales, moving_avg, projection_window):
        super().__init__()
        self.num_scales = num_scales
        self.moving_avg = moving_avg
        self.projection_window = projection_window
        self.seasonal_maps = nn.ModuleList()
        self.seasonal_gates = nn.ModuleList()
        self.trend_gates = nn.ModuleList()
        for _ in range(num_scales - 1):
            self.seasonal_maps.append(nn.Conv1d(1, 1, kernel_size=2, stride=2, bias=False))
            self.seasonal_gates.append(nn.Sequential(nn.Linear(3, 8), nn.GELU(), nn.Linear(8, 1)))
            self.trend_gates.append(nn.Sequential(nn.Linear(3, 8), nn.GELU(), nn.Linear(8, 1)))

    def forward(self, history):
        scales = [history.transpose(1, 2)]
        for _ in range(1, self.num_scales):
            scales.append(F.avg_pool1d(scales[-1], kernel_size=2, stride=2))

        seasonal = []
        trend = []
        pad = self.moving_avg // 2
        for scale in scales:
            padded = F.pad(scale, (pad, pad), mode="replicate")
            trend_scale = F.avg_pool1d(padded, self.moving_avg, stride=1)
            trend.append(trend_scale.transpose(1, 2))
            seasonal.append((scale - trend_scale).transpose(1, 2))

        seasonal_deltas = [torch.zeros_like(seasonal[0])]
        enhanced = seasonal[0]
        for m in range(1, self.num_scales):
            batch_size, length, num_vars = enhanced.shape
            # Fold variables into the batch to share the filter across series.
            source = enhanced.transpose(1, 2).reshape(batch_size * num_vars, 1, length)
            mapped = self.seasonal_maps[m - 1](source)
            mapped = mapped.reshape(batch_size, num_vars, -1).transpose(1, 2)
            delta = gated_increment(seasonal[m], mapped, self.seasonal_gates[m - 1])
            seasonal_deltas.append(delta)
            enhanced = seasonal[m] + delta

        trend_deltas = [None] * self.num_scales
        trend_deltas[-1] = torch.zeros_like(trend[-1])
        enhanced = trend[-1]
        for m in range(self.num_scales - 2, -1, -1):
            mapped = F.interpolate(enhanced.transpose(1, 2), scale_factor=2,
                                   mode="linear", align_corners=False)
            # Downsampling drops the last step when the finer scale has odd length.
            if mapped.size(-1) < trend[m].size(1):
                mapped = F.pad(mapped, (0, 1), mode="replicate")
            delta = gated_increment(trend[m], mapped.transpose(1, 2), self.trend_gates[m])
            trend_deltas[m] = delta
            enhanced = trend[m] + delta

        representations = []
        for m, scale in enumerate(scales):
            seasonal_delta = seasonal_deltas[m]
            trend_delta = trend_deltas[m]
            fused = scale.transpose(1, 2) + seasonal_delta + trend_delta
            if 0 < m < self.num_scales - 1:
                # Both paths contribute at interior scales. Subtract their shared component.
                fused = fused - common_direction(seasonal_delta, trend_delta, self.projection_window)
            representations.append(fused)
        return representations
