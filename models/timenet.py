from torch import nn

from models.dsgl import DSGL
from models.mshe import MSHE
from models.pfe import PFE


class TimeNet(nn.Module):
    """Map a history window [batch, history, variables] to a forecast window."""

    def __init__(self, seq_len, pred_len, num_vars, num_scales, patch_len,
                 d_model, n_heads, moving_avg, projection_window,
                 graph_layers, graph_lambda, graph_temperature, history_skip=False,
                 joint_attention="full"):
        super().__init__()
        if min(seq_len, pred_len, num_vars, num_scales, patch_len, projection_window, graph_layers) < 1:
            raise ValueError("Sequence, scale, Patch, window, variable and layer counts must be positive.")
        if d_model < 1 or n_heads < 1 or d_model % n_heads:
            raise ValueError("d_model must be positive and divisible by a positive n_heads.")
        if moving_avg < 1 or moving_avg % 2 == 0:
            raise ValueError("moving_avg must be positive and odd.")
        for m in range(num_scales):
            length = seq_len // (2 ** m)
            if length == 0 or length % patch_len:
                raise ValueError("Each scale must have a positive length divisible by patch_len.")
        self.seq_len = seq_len
        self.num_vars = num_vars
        self.mshe = MSHE(num_scales, moving_avg, projection_window)
        self.dsgl = DSGL(num_vars, patch_len, d_model, graph_layers, graph_lambda, graph_temperature)
        self.pfe = PFE(seq_len, pred_len, num_vars, num_scales, d_model, n_heads, joint_attention)
        self.history_projection = None
        if history_skip:
            self.history_projection = nn.Linear(seq_len, pred_len, bias=False)
            # Begin with a persistence forecast when the history skip is enabled.
            nn.init.zeros_(self.history_projection.weight)
            nn.init.zeros_(self.pfe.head.weight)
            nn.init.zeros_(self.pfe.head.bias)

    def forward(self, history, return_stages=False, collect_graph_stats=False):
        """Return [batch, horizon, variables], plus stage outputs or graph counts on request."""
        if history.ndim != 3 or history.shape[1:] != (self.seq_len, self.num_vars):
            raise ValueError("Expected history shaped [B, seq_len, num_vars].")
        baseline = None
        if self.history_projection is not None:
            last_observed = history[:, -1:, :]
            history = history - last_observed
            temporal_skip = self.history_projection(history.transpose(1, 2)).transpose(1, 2)
            baseline = last_observed + temporal_skip
        representations = self.mshe(history)
        graph_features, graph_stats = self.dsgl(representations, collect_graph_stats)
        forecast, intermediate = self.pfe(history, representations, graph_features, return_stages)
        if baseline is not None:
            forecast = forecast + baseline
            intermediate = [prediction + baseline for prediction in intermediate]
        if return_stages or collect_graph_stats:
            return forecast, intermediate, graph_stats
        return forecast
