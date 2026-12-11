import math

import torch
from torch import nn
from torch.nn import functional as F


class DSGL(nn.Module):
    """Build a graph for each patch. Row i contains the incoming weights for variable i."""

    def __init__(self, num_vars, patch_len, d_model, graph_layers, graph_lambda, temperature):
        super().__init__()
        if not 0 < graph_lambda < 0.5:
            raise ValueError("Require 0 < graph_lambda < 0.5.")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("graph_temperature must be finite and positive.")
        self.num_vars = num_vars
        self.patch_len = patch_len
        self.graph_lambda = graph_lambda
        self.temperature = temperature
        self.score_scale = math.sqrt(d_model)
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.register_buffer("diagonal", torch.eye(num_vars, dtype=torch.bool), persistent=False)
        if num_vars > 1:
            columns = torch.arange(num_vars).expand(num_vars, -1)
            columns = columns[~self.diagonal].reshape(num_vars, num_vars - 1)
            self.register_buffer("off_diagonal_columns", columns, persistent=False)
            self.threshold = nn.Sequential(nn.Linear(num_vars - 1, 8), nn.GELU(), nn.Linear(8, 1))
            nn.init.zeros_(self.threshold[-1].bias)
        self.layers = nn.ModuleList()
        for layer in range(graph_layers):
            input_dim = 1 if layer == 0 else d_model
            self.layers.append(nn.Linear(input_dim, d_model, bias=False))

    def adjacency(self, topology, local):
        if self.num_vars == 1:
            return local
        columns = self.off_diagonal_columns.expand(*topology.shape[:-1], -1)
        row_scores = topology.gather(-1, columns)
        threshold = self.threshold(row_scores).sigmoid()
        margin = topology - threshold
        hard = (margin > 0).to(topology.dtype)
        if self.training:
            soft = (margin / self.temperature).sigmoid()
            # The sigmoid supplies a gradient for the binary mask.
            hard = hard + (soft - soft.detach())
        gate = torch.where(self.diagonal, 1.0, topology * hard)
        return gate * local

    def propagate(self, patches, adjacency):
        degree = adjacency.sum(dim=-1, keepdim=True)
        min_degree = max(1e-8, torch.finfo(adjacency.dtype).tiny)
        weights = adjacency / degree.clamp_min(min_degree)
        # Use a self-loop when the row cannot be normalized safely.
        weights = torch.where(degree < min_degree, self.diagonal.to(weights.dtype), weights)
        # All time steps in a patch share the same adjacency matrix.
        features = patches.transpose(-1, -2).unsqueeze(-1)  # [B, P, F, s, 1]
        for layer in self.layers:
            neighbors = (weights @ features.flatten(-2)).reshape_as(features)
            features = layer(neighbors).relu()
        return features.transpose(-3, -2)  # [B, P, s, F, d]

    def forward(self, representations, collect_graph_stats=False):
        outputs = []
        graph_stats = []
        for z in representations:
            batch_size, length, num_vars = z.shape
            patches = z.reshape(batch_size, length // self.patch_len, self.patch_len, num_vars)
            nodes = self.patch_embed(patches.transpose(-1, -2))
            queries = self.query(nodes)
            keys = self.key(nodes)
            local = (queries @ keys.transpose(-1, -2) / self.score_scale).sigmoid()

            # The absolute correlation prior spans the entire scale.
            centered = z - z.mean(dim=1, keepdim=True)
            normalized = F.normalize(centered, p=2, dim=1, eps=1e-6)
            prior = (normalized.transpose(-1, -2) @ normalized).abs().clamp_max(1.0)
            topology = (1.0 - self.graph_lambda) * prior.unsqueeze(1) + self.graph_lambda * local
            adjacency = self.adjacency(topology, local)
            features = self.propagate(patches, adjacency)
            outputs.append(features.reshape(batch_size, length, num_vars, -1))
            if collect_graph_stats:
                with torch.no_grad():
                    degrees = ((adjacency > 0) & ~self.diagonal).sum(dim=-1)
                    graph_stats.append(torch.stack((degrees.sum(), (degrees == 0).sum(),
                                                    degrees.new_tensor(degrees.numel()))))
        return outputs, graph_stats
