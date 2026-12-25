import math
from contextlib import nullcontext

import torch
from torch import nn


def bidirectional_weights(scores):
    """Combine the two alignment directions and normalize over history."""
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    reverse_partition = torch.logsumexp(scores, dim=-2, keepdim=True)
    # The history-axis normalizer is constant across this final softmax.
    return (2.0 * scores - reverse_partition).softmax(dim=-1)


class RetrievalStage(nn.Module):
    """Align one scale of history to the future state [B, T, F, d]."""

    def __init__(self, d_model, n_heads, joint_attention="full"):
        super().__init__()
        self.score_scale = math.sqrt(d_model)
        self.temporal_embed = nn.Linear(1, d_model)
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.joint_attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.retrieval_norm = nn.LayerNorm(d_model)
        self.update_norm = nn.LayerNorm(d_model)
        self.use_bf16_attention = joint_attention == "bf16"

    def forward(self, state, z, h):
        batch_size, pred_len, num_vars, d_model = state.shape
        temporal = self.temporal_embed(z.unsqueeze(-1)).transpose(1, 2)
        relation = h.transpose(1, 2)
        queries = self.query(state.transpose(1, 2))
        keys = self.key(temporal)
        scores = queries @ keys.transpose(-1, -2) / self.score_scale
        weights = bidirectional_weights(scores).to(temporal.dtype)
        aligned_z = (weights @ temporal).transpose(1, 2)
        aligned_h = (weights @ relation).transpose(1, 2)

        temporal_tokens = aligned_z.reshape(batch_size * pred_len, num_vars, d_model)
        joint_tokens = torch.cat((aligned_z, aligned_h), dim=2)
        joint_tokens = joint_tokens.reshape(batch_size * pred_len, 2 * num_vars, d_model)
        # Each temporal token attends to both temporal and graph features.
        precision = nullcontext()
        if self.use_bf16_attention and temporal_tokens.is_cuda and temporal_tokens.dtype == torch.float32:
            precision = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        with precision:
            retrieved, _ = self.joint_attention(temporal_tokens, joint_tokens, joint_tokens,
                                                need_weights=False)
        retrieved = retrieved.to(aligned_z.dtype)
        candidate = self.retrieval_norm(aligned_z + retrieved.reshape_as(state))
        return self.update_norm(state + candidate)


class PFE(nn.Module):
    """Refine the forecast by retrieving history from the coarsest scale to the finest."""

    def __init__(self, seq_len, pred_len, num_vars, num_scales, d_model, n_heads, joint_attention="full"):
        super().__init__()
        if joint_attention not in ("full", "bf16"):
            raise ValueError("joint_attention must be 'full' or 'bf16'.")
        self.history_embed = nn.Linear(1, d_model)
        self.history_position = nn.Parameter(torch.empty(seq_len, d_model))
        self.future_position = nn.Parameter(torch.empty(pred_len, d_model))
        self.channel_embed = nn.Parameter(torch.empty(num_vars, d_model))
        for embedding in (self.history_position, self.future_position, self.channel_embed):
            nn.init.normal_(embedding, std=0.02)
        self.initial_attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.initial_norm = nn.LayerNorm(d_model)
        self.stages = nn.ModuleList()
        for _ in range(num_scales):
            self.stages.append(RetrievalStage(d_model, n_heads, joint_attention))
        self.head = nn.Linear(d_model, 1)

    def initialize(self, history):
        batch_size, seq_len, num_vars = history.shape
        pred_len, d_model = self.future_position.shape
        embedded = self.history_embed(history.unsqueeze(-1))
        embedded = embedded + self.history_position[None, :, None, :]
        keys = embedded.transpose(1, 2).reshape(batch_size * num_vars, seq_len, d_model)
        query = self.channel_embed[:, None, :] + self.future_position[None, :, :]
        query = query.unsqueeze(0).expand(batch_size, -1, -1, -1)
        query = query.reshape(batch_size * num_vars, pred_len, d_model)
        context, _ = self.initial_attention(query, keys, keys, need_weights=False)
        state = self.initial_norm(query + context)
        return state.reshape(batch_size, num_vars, pred_len, d_model).transpose(1, 2)

    def forward(self, history, representations, graph_features, return_stages=False):
        state = self.initialize(history)
        intermediate = []
        for r, stage in enumerate(self.stages):
            m = len(self.stages) - 1 - r
            state = stage(state, representations[m], graph_features[m])
            if return_stages and m > 0:
                intermediate.append(self.head(state).squeeze(-1))
        return self.head(state).squeeze(-1), intermediate
