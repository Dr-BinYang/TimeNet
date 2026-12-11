from unittest import TestCase

import torch

from models.dsgl import DSGL
from models.mshe import common_direction
from models.pfe import bidirectional_weights
from models.timenet import TimeNet
from utils.metrics import ForecastMetrics


class ModelTests(TestCase):

    def test_direction_correction(self):
        series = torch.tensor([[[0.0], [1.0], [2.0]]], requires_grad=True)
        same = common_direction(series, series, 4)
        torch.testing.assert_close(same, series)
        for opposite in (-series, torch.zeros_like(series)):
            torch.testing.assert_close(common_direction(series, opposite, 4), torch.zeros_like(series))
        same.sum().backward()
        self.assertTrue(torch.isfinite(series.grad).all())

    def test_bf16_joint_attention_keeps_full_model_weights(self):
        torch.manual_seed(15)
        full = TimeNet(12, 5, 51, 2, 3, 8, 2, 5, 5, 1, 0.25, 0.1)
        mixed = TimeNet(12, 5, 51, 2, 3, 8, 2, 5, 5, 1, 0.25, 0.1,
                         joint_attention="bf16")
        mixed.load_state_dict(full.state_dict())
        history = torch.randn(2, 12, 51)
        torch.testing.assert_close(mixed(history), full(history), rtol=0, atol=0)

    def test_bidirectional_normalization(self):
        scores = torch.randn(2, 3, 5, 7, requires_grad=True)
        expected = scores.softmax(dim=-1) * scores.softmax(dim=-2)
        expected = expected / expected.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(bidirectional_weights(scores), expected)
        weights = bidirectional_weights(scores * 1e4)
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 3, 5))
        weights.square().sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_invalid_graph_temperature_is_rejected(self):
        for temperature in (float("inf"), float("nan"), 0.0, -0.1):
            with self.subTest(temperature=temperature):
                with self.assertRaisesRegex(ValueError, "graph_temperature"):
                    DSGL(3, 2, 4, 1, 0.25, temperature)

    def test_hard_topology_and_threshold_gradient(self):
        graph = DSGL(3, 2, 4, 1, 0.25, 0.1)
        with torch.no_grad():
            for param in graph.threshold.parameters():
                param.zero_()
        scores = torch.tensor([[[[0.0, 0.6, 0.5], [0.1, 0.0, 0.2], [0.9, 0.8, 0.0]]]])
        local = torch.full_like(scores, 0.8)
        adjacency = graph.adjacency(scores, local)
        expected = torch.eye(3).reshape(1, 1, 3, 3)
        for i in range(3):
            row = scores[0, 0, i]
            k = int((row > 0.5).sum())
            if k > 0:
                neighbors = row.topk(k).indices
                expected[0, 0, i, neighbors] = row[neighbors]
        torch.testing.assert_close(adjacency, expected * local)
        optimizer = torch.optim.SGD(graph.parameters(), lr=0.1)
        bias = graph.threshold[-1].bias
        before = bias.detach().clone()
        adjacency.sum().backward()
        self.assertGreater(bias.grad.abs().item(), 0.0)
        graph.eval()
        torch.testing.assert_close(graph.adjacency(scores, local), adjacency)
        optimizer.step()
        self.assertFalse(torch.equal(bias, before))

    def test_graph_receives_by_row(self):
        graph = DSGL(2, 1, 1, 1, 0.25, 0.1)
        with torch.no_grad():
            graph.layers[0].weight.fill_(1)
        adjacency = torch.tensor([[[[0.5, 0.5], [0.0, 1.0]]]])
        patch = torch.tensor([[[[2.0, 8.0]]]])
        torch.testing.assert_close(graph.propagate(patch, adjacency).squeeze(-1),
                                   torch.tensor([[[[5.0, 8.0]]]]))

    def test_packed_message_passing_matches_per_step_aggregation(self):
        torch.manual_seed(3)
        graph = DSGL(5, 3, 4, 2, 0.25, 0.1)
        patches = torch.randn(2, 3, 3, 5, requires_grad=True)
        adjacency = torch.rand(2, 3, 5, 5, requires_grad=True)
        row_weights = adjacency / adjacency.sum(dim=-1, keepdim=True)
        expected = patches.unsqueeze(-1)
        for layer in graph.layers:
            expected = layer(row_weights.unsqueeze(2) @ expected).relu()

        actual = graph.propagate(patches, adjacency)
        torch.testing.assert_close(actual, expected)
        inputs = (patches, adjacency, graph.layers[0].weight, graph.layers[1].weight)
        actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
        expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_full_forecaster_shapes_and_backpropagation(self):
        torch.manual_seed(7)
        model = TimeNet(25, 7, 3, 3, 1, 8, 2, 5, 5, 2, 0.25, 0.1)
        history = torch.randn(2, 25, 3)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        before = model.pfe.head.weight.detach().clone()
        forecast, stages, counts = model(history, return_stages=True, collect_graph_stats=True)
        self.assertEqual(forecast.shape, (2, 7, 3))
        self.assertEqual(len(stages), 2)
        self.assertEqual(len(counts), 3)
        loss = forecast.square().mean() + stages[0].square().mean()
        loss.backward()
        for module in (model.mshe, model.dsgl, model.pfe):
            grads = [parameter.grad for parameter in module.parameters()]
            self.assertTrue(all(grad is not None and torch.isfinite(grad).all() for grad in grads))
            self.assertTrue(any(grad.abs().sum() > 0 for grad in grads))
        optimizer.step()
        self.assertFalse(torch.equal(model.pfe.head.weight, before))
        self.assertFalse(torch.equal(model(history), forecast))

    def test_single_variable_and_single_scale(self):
        model = TimeNet(6, 3, 1, 1, 3, 8, 2, 5, 5, 1, 0.25, 0.1)
        forecast, stages, counts = model(torch.ones(2, 6, 1), True, True)
        self.assertEqual(forecast.shape, (2, 3, 1))
        self.assertEqual(stages, [])
        self.assertEqual(counts[0].tolist(), [0, 4, 4])

    def test_history_skip_starts_at_persistence_and_learns_corrections(self):
        torch.manual_seed(9)
        model = TimeNet(12, 5, 3, 2, 3, 8, 2, 5, 5, 1, 0.25, 0.1, history_skip=True)
        history = torch.randn(2, 12, 3)
        forecast, stages, _ = model(history, return_stages=True)
        expected = history[:, -1:, :].expand_as(forecast)
        torch.testing.assert_close(forecast, expected)
        torch.testing.assert_close(stages[0], expected)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        (forecast - torch.randn_like(forecast)).square().mean().backward()
        self.assertGreater(model.history_projection.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.pfe.head.weight.grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(model(history), expected))
        offset = torch.tensor([[[2.0, -1.0, 0.5]]])
        torch.testing.assert_close(model(history + offset), model(history) + offset)

        optimizer.zero_grad(set_to_none=True)
        model(history).square().mean().backward()
        for module in (model.mshe, model.dsgl, model.pfe):
            gradients = [parameter.grad for parameter in module.parameters()]
            self.assertTrue(all(grad is not None and torch.isfinite(grad).all() for grad in gradients))
            self.assertTrue(any(grad.abs().sum() > 0 for grad in gradients))

    def test_double_precision_forecast_preserves_dtype(self):
        model = TimeNet(12, 5, 2, 3, 1, 8, 2, 5, 5, 1, 0.25, 0.1).double()
        history = torch.randn(2, 12, 2, dtype=torch.float64, requires_grad=True)
        forecast = model(history)
        self.assertEqual(forecast.dtype, torch.float64)
        forecast.square().mean().backward()
        self.assertTrue(torch.isfinite(history.grad).all())

    def test_metrics_weight_windows_and_use_original_units(self):
        metrics = ForecastMetrics([2], torch.device("cpu"))
        metrics.update(torch.ones(2, 1, 1), torch.zeros(2, 1, 1))
        metrics.update(torch.full((1, 1, 1), 2.0), torch.zeros(1, 1, 1))
        scores = metrics.compute(["OT"])
        self.assertAlmostEqual(scores["mae"], 4 / 3)
        self.assertEqual(scores["mse"], 2.0)
        self.assertAlmostEqual(scores["rmse"], 2 ** 0.5)
        self.assertAlmostEqual(scores["original_scale_by_variable"]["OT"]["mae"], 8 / 3)
        self.assertEqual(scores["original_scale_by_variable"]["OT"]["mse"], 8.0)
        self.assertAlmostEqual(scores["original_scale_by_variable"]["OT"]["rmse"], 8 ** 0.5)

    def test_pooled_rmse_is_root_of_pooled_mse(self):
        metrics = ForecastMetrics([1, 1], torch.device("cpu"))
        metrics.update(torch.tensor([[[0.0, 2.0]]]), torch.zeros(1, 1, 2))
        scores = metrics.compute()
        self.assertEqual(scores["mse"], 2.0)
        self.assertAlmostEqual(scores["rmse"], 2 ** 0.5)
