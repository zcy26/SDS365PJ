"""Checks for the spin glass encoder and complete Q-network."""

import unittest
from itertools import product

import torch
from torch_geometric.data import Batch, Data

from spinglass.q_network import SpinGlassQNetwork, _SpinGlassEncoder, _SpinGlassMessagePassing


def _chain(node_feature_dim: int) -> Data:
    # Bonds 0--1 and 1--2 have strengths +2 and -3. Node features are
    # local stability and normalized counts after one flip with budget 3.
    return Data(
        x=torch.tensor([[2.0, 0.0], [-1.0, 1 / 3], [-3.0, 0.0]])[:, :node_feature_dim],
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
        edge_attr=torch.tensor([[2.0], [2.0], [-3.0], [-3.0]]),
    )


def _pair() -> Data:
    return Data(
        x=torch.tensor([[0.75, 0.0], [0.75, 0.5]]),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        edge_attr=torch.tensor([[0.75], [0.75]]),
    )


class SpinGlassMessagePassingTests(unittest.TestCase):
    def test_signed_messages_and_safe_row_normalization(self):
        layer = _SpinGlassMessagePassing(embedding_dim=2, eps_norm=0.5)
        with torch.no_grad():
            layer.neighbor_transform.weight.copy_(torch.tensor([[1.0, 0.0]]))
            layer.self_transform.weight.copy_(torch.tensor([[0.0, 1.0]]))
            layer.residual_transform.weight.copy_(
                torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, -1.0]])
            )

        # A negative bond makes the incoming messages [2, 0] and [-1, 0].
        # The third and fourth nodes are isolated, with sub-epsilon and zero norms.
        h = torch.tensor([[1.0, 0.0], [-2.0, 3.0], [0.0, 0.25], [0.0, 0.0]])
        edge_index = torch.tensor([[0, 1], [1, 0]])
        edge_attr = torch.tensor([[-1.0], [-1.0]])
        expected = torch.tensor([[1.0, 0.0], [0.0, -1.0], [0.0, -0.5], [0.0, 0.0]])
        torch.testing.assert_close(layer(h, edge_index, edge_attr), expected)


class SpinGlassEncoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_matches_dense_reference(self):
        adjacency = torch.tensor([[0.0, 2.0, 0.0], [2.0, 0.0, -3.0], [0.0, -3.0, 0.0]])
        eps_norm = 1e-6
        for node_feature_dim, num_layers, tie_weights in product((1, 2), (1, 2), (True, False)):
            with self.subTest(node_feature_dim=node_feature_dim, num_layers=num_layers, tie_weights=tie_weights):
                graph = _chain(node_feature_dim)
                encoder = _SpinGlassEncoder(node_feature_dim, 4, num_layers, eps_norm, tie_weights=tie_weights)
                layers = (encoder.message_passing,) * num_layers if tie_weights else encoder.message_passing
                with torch.no_grad():
                    expected = (graph.x @ encoder.input_transform.weight.T).relu()
                    for layer in layers:
                        neighbors = adjacency @ expected @ layer.neighbor_transform.weight.T
                        own = expected @ layer.self_transform.weight.T
                        update = torch.cat((neighbors, own), dim=1).relu()
                        residual = torch.cat((expected, update), dim=1) @ layer.residual_transform.weight.T
                        norms = residual.norm(dim=1, keepdim=True).clamp_min(eps_norm)
                        expected = residual / norms

                actual = encoder(graph)
                self.assertEqual(actual.shape, (3, 4))
                torch.testing.assert_close(actual, expected)

    def test_weight_shapes_match_sharing_mode(self):
        for num_layers, tie_weights in product((1, 3), (True, False)):
            with self.subTest(num_layers=num_layers, tie_weights=tie_weights):
                encoder = _SpinGlassEncoder(2, 4, num_layers, 1e-6, tie_weights=tie_weights)
                shapes = [tuple(parameter.shape) for parameter in encoder.parameters()]
                num_blocks = 1 if tie_weights else num_layers
                self.assertCountEqual(shapes, [(4, 2)] + [(2, 4), (2, 4), (4, 8)] * num_blocks)

    def test_batch_matches_separate_graphs_and_backpropagates(self):
        encoder = _SpinGlassEncoder(2, 4, 2, 1e-6)
        first = _chain(2)
        second = _pair()
        actual = encoder(Batch.from_data_list([first, second]))
        with torch.no_grad():
            expected = torch.cat((encoder(first), encoder(second)), dim=0)
        self.assertEqual(actual.shape, (5, 4))
        torch.testing.assert_close(actual, expected)

        actual[:, 0].sum().backward()
        for name, parameter in encoder.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_invalid_hyperparameters(self):
        valid = dict(node_feature_dim=2, embedding_dim=4, num_layers=2, eps_norm=1e-6)
        for name, value in (
            ("node_feature_dim", 0),
            ("embedding_dim", 3),
            ("num_layers", 0),
            ("tie_weights", "false"),
            ("eps_norm", 0.0),
            ("eps_norm", float("inf")),
        ):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                _SpinGlassEncoder(**(valid | {name: value}))


class SpinGlassQNetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_rejects_epsilon_underflow_and_overflow_in_normalization_dtype(self):
        for dtype, epsilon in ((torch.float32, 1e-50), (torch.float32, 1e40),
                               (torch.float16, 1e-12), (torch.float16, 1e5)):
            with self.subTest(dtype=dtype, epsilon=epsilon):
                graph = Data(x=torch.zeros(1, 1, dtype=dtype),
                             edge_index=torch.empty(2, 0, dtype=torch.long),
                             edge_attr=torch.empty(0, 1, dtype=dtype))
                model = SpinGlassQNetwork(1, 4, 2, epsilon).to(dtype)
                with self.assertRaisesRegex(ValueError, "eps_norm.*normalization dtype"):
                    model(graph)

    def test_epsilon_validation_tracks_dtype_conversion(self):
        graph = Data(x=torch.zeros(1, 1, dtype=torch.float64),
                     edge_index=torch.empty(2, 0, dtype=torch.long),
                     edge_attr=torch.empty(0, 1, dtype=torch.float64))
        model = SpinGlassQNetwork(1, 4, 2, 1e-50).double()
        torch.testing.assert_close(model(graph), torch.zeros(1, dtype=torch.float64))
        model.float()
        graph.x = graph.x.float()
        graph.edge_attr = graph.edge_attr.float()
        with self.assertRaisesRegex(ValueError, "eps_norm.*normalization dtype"):
            model(graph)

    def test_epsilon_validation_tracks_autocast_dtype(self):
        graph = Data(x=torch.zeros(1, 1),
                     edge_index=torch.empty(2, 0, dtype=torch.long),
                     edge_attr=torch.empty(0, 1))
        model = SpinGlassQNetwork(1, 4, 2, 1e-42)
        torch.testing.assert_close(model(graph), torch.zeros(1))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with self.assertRaisesRegex(ValueError, "eps_norm.*normalization dtype"):
                model(graph)

    def test_valid_epsilon_keeps_zero_rows_and_gradients_finite(self):
        for dtype, epsilon in ((torch.float32, 1e-6), (torch.float64, 1e-6),
                               (torch.float16, 1e-3)):
            with self.subTest(dtype=dtype):
                graph = Data(x=torch.zeros(1, 1, dtype=dtype),
                             edge_index=torch.empty(2, 0, dtype=torch.long),
                             edge_attr=torch.empty(0, 1, dtype=dtype))
                model = SpinGlassQNetwork(1, 4, 2, epsilon).to(dtype)
                scores = model(graph)
                torch.testing.assert_close(scores, torch.zeros_like(scores))
                scores.sum().backward()
                for parameter in model.parameters():
                    self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_rejects_malformed_edge_features_at_public_boundary(self):
        model = SpinGlassQNetwork(1, 4, 2, 1e-6)
        # E == d is the case where a flat edge tensor can silently broadcast.
        for shape in ((4,), (1, 4), (4, 2), (3, 1), (4, 1, 1)):
            for batched in (False, True):
                with self.subTest(shape=shape, batched=batched):
                    graph = _chain(1)
                    if batched:
                        graph = Batch.from_data_list([graph])
                    graph.edge_attr = torch.ones(shape)
                    with self.assertRaisesRegex(ValueError, "edge_attr.*shape"):
                        model(graph)
        graph = _chain(1)
        graph.edge_attr = None
        with self.assertRaisesRegex(ValueError, "edge_attr.*shape"):
            model(graph)

    def test_matches_hand_calculation(self):
        model = SpinGlassQNetwork(1, 2, 1, 1e-6)
        layer = model.encoder.message_passing
        with torch.no_grad():
            model.encoder.input_transform.weight.copy_(torch.tensor([[1.0], [-1.0]]))
            layer.neighbor_transform.weight.copy_(torch.tensor([[1.0, 1.0]]))
            layer.self_transform.weight.copy_(torch.tensor([[0.0, 1.0]]))
            layer.residual_transform.weight.copy_(
                torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
            )
            model.decoder.hidden1.weight.copy_(
                torch.tensor([[2.0, -0.25, 1.0, 0.0], [-2.5, 1.0, 0.0, 1.0]])
            )
            model.decoder.hidden2.weight.copy_(torch.tensor([[1.0, -4.0]]))
            model.decoder.output.weight.copy_(torch.tensor([[-2.0]]))

        # The normalized nodes are (1, 0), (0, 1), (0, 1), averaging to (1/3, 2/3).
        # The first hidden layer gives (1.5, 0), (0.5, 5/6), (0.5, 5/6).
        # The second yields 1.5, 0, 0. The linear output preserves the negative score.
        expected = torch.tensor([-3.0, 0.0, 0.0])
        torch.testing.assert_close(model(_chain(1)), expected)

    def test_parameter_count_matches_specification(self):
        for feature_dim, embedding_dim in ((1, 8), (2, 8), (2, 16)):
            for num_layers in (1, 3):
                with self.subTest(p=feature_dim, d=embedding_dim, K=num_layers):
                    model = SpinGlassQNetwork(feature_dim, embedding_dim, num_layers, 1e-6)
                    p, d = feature_dim, embedding_dim
                    parameters = list(model.parameters())
                    self.assertEqual(len(parameters), 7)
                    self.assertEqual(sum(weight.numel() for weight in parameters),
                                     (11 * d * d) // 2 + d * p + d // 2)
                    self.assertCountEqual(
                        [tuple(weight.shape) for weight in parameters],
                        [(d, p), (d // 2, d), (d // 2, d), (d, 2 * d),
                         (d, 2 * d), (d // 2, d), (1, d // 2)],
                    )

    def test_batch_matches_separate_graphs(self):
        model = SpinGlassQNetwork(2, 8, 2, 1e-6)
        first, second = _chain(2), _pair()
        with torch.no_grad():
            first_scores = model(first)
            second_scores = model(second)
            singleton_scores = model(Batch.from_data_list([first]))
            batch_scores = model(Batch.from_data_list([first, second]))

        self.assertEqual(first_scores.shape, (3,))
        self.assertEqual(batch_scores.shape, (5,))
        torch.testing.assert_close(singleton_scores, first_scores)
        torch.testing.assert_close(batch_scores, torch.cat((first_scores, second_scores)))

    def test_permutation_equivariance(self):
        model = SpinGlassQNetwork(2, 8, 2, 1e-6)
        graph = _chain(2)
        other_graph = _pair()
        order = torch.tensor([2, 0, 1])  # New row i corresponds to old row order[i].
        inverse_order = order.argsort()
        relabeled = Data(
            x=graph.x[order],
            edge_index=inverse_order[graph.edge_index],
            edge_attr=graph.edge_attr,
        )
        with torch.no_grad():
            original = model(Batch.from_data_list([graph, other_graph]))
            actual = model(Batch.from_data_list([relabeled, other_graph]))

        self.assertFalse(torch.allclose(original[:3], original[order]))
        expected = torch.cat((original[order], original[3:]))
        torch.testing.assert_close(actual, expected)

    def test_selected_scores_backpropagate_through_encoder_and_decoder(self):
        model = SpinGlassQNetwork(2, 8, 2, 1e-6)
        batch = Batch.from_data_list([_chain(2), _pair()])
        local_actions = torch.tensor([0, 1])
        scores = model(batch)[batch.ptr[:-1] + local_actions]
        loss = (scores - torch.tensor([1.0, -1.0])).square().mean()
        loss.backward()

        for name, weight in model.named_parameters():
            with self.subTest(weight=name):
                self.assertIsNotNone(weight.grad)
                self.assertTrue(torch.isfinite(weight.grad).all())
                self.assertTrue(torch.any(weight.grad != 0))


if __name__ == "__main__":
    unittest.main()
