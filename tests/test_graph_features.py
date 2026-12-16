"""Tests for converting raw spin glass states to PyG graphs."""

import unittest

import torch
from torch_geometric.data import Batch

from spinglass.graph_features import build_graph_data
from spinglass.q_network import SpinGlassQNetwork


class GraphFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.couplings = torch.tensor([2.0, -3.0, -0.5], dtype=torch.float64)
        self.spins = torch.tensor([1, -1, 1, 1])
        # Normalized flip counts for a budget of four, followed by two
        # arbitrary caller-defined columns in a different dtype from couplings.
        self.extra_features = torch.tensor(
            [[0.5, 3.0, -2.0], [0.25, -1.0, 5.0], [0.0, 7.0, 1.0], [0.0, 2.0, -4.0]],
            dtype=torch.float32,
        )
        self.bonds = torch.tensor([[1, 1, 2], [0, 2, 0]], dtype=torch.int32)

    def build_graph(self, additional_node_features=None):
        return build_graph_data(
            self.couplings, self.spins, self.bonds,
            additional_node_features=additional_node_features,
        )

    def test_signed_features_and_node_order_for_variable_feature_widths(self):
        # Positive and negative couplings change sign on opposite-spin bonds.
        # The negative coupling on the equal-spin bond retains its sign.
        expected_edges = torch.tensor([[1, 1, 2, 0, 2, 0], [0, 2, 0, 1, 1, 2]])
        expected_weights = torch.tensor([[-2.0], [3.0], [-0.5]] * 2, dtype=torch.float64)
        expected_nodes = torch.tensor(
            [[-2.5, 0.5, 3.0, -2.0], [1.0, 0.25, -1.0, 5.0],
             [2.5, 0.0, 7.0, 1.0], [0.0, 0.0, 2.0, -4.0]], dtype=torch.float64,
        )
        for p, extra in ((1, None), (1, self.extra_features[:, :0]),
                         (2, self.extra_features[:, :1]), (4, self.extra_features)):
            with self.subTest(node_feature_dim=p, supplied=extra is not None):
                graph = self.build_graph(extra)
                self.assertEqual(graph.num_nodes, 4)  # Includes the isolated final node.
                torch.testing.assert_close(graph.edge_index, expected_edges)
                torch.testing.assert_close(graph.edge_attr, expected_weights)
                torch.testing.assert_close(graph.x, expected_nodes[:, :p])

    def test_inputs_are_unchanged_and_graph_owns_its_features(self):
        inputs = (self.couplings, self.spins, self.extra_features, self.bonds)
        before = [tensor.clone() for tensor in inputs]
        graph = self.build_graph(self.extra_features)
        graph_tensors = (graph.x, graph.edge_index, graph.edge_attr)
        built = [tensor.clone() for tensor in graph_tensors]
        for tensor, original in zip(inputs, before):
            torch.testing.assert_close(tensor, original)
            tensor.zero_()
        for tensor, original in zip(graph_tensors, built):
            torch.testing.assert_close(tensor, original)

    def test_q_network_accepts_single_and_batched_generated_graphs(self):
        torch.manual_seed(42)
        for p in (1, 2, 4):
            with self.subTest(node_feature_dim=p):
                extra = None if p == 1 else self.extra_features[:, :p-1]
                graph = self.build_graph(extra)
                isolated_extra = None if p == 1 else self.extra_features.new_zeros((1, p - 1))
                isolated = build_graph_data(
                    self.couplings.new_empty(0), torch.tensor([1]), self.bonds[:, :0],
                    additional_node_features=isolated_extra,
                )
                self.assertEqual(isolated.edge_index.shape, (2, 0))
                self.assertEqual(isolated.edge_attr.shape, (0, 1))
                torch.testing.assert_close(isolated.x, torch.zeros((1, p), dtype=torch.float64))

                model = SpinGlassQNetwork(p, 8, 2, 1e-6).double()
                with torch.no_grad():
                    scores = model(Batch.from_data_list([graph, isolated]))
                    separate_scores = torch.cat((model(graph), model(isolated)))
                self.assertEqual(scores.shape, (5, 1))
                self.assertTrue(torch.isfinite(scores).all())
                torch.testing.assert_close(scores, separate_scores)

    def test_rejects_already_doubled_bonds(self):
        with self.assertRaisesRegex(ValueError, "only once"):
            build_graph_data(
                self.couplings[:2], self.spins, torch.tensor([[0, 1], [1, 0]]),
            )

    def test_rejects_nonfinite_accumulated_stability(self):
        for dtype in (torch.float16, torch.float32, torch.float64):
            for sign in (-1, 1):
                with self.subTest(dtype=dtype, sign=sign):
                    couplings = torch.full((2,), sign * torch.finfo(dtype).max, dtype=dtype)
                    self.assertTrue(torch.isfinite(couplings).all())
                    with self.assertRaisesRegex(ValueError, "accumulated local stability.*finite"):
                        build_graph_data(couplings, torch.ones(3),
                                         torch.tensor([[0, 0], [1, 2]]))

    def test_spin_flip_energy_difference_is_twice_local_stability(self):
        source, target = self.bonds.long()
        # Enumerate all spin states, including the isolated fourth spin.
        for state in range(2 ** self.spins.numel()):
            spins = torch.tensor([1 if state & (1 << i) else -1
                                  for i in range(self.spins.numel())])
            graph = build_graph_data(self.couplings, spins, self.bonds)
            energy = -(self.couplings * spins[source] * spins[target]).sum()
            for node in range(spins.numel()):
                with self.subTest(state=state, node=node):
                    flipped = spins.clone()
                    flipped[node] *= -1
                    flipped_energy = -(self.couplings * flipped[source] * flipped[target]).sum()
                    torch.testing.assert_close(flipped_energy - energy, 2 * graph.x[node, 0])

    def test_rejects_additional_features_with_incompatible_shape(self):
        for shape in ((4,), (3, 1), (4, 1, 1)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "additional_node_features"):
                self.build_graph(torch.zeros(shape))

    def test_rejects_nonfinite_additional_features(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "must be finite"):
                self.build_graph(torch.full((4, 1), value))

    def test_checks_finiteness_after_narrowing_conversion(self):
        self.couplings = self.couplings.float()
        max_float32 = torch.finfo(torch.float32).max
        features = torch.full((4, 1), max_float32, dtype=torch.float64)
        graph = self.build_graph(features)
        torch.testing.assert_close(graph.x[:, 1:], features.float())

        # These values are finite in float64 and overflow when cast to float32.
        features[0, 0] *= 2
        features[1, 0] *= -2
        self.assertTrue(torch.isfinite(features).all())
        with self.assertRaisesRegex(ValueError, "finite after conversion"):
            self.build_graph(features)


if __name__ == "__main__":
    unittest.main()
