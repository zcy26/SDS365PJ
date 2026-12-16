"""Exercise the Q-network at the boundary with a training pipeline."""

import io
import unittest

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from spinglass.graph_features import build_graph_data
from spinglass.q_network import SpinGlassQNetwork


def _graphs(p, spin_states=((1, -1, 1), (1, 1))):
    graphs = []
    cases = (([-1.25, 0.75], [[0, 1], [1, 2]]), ([0.5], [[0], [1]]))
    for (couplings, bonds), spins in zip(cases, spin_states):
        extra = torch.arange(len(spins) * (p - 1), dtype=torch.float32)
        extra = extra.sin().reshape(len(spins), p - 1)
        graphs.append(build_graph_data(
            torch.tensor(couplings), torch.tensor(spins), torch.tensor(bonds),
            additional_node_features=extra if p > 1 else None,
        ))
    return graphs


class QNetworkIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_actions_and_maxima_match_single_graphs_at_multiple_feature_widths(self):
        actions = torch.tensor([2, 1])
        for p in (1, 2, 3, 7, 17):
            with self.subTest(node_feature_dim=p), torch.no_grad():
                graphs = _graphs(p)
                batch = Batch.from_data_list(graphs)
                model = SpinGlassQNetwork(p, 8, 2, 1e-6)
                # Allow only nonpositive scores to exercise the max reduction's identity.
                model.decoder.output.weight.fill_(-1.0)
                singles = [model(graph) for graph in graphs]
                scores = model(batch)

                self.assertEqual(batch.x.shape, (5, p))
                self.assertEqual(scores.shape, (5, 1))
                self.assertTrue(torch.isfinite(scores).all())
                expected_actions = torch.stack([
                    single[action, 0] for single, action in zip(singles, actions)
                ])
                batch_actions = scores[batch.ptr[:-1] + actions, 0]
                torch.testing.assert_close(batch_actions, expected_actions)

                expected_maxima = torch.stack([single.max() for single in singles])
                batch_maxima = scores.new_full((batch.num_graphs,), -torch.inf)
                batch_maxima.scatter_reduce_(0, batch.batch, scores[:, 0], reduce="amax")
                self.assertTrue((expected_maxima < 0).any())
                torch.testing.assert_close(batch_maxima, expected_maxima)

    def test_simulated_td_step_and_target_parameter_synchronization(self):
        p = 7
        online = SpinGlassQNetwork(p, 8, 2, 1e-6)
        target = SpinGlassQNetwork(p, 8, 2, 1e-6).eval()
        target.load_state_dict(online.state_dict())
        original = {name: weight.clone() for name, weight in target.state_dict().items()}
        optimizer = torch.optim.SGD(online.parameters(), lr=0.05)
        current = Batch.from_data_list(_graphs(p))
        following = Batch.from_data_list(_graphs(p, spin_states=((1, -1, -1), (1, -1))))
        actions = torch.tensor([2, 1])
        rewards = torch.tensor([1.0, -1.0])
        terminal = torch.tensor([False, True])

        optimizer.zero_grad()
        chosen_scores = online(current)[current.ptr[:-1] + actions, 0]
        with torch.no_grad():
            next_scores = target(following)[:, 0]
            next_maxima = next_scores.new_full((following.num_graphs,), -torch.inf)
            next_maxima.scatter_reduce_(0, following.batch, next_scores, reduce="amax")
            td_targets = rewards + 0.9 * next_maxima.masked_fill(terminal, 0)
        self.assertFalse(td_targets.requires_grad)
        self.assertTrue((next_maxima[terminal] != 0).all())
        torch.testing.assert_close(td_targets[terminal], rewards[terminal], rtol=0, atol=0)
        # Independently evaluate the nonterminal next state to check the bootstrap term.
        with torch.no_grad():
            expected = rewards[0] + 0.9 * target(following.to_data_list()[0]).max()
        torch.testing.assert_close(td_targets[0], expected)
        loss = F.mse_loss(chosen_scores, td_targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, weight in online.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(weight.grad)
                self.assertTrue(torch.isfinite(weight.grad).all())
        self.assertTrue(any(torch.count_nonzero(weight.grad) > 0 for weight in online.parameters()))
        self.assertTrue(all(weight.grad is None for weight in target.parameters()))

        optimizer.step()
        self.assertTrue(any(
            not torch.equal(weight, original[name]) for name, weight in online.state_dict().items()
        ))
        torch.testing.assert_close(target.state_dict(), original, rtol=0, atol=0)

        target.load_state_dict(online.state_dict())
        torch.testing.assert_close(target.state_dict(), online.state_dict(), rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(target(following), online(following))

    def test_state_dict_save_and_load_restores_predictions(self):
        config = dict(node_feature_dim=7, embedding_dim=8, num_steps=2, eps_norm=1e-6)
        model = SpinGlassQNetwork(**config).eval()
        batch = Batch.from_data_list(_graphs(config["node_feature_dim"]))
        checkpoint = io.BytesIO()
        torch.save(model.state_dict(), checkpoint)
        checkpoint.seek(0)

        restored = SpinGlassQNetwork(**config).eval()
        restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(restored(batch), model(batch), rtol=0, atol=0)

    def test_forward_and_backward_preserve_input_graphs(self):
        p = 7
        graphs = _graphs(p)
        batch = Batch.from_data_list(graphs)
        originals = [graph.clone().to_dict() for graph in (*graphs, batch)]
        model = SpinGlassQNetwork(p, 8, 2, 1e-6)

        model(graphs[0]).sum().backward()
        model(batch).sum().backward()

        for graph, before in zip((*graphs, batch), originals):
            torch.testing.assert_close(graph.to_dict(), before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
