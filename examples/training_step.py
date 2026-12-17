"""Run one simulated TD update on two fixed transitions."""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

# Direct script execution puts examples/ on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spinglass.graph_features import build_graph_data
from spinglass.q_network import SpinGlassQNetwork


def main():
    torch.manual_seed(42)
    torch.set_printoptions(precision=6)

    # Two fixed transitions on graphs of different sizes. Each next state
    # already reflects the stated action. The rewards and terminal flags are illustrative.
    chain_bonds = torch.tensor([[0, 1], [1, 2]])
    chain_couplings = torch.tensor([2.0, -3.0])
    pair_bonds = torch.tensor([[0], [1]])
    pair_couplings = torch.tensor([0.75])
    current_states = Batch.from_data_list([
        build_graph_data(chain_couplings, torch.tensor([1, -1, 1]), chain_bonds),
        build_graph_data(pair_couplings, torch.tensor([1, 1]), pair_bonds),
    ])
    next_states = Batch.from_data_list([
        build_graph_data(chain_couplings, torch.tensor([1, -1, -1]), chain_bonds),
        build_graph_data(pair_couplings, torch.tensor([1, -1]), pair_bonds),
    ])
    local_actions = torch.tensor([2, 1])
    rewards = torch.tensor([1.0, -0.5])
    terminal = torch.tensor([False, True])
    discount = 0.9

    model_config = dict(node_feature_dim=1, embedding_dim=8, num_layers=2, eps_norm=1e-6)
    online_network = SpinGlassQNetwork(**model_config)
    target_network = SpinGlassQNetwork(**model_config).eval()
    target_network.load_state_dict(online_network.state_dict())
    optimizer = torch.optim.SGD(online_network.parameters(), lr=0.05)

    # Gather the online prediction for the action taken in each current state.
    optimizer.zero_grad()
    current_q_values = online_network(current_states)
    action_rows = current_states.ptr[:-1] + local_actions
    selected_q_values = current_q_values[action_rows]

    with torch.no_grad():
        target_q_values = target_network(next_states)
        next_graph_maxima = target_q_values.new_full((next_states.num_graphs,), -torch.inf)
        next_graph_maxima.scatter_reduce_(0, next_states.batch, target_q_values, reduce="amax")
        # Terminal transitions use the immediate reward alone.
        td_targets = rewards + discount * next_graph_maxima.masked_fill(terminal, 0.0)

    loss = F.mse_loss(selected_q_values, td_targets)
    loss.backward()
    gradient_norm = torch.stack([
        parameter.grad.norm() for parameter in online_network.parameters()
    ]).norm()
    optimizer.step()

    with torch.no_grad():
        updated_q_values = online_network(current_states)[action_rows]
        target_before_sync = target_network(next_states)
        # Copy weights explicitly after the online update. The modules remain independent.
        target_network.load_state_dict(online_network.state_dict())
        target_after_sync = target_network(next_states)
        online_next_q_values = online_network(next_states)

    print(f"Current Q-values, shape {list(current_q_values.shape)}:\n{current_q_values.detach()}")
    print(f"Selected Q-values before the update, shape {list(selected_q_values.shape)}: {selected_q_values.detach()}")
    print(f"Rewards: {rewards}, terminal: {terminal}")
    print(f"Next-state maxima per graph: {next_graph_maxima}")
    print(f"TD targets, shape {list(td_targets.shape)}: {td_targets}")
    print(f"TD loss: {loss.item():.6f}, online gradient norm: {gradient_norm.item():.6f}")
    print(f"Selected Q-values after the optimizer step: {updated_q_values}")
    print(f"Target predictions unchanged by the optimizer: {torch.equal(target_before_sync, target_q_values)}")
    print(f"Target predictions after synchronization, shape {list(target_after_sync.shape)}:\n{target_after_sync}")
    print(f"Target predictions match the online network after synchronization: {torch.equal(target_after_sync, online_next_q_values)}")


if __name__ == "__main__":
    main()
