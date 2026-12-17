"""Predict one Q-value per spin on a three-node chain."""

import sys
from pathlib import Path

import torch

# Direct script execution puts examples/ on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spinglass.graph_features import build_graph_data
from spinglass.q_network import SpinGlassQNetwork


def main():
    torch.manual_seed(42)

    # The bonds are 0--1 and 1--2. Supply each bond and its coupling once.
    couplings = torch.tensor([2.0, -3.0])
    spins = torch.tensor([1, -1, 1])
    undirected_bonds = torch.tensor([[0, 1], [1, 2]])
    flip_counts = torch.tensor([0, 1, 0])
    flip_budget = 3
    normalized_counts = (flip_counts / flip_budget).unsqueeze(1)

    graph = build_graph_data(
        couplings, spins, undirected_bonds, additional_node_features=normalized_counts
    )
    network = SpinGlassQNetwork(
        node_feature_dim=graph.x.size(1), embedding_dim=8, num_layers=2, eps_norm=1e-6
    ).eval()

    with torch.no_grad():
        q_values = network(graph)

    print(f"Spins, shape {list(spins.shape)}:\n{spins}")
    print(f"Node features [stability, normalized flip count], shape {list(graph.x.shape)}:\n{graph.x}")
    print(f"Directed edge index, shape {list(graph.edge_index.shape)}:\n{graph.edge_index}")
    print(f"Signed edge features, shape {list(graph.edge_attr.shape)}:\n{graph.edge_attr}")
    print(f"Q-values in spin order (randomly initialized model), shape {list(q_values.shape)}:\n{q_values}")


if __name__ == "__main__":
    main()
