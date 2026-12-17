"""Index spin actions and reduce Q-values separately for each graph."""

import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch

# Direct script execution puts examples/ on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spinglass.graph_features import build_graph_data
from spinglass.q_network import SpinGlassQNetwork


def main():
    torch.manual_seed(42)
    torch.set_printoptions(precision=6)

    # Both graphs use only local stability, giving one feature column per node.
    chain = build_graph_data(
        torch.tensor([2.0, -3.0]), torch.tensor([1, -1, 1]), torch.tensor([[0, 1], [1, 2]])
    )
    pair = build_graph_data(
        torch.tensor([0.75]), torch.tensor([1, 1]), torch.tensor([[0], [1]])
    )
    batch = Batch.from_data_list([chain, pair])
    network = SpinGlassQNetwork(node_feature_dim=1, embedding_dim=8, num_layers=2, eps_norm=1e-6).eval()

    with torch.no_grad():
        q_values = network(batch)

    # Local spin 1 in each graph maps to a different row: 1 and 4.
    local_actions = torch.tensor([1, 1])
    action_rows = batch.ptr[:-1] + local_actions
    selected_q_values = q_values[action_rows]

    # Group rows by graph membership. Starting at -inf handles negative scores.
    graph_maxima = q_values.new_full((batch.num_graphs,), -torch.inf)
    graph_maxima.scatter_reduce_(0, batch.batch, q_values, reduce="amax")

    print(f"Node features, shape {list(batch.x.shape)}:\n{batch.x}")
    print(f"Directed edge index after PyG offsets, shape {list(batch.edge_index.shape)}:\n{batch.edge_index}")
    print(f"Signed edge features, shape {list(batch.edge_attr.shape)}:\n{batch.edge_attr}")
    print(f"Graph membership per node, shape {list(batch.batch.shape)}: {batch.batch}")
    print(f"Graph boundaries, shape {list(batch.ptr.shape)}: {batch.ptr}")
    print(f"Q-values, shape {list(q_values.shape)}:\n{q_values}")
    print(f"Local actions: {local_actions} -> batch rows: {action_rows}")
    print(f"Selected Q-values, shape {list(selected_q_values.shape)}: {selected_q_values}")
    print(f"Maximum Q-value per graph, shape {list(graph_maxima.shape)}: {graph_maxima}")


if __name__ == "__main__":
    main()
