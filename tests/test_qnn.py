import sys
from pathlib import Path

parent_dir = str(Path(__file__).resolve().parent.parent)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)


from spinglass.graph_features import build_graph_data
from torch_geometric.data import Batch
import torch
from spinglass.q_network import _

couplings = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float32)
spins = torch.tensor([1.0, -1.0, 1.0, 1.0], dtype=torch.float32)
undirected_edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.int64)
additional_node_features = torch.tensor([[0.5], [0.2], [0.8], [0.1]], dtype=torch.float32)

data = build_graph_data(couplings, spins, undirected_edge_index, additional_node_features=additional_node_features)
# data2 = build_graph_data(couplings, spins, undirected_edge_index, additional_node_features=additional_node_features)
# batch = Batch.from_data_list([data, data2])
