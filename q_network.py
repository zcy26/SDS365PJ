"""Neural network components for the spin glass Q-function."""

from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import MessagePassing, global_add_pool


class _SpinGlassMessagePassing(MessagePassing):
    """One encoder round, with signed bond strengths as message weights."""

    def __init__(self, embedding_dim: int, eps_norm: float) -> None:
        super().__init__(aggr="sum", flow="source_to_target")
        self.eps_norm = eps_norm
        self.neighbor_transform = nn.Linear(embedding_dim, embedding_dim // 2, bias=False)  # W2
        self.self_transform = nn.Linear(embedding_dim, embedding_dim // 2, bias=False)  # W3
        self.residual_transform = nn.Linear(2 * embedding_dim, embedding_dim, bias=False)  # W4

    def forward(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        """Update [N, d] embeddings using [2, E] edges and [E, 1] weights."""
        num_nodes = h.size(0)
        neighbor_sum = self.propagate(
            edge_index, x=h, edge_attr=edge_attr, size=(num_nodes, num_nodes)
        )
        neighbor = self.neighbor_transform(neighbor_sum)
        own = self.self_transform(h)
        update = F.relu(torch.cat((neighbor, own), dim=-1))  # [N, d]
        residual = self.residual_transform(torch.cat((h, update), dim=-1))
        norms = residual.norm(p=2, dim=-1, keepdim=True)
        # Validate after dtype conversion and autocast have selected the norm dtype.
        epsilon = norms.new_tensor(self.eps_norm)
        if not torch.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("eps_norm must remain positive and finite in the normalization dtype")
        return residual / norms.clamp_min(self.eps_norm)

    def message(self, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        """Multiply each source embedding [E, d] by its signed bond [E, 1]."""
        return edge_attr * x_j


class _SpinGlassEncoder(nn.Module):
    """Encode one spin graph or a disconnected PyG batch into node embeddings."""

    def __init__(
        self, node_feature_dim: int, embedding_dim: int, num_steps: int, eps_norm: float
    ) -> None:
        super().__init__()
        if type(node_feature_dim) is not int or node_feature_dim < 1:
            raise ValueError("node_feature_dim must be a positive integer")
        if type(embedding_dim) is not int or embedding_dim < 2 or embedding_dim % 2:
            raise ValueError("embedding_dim must be a positive even integer")
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        if not isfinite(eps_norm) or eps_norm <= 0:
            raise ValueError("eps_norm must be positive and finite")

        self.num_steps = num_steps
        self.input_transform = nn.Linear(node_feature_dim, embedding_dim, bias=False)  # W1
        self.message_passing = _SpinGlassMessagePassing(embedding_dim, eps_norm)

    def forward(self, graph: Data | Batch) -> Tensor:
        """Return [N, d] node embeddings in input node order.

        N is the total node count and E the total directed edge count. The
        caller supplies x [N, p] with local stability in the first column
        and optional caller-defined features, edge_index [2, E] with source/destination
        indices, and edge_attr [E, 1] with signed bond values. Each physical
        bond has two directed edges with the same value. PyG offsets node
        indices for a Batch, so messages stay within their graph.
        """
        h = F.relu(self.input_transform(graph.x))
        for _ in range(self.num_steps):
            h = self.message_passing(h, graph.edge_index, graph.edge_attr)
        return h


class _SpinGlassDecoder(nn.Module):
    """Score each spin from its concatenated graph and node embeddings."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.hidden1 = nn.Linear(2 * embedding_dim, embedding_dim, bias=False)  # W5
        self.hidden2 = nn.Linear(embedding_dim, embedding_dim // 2, bias=False)  # W6
        self.output = nn.Linear(embedding_dim // 2, 1, bias=False)  # W7

    def forward(self, state_actions: Tensor) -> Tensor:
        """Map [N, 2d] state-action embeddings to [N, 1] Q-values."""
        hidden = F.relu(self.hidden1(state_actions))
        hidden = F.relu(self.hidden2(hidden))
        return self.output(hidden)


class SpinGlassQNetwork(nn.Module):
    """Predict one Q-value per spin for a PyG Data object or Batch.

    Supply floating-point x [N, p] and edge_attr [E, 1], and long
    edge_index [2, E]. Here N is the total number of spins, p is the node
    feature width, and E is the total number of directed edges. The node
    features start with local stability and may include caller-defined columns.
    Each undirected bond is supplied in both directions with the same
    signed weight J_ij * sigma_i * sigma_j.

    The result has shape [N, 1], in the same order as the rows of x.
    For a Batch, local spin i in graph b has its score at batch.ptr[b] + i.
    Valid local indices satisfy 0 <= i < batch.ptr[b + 1] - batch.ptr[b].
    """

    def __init__(
        self, node_feature_dim: int, embedding_dim: int, num_steps: int, eps_norm: float
    ) -> None:
        super().__init__()
        self.encoder = _SpinGlassEncoder(node_feature_dim, embedding_dim, num_steps, eps_norm)
        self.decoder = _SpinGlassDecoder(embedding_dim)

    def forward(self, graph: Data | Batch) -> Tensor:
        if graph.edge_attr is None or graph.edge_attr.shape != (graph.edge_index.size(1), 1):
            raise ValueError("edge_attr must have shape [E, 1] matching edge_index")
        node_embeddings = self.encoder(graph)  # [N, d]
        if isinstance(graph, Batch):
            graph_embeddings = global_add_pool(node_embeddings, graph.batch, size=graph.num_graphs)
            state_embeddings = graph_embeddings[graph.batch]
        else:
            graph_embedding = global_add_pool(node_embeddings, batch=None)  # [1, d]
            state_embeddings = graph_embedding.expand_as(node_embeddings)

        state_actions = torch.cat((state_embeddings, node_embeddings), dim=-1)  # [N, 2d]
        return self.decoder(state_actions)
