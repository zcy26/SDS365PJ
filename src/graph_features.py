"""Build spin glass graph features from a single state."""

import torch
from torch import Tensor
from torch_geometric.data import Data


def build_graph_data(
    couplings: Tensor,
    spins: Tensor,
    undirected_edge_index: Tensor,
    *,
    additional_node_features: Tensor | None = None,
) -> Data:
    """Convert raw spin glass tensors to a PyG graph in the original node order.

    ``couplings`` is a finite floating-point tensor [M], one value per
    undirected bond. Column k of ``undirected_edge_index`` [2, M] gives
    the zero-based endpoints of coupling k in either order. Supply each
    bond once, with distinct endpoints and int32 or int64 indices.
    ``spins`` is a vector [N] of signed unit spins. All tensors share a
    device.

    The first column of ``x`` [N, p] is local stability. Optional
    real-valued ``additional_node_features`` [N, p-1] are appended in
    the supplied column order and must be finite after conversion to
    the coupling dtype. For example,
    normalized flip counts can be passed as a single column. If omitted,
    ``x`` has shape [N, 1]. ``edge_index`` [2, 2M] contains the original
    directions followed by their reversals and uses torch.long.
    ``edge_attr`` [2M, 1] contains J_ij * sigma_i * sigma_j for each
    direction. Both floating-point outputs use the coupling dtype.
    Accumulated local stability must remain finite in that dtype.
    """
    if spins.ndim != 1 or spins.numel() == 0:
        raise ValueError("spins must be a nonempty vector of shape [N]")
    num_nodes = spins.numel()
    if couplings.ndim != 1 or not couplings.is_floating_point():
        raise ValueError("couplings must be a floating-point tensor of shape [M]")
    if undirected_edge_index.shape != (2, couplings.numel()):
        raise ValueError("undirected_edge_index must have shape [2, M] matching couplings")
    if undirected_edge_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("undirected_edge_index must have integer indices")
    if any(t.device != couplings.device for t in (spins, undirected_edge_index)):
        raise ValueError("all input tensors must be on the same device")
    if additional_node_features is not None:
        if additional_node_features.ndim != 2 or additional_node_features.size(0) != num_nodes:
            raise ValueError("additional_node_features must have shape [N, p-1]")
        if additional_node_features.device != couplings.device:
            raise ValueError("all input tensors must be on the same device")
        if additional_node_features.is_complex():
            raise ValueError("additional_node_features must be real-valued")

    if not torch.isfinite(couplings).all():
        raise ValueError("couplings must be finite")
    if spins.is_complex() or spins.dtype == torch.bool or not (spins.abs() == 1).all():
        raise ValueError("spins must contain only -1 and +1")
    bonds = undirected_edge_index.long()
    source, target = bonds
    if ((bonds < 0) | (bonds >= num_nodes)).any():
        raise ValueError("bond endpoints must be valid node indices")
    if (source == target).any():
        raise ValueError("bond endpoints must be distinct")
    canonical_bonds = bonds.sort(dim=0).values
    if bonds.size(1) and canonical_bonds.unique(dim=1).size(1) != bonds.size(1):
        raise ValueError("each undirected bond must appear only once")

    spin_values = spins.to(dtype=couplings.dtype)
    bond_features = couplings * spin_values[source] * spin_values[target]
    edge_index = torch.cat((bonds, bonds.flip(dims=(0,))), dim=1)
    directed_features = bond_features.repeat(2)
    stability = couplings.new_zeros(num_nodes).index_add(0, edge_index[1], directed_features)
    if not torch.isfinite(stability).all():
        raise ValueError("accumulated local stability must be finite; use a wider coupling dtype")

    x = stability.unsqueeze(1)
    if additional_node_features is not None:
        extra = additional_node_features.to(dtype=couplings.dtype)
        if not torch.isfinite(extra).all():
            raise ValueError("additional_node_features must be finite after conversion to the coupling dtype")
        x = torch.cat((x, extra), dim=1)

    return Data(x=x, edge_index=edge_index, edge_attr=directed_features.unsqueeze(1), num_nodes=num_nodes)
