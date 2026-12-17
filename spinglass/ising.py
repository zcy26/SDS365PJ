from abc import ABC, abstractmethod
from math import isfinite
from typing import ClassVar

import torch
from torch_geometric.data import Data

from .graph_features import build_graph_data


class IsingBase(ABC):
    """Shared operations on a mutable spin configuration and fixed bonds.

    Subclasses initialize the four backing tensors on the same device.
    """

    _spins: torch.Tensor                  # [N] signed unit spins
    _couplings: torch.Tensor              # [M] couplings, one per undirected bond
    _flip_counts: torch.Tensor            # [N] flip counts, one per spin
    _undirected_edge_index: torch.Tensor  # [2, M] zero-based bond endpoints
    _incident_bond_indices: tuple[torch.Tensor, ...]  # One [degree(i)] tensor per spin

    @abstractmethod
    def __init__(self) -> None:
        """Initialize the backing tensors for the model instance."""

    @property
    def num_spins(self) -> int:
        """Return the number of spins N."""
        return self._spins.numel()

    @property
    def spins(self) -> torch.Tensor:
        """Return a copy of the spins of shape [N]."""
        return self._spins.clone()

    @property
    def couplings(self) -> torch.Tensor:
        """Return a copy of the couplings of shape [M]."""
        return self._couplings.clone()

    @property
    def flip_counts(self) -> torch.Tensor:
        """Return a copy of the per-spin flip counts of shape [N]."""
        return self._flip_counts.clone()

    @property
    def undirected_edge_index(self) -> torch.Tensor:
        """Return a copy of the undirected bond endpoints of shape [2, M]."""
        return self._undirected_edge_index.clone()

    def reset(self, random_init: bool = True, random_seed: int | None = None) -> None:
        """Set the spins to random signs or all +1, and clear the flip counts."""
        spins = self._spins
        if random_init:
            generator = None
            if random_seed is not None:
                generator = torch.Generator(device=spins.device).manual_seed(random_seed)
            bits = torch.randint(0, 2, spins.shape, device=spins.device, generator=generator)
            spins.copy_(2 * bits - 1)
        else:
            spins.fill_(1)
        self._flip_counts.zero_()

    def energy(self) -> torch.Tensor:
        """Return the scalar Hamiltonian, counting each undirected bond once."""
        source, target = self._undirected_edge_index.long()
        spins = self._spins
        return -(self._couplings * spins[source] * spins[target]).sum()

    def precompute_incident_bonds(self) -> None:
        """Build the flip lookup for the current topology."""
        bonds = self._undirected_edge_index
        endpoints = bonds.t().reshape(-1).long()  # [2M], endpoints ordered by bond
        bond_indices = torch.arange(bonds.size(1), device=bonds.device).repeat_interleave(2)
        degrees = torch.bincount(endpoints, minlength=self._spins.numel()).tolist()
        by_spin = bond_indices[endpoints.argsort(stable=True)]
        self._incident_bond_indices = by_spin.split(degrees)

    def flip(self, spin_index: int) -> torch.Tensor:
        """Flip a zero-based spin, increment its count, and return the energy change."""
        spins = self._spins
        if type(spin_index) is not int:
            raise TypeError("spin_index must be an integer")
        if not 0 <= spin_index < spins.numel():
            raise IndexError("spin_index is out of range")

        if not hasattr(self, "_incident_bond_indices"):
            self.precompute_incident_bonds()
        incident = self._incident_bond_indices[spin_index]
        source, target = self._undirected_edge_index[:, incident].long()
        energy_change = 2 * (self._couplings[incident] * spins[source] * spins[target]).sum()
        spins[spin_index].neg_()
        self._flip_counts[spin_index].add_(1)
        return energy_change

    def total_flip_count(self) -> torch.Tensor:
        '''Total number of flips across all spins.'''
        return self._flip_counts.sum()

    def snapshot_to_data(
        self,
        higher_order_stability: int = 0,
        use_history: bool = False,
        max_flip: int | None = None,
        no_regret: bool = False,
    ) -> tuple[Data, torch.Tensor]:
        """Build a PyG snapshot with local stability as the first node feature.

        Parameters
        ----------
        higher_order_stability : int
            Append incident bond energy power sums for orders 2 through this value.
        use_history : bool
            Append a node feature for each spin's normalized flip count and return
            the normalized total flip count as a global feature.
        max_flip : int or None
            Positive flip budget, required when use_history is True.
        no_regret : bool
            Include an action mask of shape [N] marking spins with zero flips.

        Returns
        -------
        graph_data : Data
            PyG graph whose features are independent of later spin flips.
        global_features : torch.Tensor
            Shape [1] with t/T when use_history is True, otherwise [0]. Stack
            the vectors to form the Q-network's [B, g] input.
        """
        if use_history:
            if type(max_flip) is not int or max_flip <= 0:
                raise ValueError("max_flip must be a positive integer when use_history is True")
            history_dtype = torch.promote_types(self._couplings.dtype, torch.float32)
            normalized_flips = self._flip_counts.to(history_dtype).unsqueeze(1) / max_flip
            global_features = self.total_flip_count().to(history_dtype).reshape(1) / max_flip
        else:
            normalized_flips = None
            global_features = self._couplings.new_empty((0,))

        graph_data = build_graph_data(
            self._couplings, self._spins, self._undirected_edge_index,
            higher_order_stability=higher_order_stability,
            additional_node_features=normalized_flips,
        )
        if no_regret:
            graph_data.allowed_flips = self._flip_counts == 0
        return graph_data, global_features


class _GaussianLattice(IsingBase):
    def __init__(
        self,
        size: int,
        coupling_std: float = 1.0,
        PBC: bool = True,
        seed: int | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        """Initialize all-up spins with zero flip counts and Gaussian couplings.

        Parameters
        ----------
        size : int
            Number of unit cells along each lattice direction.
        coupling_std : float
            Standard deviation of the zero-mean Gaussian couplings.
        PBC : bool
            Use periodic boundaries. Each distinct pair has one undirected bond.
        seed : int or None
            Seed for the bond couplings. None uses the default PyTorch generator.
        device : torch.device or str or None
            Device for the spins, bonds, couplings, and flip counts.
        """
        if type(size) is not int or size < 1:
            raise ValueError("size must be a positive integer")
        if not isfinite(coupling_std) or coupling_std < 0:
            raise ValueError("coupling_std must be finite and nonnegative")

        num_spins, self._undirected_edge_index = self._build_lattice(size, PBC, device)
        device = self._undirected_edge_index.device
        self._spins = torch.ones(num_spins, dtype=torch.long, device=device)
        self._flip_counts = torch.zeros_like(self._spins)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=device).manual_seed(seed)
        self._couplings = torch.randn(
            self._undirected_edge_index.size(1), device=device, generator=generator
        ) * coupling_std
        if not torch.isfinite(self._couplings).all():
            raise ValueError("sampled couplings must be finite; use a smaller coupling_std")
        self.precompute_incident_bonds()

    @abstractmethod
    def _build_lattice(
        self, size: int, PBC: bool, device: torch.device | str | None
    ) -> tuple[int, torch.Tensor]:
        """Return the spin count and the undirected bond indices of shape [2, M]."""


class _SquareLattice(_GaussianLattice):
    _dimension: ClassVar[int]

    def _build_lattice(
        self, size: int, PBC: bool, device: torch.device | str | None
    ) -> tuple[int, torch.Tensor]:
        grid = torch.arange(size ** self._dimension, device=device)
        grid = grid.reshape((size,) * self._dimension)
        bonds = []
        for axis in range(self._dimension):
            axis_grid = grid.movedim(axis, 0)
            bonds.append(torch.stack((axis_grid[:-1].flatten(), axis_grid[1:].flatten())))
            # At sizes 1 and 2, wraparound would add self-loops or duplicate bonds.
            if PBC and size > 2:
                bonds.append(torch.stack((axis_grid[-1].flatten(), axis_grid[0].flatten())))
        return grid.numel(), torch.cat(bonds, dim=1)


class Square2D(_SquareLattice):
    """Two-dimensional nearest-neighbor square Ising lattice."""

    _dimension = 2


class Square3D(_SquareLattice):
    """Three-dimensional nearest-neighbor simple cubic Ising lattice."""

    _dimension = 3


class Kagome2D(_GaussianLattice):
    """Nearest-neighbor Kagome lattice with three spins per unit cell.

    Cells are indexed along two triangular Bravais directions a1 and a2.
    Within each cell, spins A, B, and C sit at offsets 0, a1/2, and a2/2.
    A lattice of linear size L contains 3 * L**2 spins.
    """

    def _build_lattice(
        self, size: int, PBC: bool, device: torch.device | str | None
    ) -> tuple[int, torch.Tensor]:
        cells = torch.arange(3 * size**2, device=device).reshape(size, size, 3)
        a, b, c = cells.unbind(dim=-1)
        pairs = [(a, b), (a, c), (b, c)]
        # Neighboring cells contribute one more bond per sublattice pair.
        if PBC and size > 1:
            pairs += [
                (a, b.roll(1, dims=0)),
                (a, c.roll(1, dims=1)),
                (b, c.roll((-1, 1), dims=(0, 1))),
            ]
        else:
            pairs += [
                (a[1:], b[:-1]),
                (a[:, 1:], c[:, :-1]),
                (b[:-1, 1:], c[1:, :-1]),
            ]

        bonds = [torch.stack((source.flatten(), target.flatten())) for source, target in pairs]
        return cells.numel(), torch.cat(bonds, dim=1)


def get_lattice_factory(name: str) -> type[IsingBase]:
    """Look up a lattice constructor by its public name."""
    factories = {"Square2D": Square2D, "Square3D": Square3D, "Kagome2D": Kagome2D}
    try:
        return factories[name]
    except KeyError:
        choices = ", ".join(factories)
        raise ValueError(f"Unknown lattice {name!r}. Choose from {choices}.") from None
