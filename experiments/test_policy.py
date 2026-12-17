#!/usr/bin/env python3
"""Evaluate a greedy policy and save its energy history."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from matplotlib import rc_context, rcParamsDefault
from matplotlib.figure import Figure
from torch import Tensor
from tqdm import tqdm

# Allow direct execution from the checkout.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spinglass.ising import IsingBase, get_lattice_factory
from spinglass.q_network import SpinGlassQNetwork
from spinglass.reinforcement_learning import evaluate


def _apply_overrides(
    saved: dict[str, Any], overrides: dict[str, Any] | None
) -> dict[str, Any]:
    return saved | {key: value for key, value in (overrides or {}).items() if value is not None}


def _policy_energy_history(
    lattice: IsingBase, network: SpinGlassQNetwork, episode_options: dict[str, Any]
) -> list[float]:
    transitions = evaluate(lattice=lattice, network=network, store_on_cpu=False, **episode_options)

    energies = [lattice.energy().item()]
    for transition in reversed(transitions):
        # Each reward is the energy before the flip minus the energy after it.
        energies.append(energies[-1] + transition.reward)
    energies.reverse()
    return energies


def greedy_energy_history(lattice: IsingBase, max_flip: int) -> list[float]:
    """Take up to max_flip greedy flips that lower or preserve the energy."""
    energies = [lattice.energy().item()]
    for _ in tqdm(range(max_flip), desc="Naive greedy", unit="flip"):
        graph, _ = lattice.snapshot_to_data()
        # A flip changes the energy by twice its local stability.
        stability, spin = graph.x[:, 0].min(dim=0)
        if stability.item() > 0:
            break
        energies.append(energies[-1] + lattice.flip(spin.item()).item())
    return energies


def exact_ground_state(lattice: IsingBase) -> tuple[Tensor, float]:
    """Enumerate spin configurations in batches and return a minimizer and its energy."""
    num_spins = lattice.num_spins
    if num_spins > 63:
        raise ValueError("Exact enumeration uses 64-bit indices and supports at most 63 spins")

    couplings = lattice.couplings.to(torch.float64)
    source, target = lattice.undirected_edge_index
    bit_positions = torch.arange(num_spins, device=couplings.device)
    # Global spin inversion preserves energy. Fix the last spin at +1.
    num_configurations = 1 << (num_spins - 1)
    batch_size = 4096
    ground_spins = torch.ones_like(bit_positions)
    ground_energy = float("inf")
    with tqdm(total=num_configurations, desc="Exact enumeration", unit="config") as progress:
        for start in range(0, num_configurations, batch_size):
            stop = min(start + batch_size, num_configurations)
            indices = torch.arange(start, stop, device=couplings.device)
            spins = 1 - 2 * ((indices[:, None] >> bit_positions) & 1)
            energies = -(couplings * spins[:, source] * spins[:, target]).sum(dim=1)
            energy, row = energies.min(dim=0)
            candidate = energy.item()
            if candidate < ground_energy:
                ground_energy = candidate
                ground_spins = spins[row].clone()
            progress.update(stop - start)
    return ground_spins, ground_energy


def evaluate_policy(
    *,
    checkpoint: str,
    ising_model: str,
    lattice_seed: int,
    device: torch.device | str = "cpu",
    lattice_factory: str | None = None,
    lattice_kwargs: dict[str, Any] | None = None,
    episode_kwargs: dict[str, Any] | None = None,
    compare_with: str | None = None,
) -> tuple[list[float], list[float] | float | None]:
    """Return the policy energy history and an optional comparison."""
    if type(lattice_seed) is not int:
        raise ValueError("lattice_seed must be an integer")
    if compare_with not in (None, "exact", "greedy"):
        raise ValueError("compare_with must be null, 'exact', or 'greedy'")

    saved_ising = json.loads(Path(ising_model).read_text(encoding="utf-8"))
    factory_name = saved_ising["lattice_factory"] if lattice_factory is None else lattice_factory
    factory = get_lattice_factory(factory_name)
    lattice_options = _apply_overrides(saved_ising["lattice_kwargs"], lattice_kwargs)
    lattice_options.pop("seed", None)
    lattice_options["device"] = device
    episode_options = _apply_overrides(saved_ising.get("episode_kwargs", {}), episode_kwargs)
    if episode_options.get("random_seed") is None:
        episode_options["random_seed"] = lattice_seed

    saved_model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model_options = dict(saved_model["model_kwargs"])
    if "num_steps" in model_options:
        model_options["num_layers"] = model_options.pop("num_steps")
    network = SpinGlassQNetwork(**model_options)
    network.load_state_dict(saved_model["model_state_dict"])
    network.to(device).eval()

    history_width = int(episode_options.get("use_history", False))
    node_width = max(1, episode_options.get("higher_order_stability", 0)) + history_width
    if (node_width, history_width) != (model_options["node_feature_dim"], network.global_features_dim):
        raise ValueError("Episode settings must match the checkpoint's node and global feature widths")

    lattice = factory(seed=lattice_seed, **lattice_options)
    energies = _policy_energy_history(lattice, network, episode_options)
    if compare_with == "exact":
        _, ground_energy = exact_ground_state(lattice)
        return energies, ground_energy
    if compare_with == "greedy":
        lattice.reset(
            random_init=episode_options.get("random_init", False),
            random_seed=episode_options["random_seed"],
        )
        return energies, greedy_energy_history(lattice, episode_options["max_flip"])
    return energies, None


def policy_energy_history(**config: Any) -> list[float]:
    """Return the initial energy and the energy after each policy flip."""
    energies, _ = evaluate_policy(**config)
    return energies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="YAML config with paths relative to the working directory")
    args = parser.parse_args()

    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or any(not isinstance(key, str) for key in config):
            raise ValueError("Expected a YAML mapping with string keys")
        output = Path(config.pop("output", "energy_history.png"))
        energies, comparison = evaluate_policy(**config)

        output.parent.mkdir(parents=True, exist_ok=True)
        font_defaults = {
            key: value for key, value in rcParamsDefault.items()
            if key.startswith("font.") or key == "text.usetex"
        }
        with rc_context(font_defaults):
            figure = Figure(figsize=(7, 4), layout="constrained")
            axis = figure.subplots()
            axis.plot(range(len(energies)), energies, marker="o", markersize=3, label="Learned policy")
            if isinstance(comparison, list):
                axis.plot(range(len(comparison)), comparison, linestyle="--", label="Naive greedy")
            elif comparison is not None:
                axis.axhline(comparison, color="C1", linestyle="--", label="Exact ground state")
            if comparison is not None:
                axis.legend()
            axis.set(xlabel="Number of spin flips", ylabel="Energy", title="Greedy policy energy")
            figure.savefig(output, dpi=150)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(f"{args.config}: {error}")

    print(f"Saved energy history to {output}")


if __name__ == "__main__":
    main()
