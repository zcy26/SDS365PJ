#!/usr/bin/env python3
"""Compare best-so-far RL and greedy energies across test samples."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from matplotlib import rc_context, rcParamsDefault
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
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


def rl_stopping_flip_95(histories: list[tuple[list[float], list[float]]]) -> int:
    """Return the first flip by which at least 95% of RL trajectories ended."""
    ending_flips = sorted(len(rl) - 1 for rl, _ in histories)
    return ending_flips[math.ceil(0.95 * len(ending_flips)) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="YAML config with paths relative to the working directory")
    parser.add_argument("--save-histories", type=Path, help="Save per-instance energy trajectories as JSON")
    args = parser.parse_args()

    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or any(not isinstance(key, str) for key in config):
            raise ValueError("Expected a YAML mapping with string keys")
        output = Path(config.pop("output", "energy_history.png"))
        plot_flags = {
            "mean_energy_difference": config.pop("plot_mean_energy_difference", 0),
            "best_so_far_difference": config.pop("plot_best_so_far_difference", 1),
            "scatter": config.pop("plot_scatter", 0),
            "flip_times": config.pop("plot_flip_times", 0),
            "best_energy_distribution": config.pop("plot_best_energy_distribution", 0),
        }
        for name, flag in plot_flags.items():
            if type(flag) is not int or flag not in (0, 1):
                raise ValueError(f"plot_{name} must be 0 or 1")
        enabled_plots = [name for name, flag in plot_flags.items() if flag == 1]
        if not enabled_plots and args.save_histories is None:
            return
        num_samples = config.pop("num_samples", 1)
        if type(num_samples) is not int or num_samples <= 0:
            raise ValueError("num_samples must be a positive integer")
        lattice_seed = config["lattice_seed"]
        if type(lattice_seed) is not int:
            raise ValueError("lattice_seed must be an integer")
        if config.get("compare_with") != "greedy":
            raise ValueError("These comparison plots require compare_with: greedy")

        histories = [
            evaluate_policy(**(config | {"lattice_seed": lattice_seed + sample}))
            for sample in range(num_samples)
        ]
        if args.save_histories is not None:
            args.save_histories.parent.mkdir(parents=True, exist_ok=True)
            args.save_histories.write_text(json.dumps([
                {"lattice_seed": lattice_seed + index, "rl": rl, "greedy": greedy}
                for index, (rl, greedy) in enumerate(histories)
            ]) + "\n")
        if not enabled_plots:
            return
        num_points = max(max(len(energies), len(greedy)) for energies, greedy in histories)
        # Carry each stopped trajectory's final energy through the remaining flips.
        rl_energies = torch.tensor([
            energies + [energies[-1]] * (num_points - len(energies))
            for energies, _ in histories
        ], dtype=torch.float64)
        greedy_energies = torch.tensor([
            greedy + [greedy[-1]] * (num_points - len(greedy))
            for _, greedy in histories
        ], dtype=torch.float64)
        # Include the initial state in each running minimum. Shape: [samples, flips + 1].
        rl_best = rl_energies.cummin(dim=1).values
        greedy_best = greedy_energies.cummin(dim=1).values
        stopping_flip = rl_stopping_flip_95(histories)

        output.parent.mkdir(parents=True, exist_ok=True)
        font_defaults = {
            key: value for key, value in rcParamsDefault.items()
            if key.startswith("font.") or key == "text.usetex"
        }
        for plot_type in enabled_plots:
            plot_output = output if len(enabled_plots) == 1 else output.with_name(
                f"{output.stem}_{plot_type}{output.suffix}"
            )
            with rc_context(font_defaults):
                figure = Figure(figsize=(7, 4), layout="constrained")
                axis = figure.subplots()
                if plot_type in ("mean_energy_difference", "best_so_far_difference"):
                    best_so_far = plot_type == "best_so_far_difference"
                    differences = rl_best - greedy_best if best_so_far else rl_energies - greedy_energies
                    mean_difference = differences.mean(dim=0).numpy()
                    axis.plot(
                        range(num_points), mean_difference, color="#0072B2", linewidth=2,
                        marker="o", markevery=[stopping_flip], markersize=7.5,
                        markeredgecolor="white", markeredgewidth=0.8,
                        label=f"Mean RL − greedy (95% RL ended by flip {stopping_flip})", zorder=3,
                    )
                    if num_samples > 1:
                        # Standard error of the paired differences across independent instances.
                        standard_error = (differences.std(dim=0) / num_samples**0.5).numpy()
                        axis.fill_between(
                            range(num_points), mean_difference - standard_error,
                            mean_difference + standard_error, color="#0072B2", alpha=0.18,
                            linewidth=0, label="±1 standard error", zorder=2,
                        )
                    axis.axhline(
                        0.0, color="0.4", linestyle="--", linewidth=1.2, label="Equal energy", zorder=2,
                    )
                    axis.set(
                        xlabel="Number of spin flips",
                        ylabel="Mean energy difference (RL − greedy)\nNegative values favor RL",
                    )
                    title = "Best-so-far energy difference" if best_so_far else "Current-energy difference"
                    axis.set_title(f"{title}\n{num_samples} test instances", fontsize=12, pad=10)
                    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
                    axis.set_axisbelow(True)
                    axis.grid(axis="y", color="0.9", linewidth=0.8)
                    axis.spines[["top", "right"]].set_visible(False)
                    axis.tick_params(labelsize=10)
                    axis.margins(x=0.02, y=0.1)
                elif plot_type == "best_energy_distribution":
                    differences = rl_best[:, -1] - greedy_best[:, -1]
                    tie_tolerance = 1e-5
                    wins = (differences < -tie_tolerance).sum().item()
                    losses = (differences > tie_tolerance).sum().item()
                    ties = num_samples - wins - losses
                    axis.hist(
                        differences.numpy(), bins="auto", color="#0072B2", alpha=0.75,
                        edgecolor="white", label="Test instances",
                    )
                    axis.axvline(0.0, color="0.4", linestyle="--", linewidth=1.2, label="Equal energy")
                    axis.text(
                        0.97, 0.97,
                        f"RL wins: {100 * wins / num_samples:.1f}%\n"
                        f"Ties: {100 * ties / num_samples:.1f}%\n"
                        f"RL losses: {100 * losses / num_samples:.1f}%\n"
                        "Tie: |ΔE| ≤ 10⁻⁵",
                        transform=axis.transAxes, ha="right", va="top",
                        bbox=dict(facecolor="white", alpha=0.85),
                    )
                    axis.set(
                        xlabel="Best RL energy − best greedy energy\nNegative values favor RL",
                        ylabel="Number of test instances",
                    )
                    axis.set_title(
                        f"Distribution of final best-energy differences\n{num_samples} test instances",
                        fontsize=12, pad=10,
                    )
                    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
                    axis.set_axisbelow(True)
                    axis.grid(axis="y", color="0.9", linewidth=0.8)
                    axis.spines[["top", "right"]].set_visible(False)
                    axis.margins(y=0.15)
                elif plot_type == "flip_times":
                    # Use unpadded histories: flip zero is the initial state;
                    # ties select the first minimum. End includes forced termination.
                    minimum_flips = [
                        min(range(len(energies)), key=energies.__getitem__)
                        for energies, _ in histories
                    ]
                    end_flips = [len(energies) - 1 for energies, _ in histories]
                    # Immediate stops have an undefined 0/0 ratio.
                    flip_ratios = [
                        minimum / end for minimum, end in zip(minimum_flips, end_flips) if end > 0
                    ]
                    ratio_text = (
                        f"Mean t_min / t_end = {sum(flip_ratios) / len(flip_ratios):.3f}"
                        if flip_ratios else "Mean t_min / t_end = undefined"
                    )
                    if len(flip_ratios) < num_samples:
                        ratio_text += f"\nExcludes {num_samples - len(flip_ratios)} zero-flip samples"
                    axis.scatter(minimum_flips, end_flips, alpha=0.7, label="Test instances")
                    axis.text(
                        0.97, 0.22, ratio_text, transform=axis.transAxes,
                        ha="right", va="bottom", bbox=dict(facecolor="white", alpha=0.8),
                    )
                    limits = (-0.5, max(1, max(end_flips)) * 1.05)
                    axis.plot(limits, limits, color="C1", linestyle="--", label="Minimum reached at end")
                    axis.set(
                        xlabel="Flip when RL first reaches minimum energy",
                        ylabel="Flip when RL trajectory ends",
                        title=f"RL minimum versus end time for {num_samples} test instances",
                        xlim=limits, ylim=limits,
                    )
                    axis.set_aspect("equal", adjustable="box")
                else:
                    best_rl = rl_best[:, -1].numpy()
                    best_greedy = greedy_best[:, -1].numpy()
                    axis.scatter(best_greedy, best_rl, alpha=0.7, label="Test instances")
                    lower = min(best_rl.min(), best_greedy.min())
                    upper = max(best_rl.max(), best_greedy.max())
                    margin = 0.05 * (upper - lower) if upper > lower else max(1.0, abs(lower) * 0.05)
                    limits = (lower - margin, upper + margin)
                    axis.plot(limits, limits, color="C1", linestyle="--", label="Equal energy")
                    axis.set(
                        xlabel="Best naive greedy energy", ylabel="Best RL energy",
                        title=f"Best energies for {num_samples} test instances",
                        xlim=limits, ylim=limits,
                    )
                    axis.set_aspect("equal", adjustable="box")
                axis.legend(
                    loc="upper left" if plot_type == "best_energy_distribution"
                    else "upper right" if plot_type in ("mean_energy_difference", "best_so_far_difference")
                    else "lower right"
                )
                figure.savefig(plot_output, dpi=150)
                print(f"Saved {plot_type} plot to {plot_output}")
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(f"{args.config}: {error}")


if __name__ == "__main__":
    main()
