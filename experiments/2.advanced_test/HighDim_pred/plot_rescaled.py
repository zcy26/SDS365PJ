#!/usr/bin/env python3
"""Overlay paired best-energy differences per spin against flips per spin."""

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from matplotlib import rc_context, rcParamsDefault
from matplotlib.figure import Figure

PROJECT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_DIR))

from experiments.test_policy import evaluate_policy, rl_stopping_flip_95


def collect_histories(case_dir: Path, checkpoint_hash: str, refresh: bool) -> list:
    config = yaml.safe_load((case_dir / "test_policy.yaml").read_text())
    cache_path = case_dir / "energy_histories.json"
    metadata = dict(config=config, checkpoint_sha256=checkpoint_hash)
    if cache_path.exists() and not refresh:
        cached = json.loads(cache_path.read_text())
        if cached["metadata"] == metadata:
            return cached["histories"]

    options = {key: value for key, value in config.items()
               if not key.startswith("plot_") and key not in ("num_samples", "output")}
    for name in ("checkpoint", "ising_model"):
        options[name] = str((case_dir / options[name]).resolve())
    if options.get("compare_with") != "greedy":
        raise ValueError("Rescaled comparison requires compare_with: greedy")
    histories = []
    with (case_dir / "rescaled_evaluation.log").open("w") as log, contextlib.redirect_stderr(log):
        for sample in range(config.get("num_samples", 1)):
            histories.append(evaluate_policy(**(options | {"lattice_seed": config["lattice_seed"] + sample})))
    cache_path.write_text(json.dumps(dict(metadata=metadata, histories=histories)) + "\n")
    return histories


def curve_statistics(histories: list, num_spins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return t/N, paired mean best-energy difference/N, and its standard error/N."""
    num_points = max(max(len(rl), len(greedy)) for rl, greedy in histories)
    differences = []
    for rl, greedy in histories:
        rl_best = np.minimum.accumulate(np.pad(rl, (0, num_points - len(rl)), mode="edge"))
        greedy_best = np.minimum.accumulate(np.pad(greedy, (0, num_points - len(greedy)), mode="edge"))
        differences.append((rl_best - greedy_best) / num_spins)
    differences = np.asarray(differences)
    mean = differences.mean(axis=0)
    error = differences.std(axis=0, ddof=1) / np.sqrt(len(histories)) if len(histories) > 1 else np.zeros_like(mean)
    return np.arange(num_points) / num_spins, mean, error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Recompute histories instead of reusing matching cached data")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text())
    checkpoint_hash = hashlib.sha256((root / "baseline_checkpoint.ckpt").read_bytes()).hexdigest()
    if checkpoint_hash != manifest["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint does not match the experiment manifest")
    ising = json.loads((root / "ising_model.json").read_text())
    if ising["lattice_factory"] != "Square2D":
        raise ValueError("This size study expects Square2D, with N = size**2")

    defaults = {key: value for key, value in rcParamsDefault.items()
                if key.startswith("font.") or key == "text.usetex"}
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
    styles = ["-", "--", "-.", ":", "-"]
    with rc_context(defaults):
        figure = Figure(figsize=(8, 5), layout="constrained")
        axis = figure.subplots()
        for index, case in enumerate(manifest["cases"]):
            size, budget = case["size"], case["max_flip"]
            print(f"Preparing L={size}, N={size**2}", flush=True)
            case_dir = root / f"size_{size}_max_flip_{budget}"
            histories = collect_histories(case_dir, checkpoint_hash, args.refresh)
            x, mean, error = curve_statistics(histories, size**2)
            np.savetxt(case_dir / "rescaled_best_energy_difference.csv", np.column_stack((x, mean, error)),
                       delimiter=",", header="flips_per_spin,mean_best_energy_difference_per_spin,standard_error_per_spin", comments="")
            color = colors[index % len(colors)]
            stopping_flip = rl_stopping_flip_95(histories)
            axis.plot(x, mean, color=color, linestyle=styles[index % len(styles)], linewidth=2,
                      marker="o", markevery=[stopping_flip], markeredgecolor="white",
                      label=f"L={size}, N={size**2} · {x[stopping_flip]:.3f}")
            axis.fill_between(x, mean - error, mean + error, color=color, alpha=0.12, linewidth=0)
            print(f"L={size}: final difference per spin = {mean[-1]:.6f} ± {error[-1]:.6f} SE", flush=True)
        axis.axhline(0, color="0.4", linestyle="--", linewidth=1, label="Equal energy")
        axis.set(xlabel="Flips per spin, t/N", ylabel="Mean best-energy difference per spin (RL − greedy)",
                 title="Transfer across lattice sizes\nShading: ±1 standard error; negative values favor RL")
        axis.set_axisbelow(True)
        axis.grid(color="0.9", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="upper right", fontsize=9, title="95% RL ending flip per spin")
        axis.margins(x=0.02)
        for suffix in ("png", "pdf"):
            output = root / f"rescaled_best_energy_difference.{suffix}"
            figure.savefig(output, dpi=200)
            print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
