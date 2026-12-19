#!/usr/bin/env python3
"""Export selected report plot data and optionally refresh the embedding comparison."""

import argparse
import json
import sys
from pathlib import Path
from shutil import copyfile

import numpy as np
import yaml
from matplotlib import rc_context, rcParamsDefault
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
sys.path.insert(0, str(ROOT))

from experiments.plot_training import PLOT_METRICS, exponential_moving_average, get_plot_settings
from make_stopping_threshold_figures import (
    ADVANCED, COLORS, SCHEDULES, STYLES, energy_curve_data, evaluate_samples, plot_comparison,
)
from plot_comparison import STUDY_DIR, WIDTHS, load_histories, plot_comparison as plot_study_comparison


def save_data(output, name, sources, **arrays):
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / f"{name}.npz",
        source_files=[path.relative_to(ROOT).as_posix() for path in sources],
        **arrays,
    )


def export_training(output):
    case = ADVANCED / "Num_layers/num_layers_5"
    event_file = case / "events.out.tfevents.1797641624.Luchangs-MacBook-Air.local.81527.0"
    config_path = REPORT / "baseline/train_double_dqn.yaml"
    settings = get_plot_settings(yaml.safe_load(config_path.read_text()))
    events = EventAccumulator(str(event_file), size_guidance={"scalars": 0}).Reload()
    for name, panel in zip(PLOT_METRICS, "abc"):
        tag, title, ylabel, _ = PLOT_METRICS[name]
        records = events.Scalars(tag)
        raw = [record.value for record in records]
        weight = settings[name][1]
        save_data(
            output, f"{panel}_{name.removeprefix('plot_')}", (event_file, config_path),
            x=[record.step for record in records], y_raw=raw,
            y_ema=exponential_moving_average(raw, weight), ema_weight=weight,
            title=title, x_label="Optimizer steps", y_label=ylabel,
        )


def export_curves(output, cases, *, best_so_far=True, normalized=False):
    curves = energy_curve_data(
        [(label, samples, scale) for _, label, samples, scale, _ in cases],
        best_so_far=best_so_far, normalized=normalized,
    )
    for case, curve, color, style in zip(cases, curves, COLORS, STYLES):
        name, _, samples, scale, sources = case
        label, x, mean, se, flip = curve
        threshold = f"{x[flip]:.3f}" if normalized else str(flip)
        linestyle, dashes = (style, ()) if isinstance(style, str) else ("-", style[1])
        save_data(
            output, name, sources,
            x=x, y=mean, se=se, y_lower=mean - se, y_upper=mean + se,
            t95=flip, marker_x=x[flip], marker_y=mean[flip], zero_y=0.0,
            n_samples=len(samples), scale=scale, label=label,
            legend_label=f"{label} · {threshold}", color=color, linestyle=linestyle,
            dashes=np.asarray(dashes, dtype=int), band_alpha=0.12,
        )


def export_stopping(output, history_path, saved):
    histories = saved["histories"]
    x = [rl.index(min(rl)) for rl, _ in histories]
    y = [len(rl) - 1 for rl, _ in histories]
    seed = saved["metadata"]["config"]["lattice_seed"]
    ratios = [minimum / end for minimum, end in zip(x, y) if end > 0]
    ratio = sum(ratios) / len(ratios)
    limits = [-0.5, max(1, max(y)) * 1.05]
    save_data(
        output, "baseline", (history_path,), x=x, y=y,
        lattice_seed=np.arange(seed, seed + len(histories)),
        diagonal_x=limits, diagonal_y=limits,
        mean_minimum_to_end_ratio=ratio, zero_flip_count=len(y) - len(ratios),
        annotation=f"Mean t_min / t_end = {ratio:.3f}",
    )


def export_embedding(output_dir, *, refresh=False):
    histories = {}
    for width in WIDTHS:
        path = STUDY_DIR / f"embedding_dim_{width}" / "energy_histories.json"
        if refresh or not path.is_file():
            print(f"Evaluating saved checkpoint for embedding width {width}", flush=True)
        histories[width] = load_histories(width, use_saved=not refresh)

    cases = []
    for width, samples in histories.items():
        name = f"embedding_dim_{width}"
        case = STUDY_DIR / name
        path = case / "energy_histories.json"
        config_path = case / "test_policy.yaml"
        config = yaml.safe_load(config_path.read_text())
        if refresh:
            seed = config["lattice_seed"]
            saved = [{"lattice_seed": seed + i, "rl": rl, "greedy": greedy}
                     for i, (rl, greedy) in enumerate(samples)]
            path.write_text(json.dumps(saved) + "\n")
        sources = (config_path, case / config["checkpoint"], case / config["ising_model"])
        if path.is_file():
            sources = (path, *sources)
        cases.append((name, f"$d={width}$", samples, 1, sources))

    export_curves(output_dir / "fig11a_embedding_width", cases)
    export_curves(output_dir / "fig11b_embedding_width", cases, best_so_far=False)

    if refresh:
        defaults = {key: value for key, value in rcParamsDefault.items()
                    if key.startswith("font.") or key == "text.usetex"}
        with rc_context(defaults | {"pdf.fonttype": 42}):
            plot_comparison([(label, samples, scale) for _, label, samples, scale, _ in cases], "embedding")
        plot_study_comparison(histories)
        for name in ("best_so_far_energy_difference.png", "current_energy_difference.png"):
            copyfile(STUDY_DIR / name, REPORT / "figures/embedding" / name)


def export(output_dir):
    export_training(output_dir / "fig03_training")

    transfer = []
    for size in (8, 12, 16, 20, 24):
        path = ADVANCED / "HighDim_pred" / f"size_{size}_max_flip_{size**2}" / "energy_histories.json"
        saved = json.loads(path.read_text())
        transfer.append((f"L{size}", f"$L={size}$", saved["histories"], size**2, (path,)))
        if size == 8:
            export_curves(output_dir / "fig04_greedy_comparison",
                          [("baseline", "Baseline", saved["histories"], 1, (path,))])
            export_stopping(output_dir / "fig06_stopping", path, saved)
    export_curves(output_dir / "fig07_size_transfer", transfer, normalized=True)

    depth = []
    for value in (2, 3, 5, 7):
        name = f"num_layers_{value}"
        case = ADVANCED / "Num_layers" / name
        print(f"Evaluating saved checkpoint in {case.relative_to(ROOT)}", flush=True)
        config_path = case / "test_policy.yaml"
        config = yaml.safe_load(config_path.read_text())
        sources = (config_path, case / config["checkpoint"], case / config["ising_model"])
        depth.append((name, f"$K={value}$", evaluate_samples(case), 1, sources))
    export_curves(output_dir / "fig09a_message_passing", depth)
    export_embedding(output_dir)

    exploration = []
    for schedule in SCHEDULES:
        path = ADVANCED / "Exploration" / f"epsilon_{schedule}" / "energy_histories.json"
        samples = [(sample["rl"], sample["greedy"]) for sample in json.loads(path.read_text())]
        label = "$" + schedule.replace("_to_", r"\to ") + "$"
        exploration.append((f"epsilon_{schedule}", label, samples, 1, (path,)))
    export_curves(output_dir / "fig14_exploration", exploration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT / "data")
    parser.add_argument(
        "--refresh-embedding", action="store_true",
        help="Only rerun the embedding checkpoints and replace their saved trajectories, exports and plots",
    )
    args = parser.parse_args()
    if args.refresh_embedding:
        export_embedding(args.output_dir, refresh=True)
    else:
        export(args.output_dir)
    print(f"Saved plot data to {args.output_dir}")


if __name__ == "__main__":
    main()
