"""Render width-study training and validation losses from TensorBoard logs."""

from pathlib import Path

from matplotlib import rc_context, rcParamsDefault
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPORT = Path(__file__).resolve().parent
STUDY = REPORT.parent / "experiments/2.advanced_test/Embed_dim"
WIDTHS = (8, 16, 32, 64, 96)
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
METRICS = (("train/loss", "Training TD loss", 0.9), ("validation/loss", "Validation TD loss", 0.5))


def main():
    losses = {}
    for width in WIDTHS:
        (event_path,) = (STUDY / f"embedding_dim_{width}").glob("events.out.tfevents.*")
        events = EventAccumulator(str(event_path), size_guidance={"scalars": 0}).Reload()
        for tag, _, _ in METRICS:
            losses[width, tag] = [(record.step, record.value) for record in events.Scalars(tag)]
    max_loss = max(value for series in losses.values() for _, value in series)
    defaults = {key: value for key, value in rcParamsDefault.items()
                if key.startswith("font.") or key == "text.usetex"}
    with rc_context(defaults):
        figure = Figure(figsize=(6.5, 3.4), layout="constrained")
        subfigures = figure.subfigures(2, 1, hspace=0.07)
        for subfigure, (tag, title, weight) in zip(subfigures, METRICS):
            subfigure.suptitle(title, fontsize=9, fontweight="bold")
            axes = subfigure.subplots(1, len(WIDTHS), sharex=True, sharey=True)
            for axis, width, color in zip(axes, WIDTHS, COLORS):
                steps, raw = zip(*losses[width, tag])
                smoothed = [raw[0]]
                for loss in raw[1:]:
                    smoothed.append(weight * smoothed[-1] + (1 - weight) * loss)
                axis.plot(steps, raw, color=color, alpha=0.23, linewidth=0.65)
                axis.plot(steps, smoothed, color=color, linewidth=1.1)
                axis.set(title=f"$d={width}$", xlim=(0, 4000), ylim=(0, 1.03 * max_loss))
                axis.title.set_fontsize(8)
                axis.xaxis.set_major_locator(MultipleLocator(2000))
                axis.yaxis.set_major_locator(MultipleLocator(20))
                axis.grid(axis="y", color="0.9", linewidth=0.7)
                axis.tick_params(labelsize=7, length=2)
                axis.spines[["top", "right"]].set_visible(False)
        figure.supxlabel("Optimizer step", fontsize=9)
        figure.supylabel("Mean squared TD error", fontsize=9)
        figure.savefig(REPORT / "figures/embedding/loss_panels.pdf")


if __name__ == "__main__":
    main()
