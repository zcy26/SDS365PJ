"""Generate reproducible vector illustrations; no training results are used."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


OUTPUT = Path(__file__).resolve().parent / "figures"
BLUE = "#0072B2"
ORANGE = "#D55E00"
INK = "#243746"


def spin(axis, x, y, sign, radius=0.16):
    axis.add_patch(Circle((x, y), radius, facecolor="white", edgecolor=INK, linewidth=1.2, zorder=3))
    axis.add_patch(FancyArrowPatch(
        (x, y - sign * radius * 0.65), (x, y + sign * radius * 0.72),
        arrowstyle="-|>", mutation_scale=9, color=INK, linewidth=1.2, zorder=4,
    ))


def ising_illustration():
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), layout="constrained")
    rng = np.random.default_rng(3650)
    axis = axes[0]
    for x in range(4):
        for y in range(4):
            for dx, dy in ((1, 0), (0, 1)):
                if x + dx < 4 and y + dy < 4:
                    positive = rng.random() > 0.5
                    axis.plot(
                        [x, x + dx], [y, y + dy], color=BLUE if positive else ORANGE,
                        linestyle="-" if positive else "--", linewidth=1.8, zorder=1,
                    )
    for x in range(4):
        for y in range(4):
            spin(axis, x, y, 1 if rng.random() > 0.5 else -1)
    axis.set_title("(a) Spins and fixed signed bonds", fontsize=10, loc="left", pad=10)
    axis.set(xlim=(-0.4, 3.4), ylim=(-0.45, 3.45))

    axis = axes[1]
    corners = [(0, 0), (2, 0), (2, 2), (0, 2)]
    for index, (x, y) in enumerate(corners):
        nx, ny = corners[(index + 1) % 4]
        positive = index != 3
        axis.plot(
            [x, nx], [y, ny], color=BLUE if positive else ORANGE,
            linestyle="-" if positive else "--", linewidth=2,
        )
        spin(axis, x, y, 1, radius=0.18)
    for x, y in ((1, -0.25), (2.25, 1), (1, 2.25)):
        axis.text(x, y, r"$+J_0$", ha="center", va="center", fontsize=10, color=BLUE)
    axis.text(-0.27, 1, r"$-J_0$", ha="center", va="center", fontsize=10, color=ORANGE)
    axis.text(1, 1.15, "Frustrated loop", ha="center", fontsize=10, weight="bold", color=INK)
    axis.text(1, 0.75, r"$\prod_{\mathrm{loop}}\mathrm{sign}(J_{ij})=-1$", ha="center", fontsize=10)
    axis.text(1, -0.6, "All spins up: the negative bond is unsatisfied", ha="center", fontsize=8)
    axis.set_title("(b) Incompatible local preferences", fontsize=10, loc="left", pad=10)
    axis.set(xlim=(-0.65, 2.65), ylim=(-0.75, 2.7))
    for axis in axes:
        axis.set_aspect("equal")
        axis.axis("off")
    figure.legend(
        handles=[Line2D([0], [0], color=BLUE, lw=2, label=r"$J_{ij}>0$: favors alignment"),
                 Line2D([0], [0], color=ORANGE, lw=2, ls="--", label=r"$J_{ij}<0$: favors opposition")],
        loc="outside lower center", ncol=2, frameon=False, fontsize=8,
    )
    figure.savefig(OUTPUT / "ising_schematic.pdf")
    figure.savefig(OUTPUT / "ising_schematic.png", dpi=180)
    plt.close(figure)


def box(axis, x, y, title, body, color=BLUE):
    width, height = 0.285, 0.265
    axis.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F3F7FA", edgecolor=color, linewidth=1.2,
    ))
    axis.text(x + width / 2, y + height - 0.065, title, ha="center", va="center",
              fontsize=9, weight="bold", color=INK)
    axis.text(x + width / 2, y + 0.09, body, ha="center", va="center", fontsize=8.5, linespacing=1.4)


def pipeline_illustration():
    figure, axis = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    axis.text(0.015, 0.97, "(a) One forward pass: a Q-value for every spin", fontsize=10, weight="bold")
    box(axis, 0.015, 0.61, "Graph state", "$e_{ij}=J_{ij}\\sigma_i\\sigma_j$\n$\\mathbf{v}_i=(\\lambda_i,q_i^{(2)},C_i/T)$")
    box(axis, 0.355, 0.61, "Signed GNN", "$K$ message-passing rounds\nTied weights; normalized rows")
    box(axis, 0.695, 0.61, "Pool and decode", "$[\\mathbf{z}_s,\\mathbf{z}_i,t/T]$\nShared MLP $\\longrightarrow Q_\\theta(s,i)$")
    axis.text(0.98, 0.55, "Mask used spins; choose max Q or STOP", ha="right", fontsize=8.5, color=INK)
    axis.text(0.015, 0.43, "(b) Alternate data collection and parameter updates", fontsize=10, weight="bold")
    box(axis, 0.015, 0.08, "Fresh episodes", "New couplings; random spins\n$\\epsilon$-greedy flips; $r=-\\Delta H$", ORANGE)
    box(axis, 0.355, 0.08, "CPU replay", "Store $(s,a,r,s',d)$\nSample uniform minibatches", ORANGE)
    box(axis, 0.695, 0.08, "Double DQN update", "Online choice; target value\nMSE loss; Adam; target sync", ORANGE)
    for y in (0.74, 0.21):
        for x1, x2 in ((0.31, 0.345), (0.65, 0.685)):
            axis.annotate("", xy=(x2, y), xytext=(x1, y),
                          arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
    figure.savefig(OUTPUT / "learning_pipeline.pdf")
    figure.savefig(OUTPUT / "learning_pipeline.png", dpi=180)
    plt.close(figure)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "text.usetex": False, "pdf.fonttype": 42}):
        ising_illustration()
        pipeline_illustration()


if __name__ == "__main__":
    main()
