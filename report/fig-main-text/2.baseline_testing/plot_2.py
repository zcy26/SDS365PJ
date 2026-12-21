import numpy as np
from matplotlib import pyplot as plt
import os

outdir = "report/fig-main-text/2.baseline_testing/fig2.pdf"

baseline = np.load("report/data/fig04_greedy_comparison/baseline.npz", allow_pickle=True)
print(list(baseline.keys()))

plt.figure(figsize=(3.42, 1.5))
plt.plot(baseline["x"], baseline["y"],)
plt.fill_between(baseline["x"], baseline["y_lower"], baseline["y_upper"], color="C0", alpha=0.3, label=r"$\pm 1$ standard error")
plt.scatter(baseline["marker_x"], baseline["marker_y"], label=f"95% ending flip = {baseline['t95']}")
plt.xlabel("Number of total spin flips")
plt.ylabel(r"mean $E_{\text{RL}}-E_{\text{greedy}}$")
plt.legend(loc="lower left")
plt.grid()
plt.savefig(outdir, bbox_inches="tight", pad_inches=0.05)