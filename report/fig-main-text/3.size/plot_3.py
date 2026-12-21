import numpy as np
from matplotlib import pyplot as plt
import os

outdir = "report/fig-main-text/3.size/fig3.pdf"

size = [8, 12, 16, 20, 24]
c = ["C0", "C1", "C2", "C3", "C4"]
linestyle = ["-", "--", "-.", "dotted", (0, (3, 1, 1, 1, 1, 1))]
data = {}

for s in size:
    data[s] = np.load(f"report/data/fig07_size_transfer/L{s}.npz", allow_pickle=True)

plt.figure(figsize=(3.42, 2.8))
for i, s in enumerate(size):
    plt.plot(data[s]["x"], data[s]["y"], color=c[i], linestyle=linestyle[i], label=f"L={s}")
    plt.fill_between(data[s]["x"], data[s]["y_lower"], data[s]["y_upper"], color=c[i], alpha=0.3)
    plt.scatter(data[s]["marker_x"], data[s]["marker_y"], color=c[i], marker='o')

plt.grid()
plt.xlabel("Flips per spin $t/N$")
plt.ylabel(r"Mean Difference of energy per spin")
plt.axhline(y=0, color="k", linestyle="--")
plt.title(r"Mean of $\frac{1}{N}[E^{\text{best}}_{\text{RL}}(t/N)-E^{\text{best}}_{\text{greedy}}(t/N)]$")
plt.legend()


plt.savefig(outdir, bbox_inches="tight", pad_inches=0.05)