import numpy as np
from matplotlib import pyplot as plt
import os

outdir = "report/fig-main-text/4.hyperparam/fig4.pdf"

xlabel = ["#layers", "dim", r"average $\epsilon$"]
data_dir = ["report/data/fig09a_message_passing/num_layers_%d.npz",
            'report/data/fig11a_embedding_width/embedding_dim_%d.npz',
            "report/data/fig14_exploration/epsilon_%s_to_%s.npz"]
num_layer = [2, 3, 5, 7]
width = [8, 16, 32, 64, 96]
exploration = [(0, 0), (0.1, 0.1), (0.5, 0.1), (0.25, 0.1), (1, 0.1)]

hyperparams = [num_layer, width, exploration]
final_energy_diff = [[], [], []]
final_energy_std = [[], [], []]

for i, param in enumerate(hyperparams):
    energy_diff = final_energy_diff[i]
    energy_std = final_energy_std[i]
    for p in param:
        if i == 2:
            p = (str(p[0]), str(p[1]))
        data = np.load(data_dir[i] % p, allow_pickle=True)
        energy_diff.append(data["y"][-1])
        energy_std.append((data["y_upper"][-1] - data["y_lower"][-1])/2)

fig, ax = plt.subplots(1, 3, figsize=(3.42, 2), constrained_layout=True, sharey=True)
for i in range(3):
    p = hyperparams[i]
    if i == 2:
        p = [(x[0]+x[1])/2 for x in p]
    try:
        ax[i].scatter(p, final_energy_diff[i],)
        ax[i].errorbar(p, final_energy_diff[i], yerr=final_energy_std[i], fmt="o")
    except Exception as e:
        print(i)
        print(len(p), len(final_energy_diff[i]))
        raise e
    ax[i].set_xlabel(xlabel[i])
    ax[i].grid(True)
ax[0].set_ylabel("best energy diff")
ax[0].set_xticks([3, 5, 7])
# ax[1].set_xscale("log", base=2)
ax[1].set_xticks([8, 32, 64, 96])
ax[2].set_xticks([0, 0.3, 0.5])

plt.savefig(outdir, bbox_inches="tight", pad_inches=0.05)