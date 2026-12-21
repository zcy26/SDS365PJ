import numpy as np
from matplotlib import pyplot as plt
import os

outdir = "report/fig-main-text/1.training_curve/fig1.pdf"

train_loss = np.load("report/data/fig03_training/a_train_loss.npz", allow_pickle=True)
val_loss = np.load("report/data/fig03_training/b_validation_loss.npz", allow_pickle=True)
val_energy_gain = np.load("report/data/fig03_training/c_validation_energy_gain.npz", allow_pickle=True)
# print(list(train_loss.keys()))
# print(list(val_loss.keys()))
# print(list(val_energy_gain.keys()))
# print(train_loss["x_label"], val_loss["x_label"], val_energy_gain["x_label"])
# print(train_loss["y_label"], val_loss["y_label"], val_energy_gain["y_label"])

# plt
fig, ax = plt.subplots(1, 1, figsize=(3.42, 2.5),)
ax.plot(train_loss["x"], train_loss["y_raw"], label="train loss", c="C0")
ax.plot(val_loss["x"], val_loss["y_raw"], label="val loss", c="C1")
ax.set_xlabel(train_loss["x_label"])
ax.set_ylabel("Mean Squared Error")

ax2 = ax.twinx()
ax2.plot([], [], label="train loss", c="C0")
ax2.plot([], [], label="val loss", c="C1")
ax2.plot(val_energy_gain["x"], val_energy_gain["y_raw"], label="val energy gain", color="C2")
ax2.set_ylabel("Validation Energy Gain")
ax2.legend(loc="center right")

plt.savefig(outdir, bbox_inches="tight", pad_inches=0.05)