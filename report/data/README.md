# Report plot data

Each NumPy `.npz` file holds one subplot, curve, or scatter series. Arrays are in plot order and load with `np.load(path, allow_pickle=False)`. The `source_files` array lists repository-relative input paths. Scalar fields support `.item()`.

| Figure | Files | Source directory under `experiments/2.advanced_test/` |
| --- | --- | --- |
| 3a–c | `fig03_training/a_train_loss.npz`, `b_validation_loss.npz`, `c_validation_energy_gain.npz` | `Num_layers/num_layers_5/` TensorBoard event file. EMA settings come from `report/baseline/train_double_dqn.yaml`. |
| 4 | `fig04_greedy_comparison/baseline.npz` | `HighDim_pred/size_8_max_flip_64/energy_histories.json` |
| 6 | `fig06_stopping/baseline.npz` | `HighDim_pred/size_8_max_flip_64/energy_histories.json` |
| 7 | `fig07_size_transfer/L{8,12,16,20,24}.npz` | `HighDim_pred/size_{L}_max_flip_{L²}/energy_histories.json` for each size |
| 9a | `fig09a_message_passing/num_layers_{2,3,5,7}.npz` | Checkpoint evaluation with the saved test settings in `Num_layers/num_layers_{2,3,5,7}/` |
| 11a | `fig11a_embedding_width/embedding_dim_{8,16,32,64,96}.npz` | Checkpoint evaluation with the saved test settings in `Embed_dim/embedding_dim_{8,16,32,64,96}/` |
| 14 | `fig14_exploration/epsilon_{schedule}.npz` | `Exploration/epsilon_{schedule}/energy_histories.json`, in legend order `1_to_0.1`, `0.5_to_0.1`, `0.25_to_0.1`, `0.1_to_0.1`, `0_to_0` |

## Array fields

- **Figure 3** uses `x` for optimizer steps, `y_raw` for the faint line, and `y_ema` for the darker line. `ema_weight` is the weight on the previous EMA value. Panels a, b, and c contain 4,000, 160, and 160 points, respectively. The validation gain is initial minus final energy.
- **Figure 6** uses `x` for the first flip reaching the RL minimum and `y` for the ending flip. The 100 points are in `lattice_seed` order, including coincident points. `diagonal_x` and `diagonal_y` give the equality line and axis limits. `annotation` is the plotted text. `mean_minimum_to_end_ratio` gives its unrounded value, and `zero_flip_count` records how many episodes were excluded from it.
- **Figures 4, 7, 9a, 11a, and 14** use `x` for flips and `y` for the mean paired best-so-far RL minus greedy energy. `y_lower` and `y_upper` are the shaded edges, and `se` is the band's half-width. `marker_x` and `marker_y` are the plotted 95% stopping point. `t95` counts unnormalized flips, `zero_y` gives the horizontal reference level, and `n_samples` is the number of paired instances. Figure 7 divides both axes by `scale` (the number of spins) and uses each size's own flip range. Figures 9a, 11a, and 14 each use a common range of 0–64 flips. Figure 4 covers 0–32 flips.

For example, this replots the Figure 4 line, band, threshold marker, and zero reference.

```python
import matplotlib.pyplot as plt
import numpy as np

with np.load("report/data/fig04_greedy_comparison/baseline.npz") as d:
    color = d["color"].item()
    flips, mean = d["x"], d["y"]
    plt.fill_between(flips, d["y_lower"], d["y_upper"], color=color,
                     alpha=d["band_alpha"].item(), linewidth=0)
    line, = plt.plot(flips, mean, color=color, linestyle=d["linestyle"].item(),
                     label=d["legend_label"].item(), linewidth=1.9,
                     marker="o", markevery=[d["t95"].item()], markersize=7.5,
                     markeredgecolor="white", markeredgewidth=0.8)
    if d["dashes"].size:
        line.set_dashes(d["dashes"])
    plt.axhline(d["zero_y"].item(), color="0.45", linestyle="--", linewidth=0.9)
    plt.legend(title="95% RL ending flip")
plt.show()
```

## Match to the report

- Figures 3 and 6 reproduced pixel for pixel using the original plotting functions. The event file named in `report/baseline/provenance.json` is absent, and the event file currently in `experiments/1.initial_test/` contains different values. The five-layer and width-64 advanced runs contain identical TensorBoard scalar sequences and both have PNGs identical to the report snapshots. The size-8 transfer histories give the exact plotted stopping scatter.
- Figures 4, 7, and 14 replotted from the archives matched the report figures pixel for pixel at 300 dpi. Figure 4 has `t95 = 29` and a final mean near `−4.648807`.
- For Figures 9a and 11a, the export reruns the saved checkpoints on test seeds 88–187. The mean, standard error, band edges, and stopping markers are computed from the resulting RL and greedy energy histories. At 300 dpi, the Figure 9a replot matched pixel for pixel. The Figure 11a replot differed at 24 of 2,868,750 pixels. The original per-instance trajectories were unavailable for a numerical comparison.

To regenerate the archives in the project environment, run `python report/export_plot_data.py` from the repository root. The script reads experiment outputs and evaluates saved checkpoints. `--output-dir` selects another destination.
