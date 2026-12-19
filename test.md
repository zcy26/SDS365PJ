# SDS365PJ experiment and plot handoff

This is the handoff for the testing workflow, saved experiments, and interpretation of the figures in **Navigating Spin-Glass Energy Landscapes with Deep Reinforcement Learning**. The report source is [report/main.tex](report/main.tex), and the compiled version is [report/main.pdf](report/main.pdf). Paths below are relative to the repository root. Treat the saved configurations and checkpoint provenance as the source for a historical figure. The live YAML and checkpoint files may have changed since that figure was made.

## 1. What the project does

This Intermediate Machine Learning project studies whether a graph neural network trained with Double DQN can find low-energy configurations of the zero-field Edwards–Anderson Ising spin glass. It is inspired by DIRAC. See [README.md](README.md), [model_architecture.md](model_architecture.md), [Q_NETWORK.md](Q_NETWORK.md), and the report for the implemented method and references.

- A lattice has binary spins and fixed random couplings during a search. The energy is $H(\sigma)=-\sum_{\langle i,j\rangle}J_{ij}\sigma_i\sigma_j$, counting each physical bond once. A spin flip yields reward $H_{\text{before}}-H_{\text{after}}$. With $\gamma=1$, the episode return equals the initial energy minus the **ending** energy. Evaluation also measures the minimum energy discovered anywhere along the trajectory because the policy can move away from it.
- The baseline has periodic square geometry, Gaussian couplings with standard deviation 1, and randomly initialized spins. The network uses signed bond messages, tied message-passing weights, mean graph pooling, and a shared readout with one Q-value per spin. The baseline node features are local stability, the second incident-bond moment, and normalized per-spin flip count. Global progress $t/T$ enters the readout. Keep history enabled for these experiments.
- **RL stopping.** Disallowed spins are masked. STOP has a fixed value of zero and is applied outside the GNN. At test time the policy chooses the best allowed spin if its Q-value is nonnegative. It stops if all allowed Q-values are strictly negative or no spin is available. A Q-value exactly equal to zero permits a flip. Budget exhaustion also ends the episode. The policy estimates future return, so it may keep flipping after first reaching its observed energy minimum.
- **Flip budget and mask.** With `no_regret: true`, RL can flip each spin at most once, giving an effective limit of $\min(T,N)$ flips. Raising `max_flip` above $N$ does not permit more flips with this mask, and changing the configured budget also changes the normalization of history features. If all spins are flipped exactly once, the final configuration is the global inverse of the initial one and has the same energy in the zero-field model. A trajectory that reaches this limit can have a good best energy and a poor ending energy.
- **Naive greedy comparator.** At each step it chooses the spin with the lowest local stability, taking a move if the immediate change in energy is nonpositive. It can revisit spins and stops if all candidate flips increase energy or the common budget is exhausted. Its rule differs from the learned RL rule. A fair comparison here means matching the disorder, initial spins, and configured budget. It is a comparison in flip counts, with the two methods' own action rules and different computation per flip.
- **Training.** [spinglass/reinforcement_learning.py](spinglass/reinforcement_learning.py) handles replay collection, behavior policy, Double DQN targets, optimization, validation, and checkpointing. The online network selects the next spin or STOP. The target network scores the selected spin. A terminal successor or an online STOP decision gives zero bootstrap. Training starts with uniformly random replay warm-up. Later collection uses the configured epsilon schedule. Evaluation and validation use the learned policy without epsilon exploration.

## 2. Changes made during the project

1. Extended [experiments/test_policy.py](experiments/test_policy.py) to evaluate multiple independent matched test instances using a single YAML configuration. Added independent 0/1 switches for the test figures. Replaced the initially discussed RL/greedy energy ratio with **RL energy minus greedy energy**, paired by sample and then averaged.
2. Added the current-energy and best-so-far energy trajectories with paired uncertainty bands, the best-energy scatter, the distribution of final best-energy differences, and the RL minimum-versus-end timing scatter. Added the mean per-instance timing ratio to the timing diagnostic. The standard energy-curve legends are upper right, the distribution legend is upper left, and the other standard test legends are lower right.
3. Added a circle marking the 95% RL trajectory ending flip to the energy curves and added its value to the legends. The standard tester, study comparison scripts, and report use the shared `rl_stopping_flip_95` definition. The circle introduces no change to the energy calculation or the underlying trajectories.
4. Added standalone plots for logged training TD loss, validation TD loss, and mean final validation energy gain. Each has its own YAML flag and smoothing weight. The plots can be recreated from TensorBoard events without training again.
5. Ran or assembled the baseline and four studies: lattice-size transfer, message-passing depth, embedding width, and training exploration. Case folders contain the configurations and results. The report includes grouped plots and an interpretation of the energy, stopping, and loss results.
6. The exploration study required allowing both endpoints 0 and 1 in epsilon validation. At epsilon 1, the collector selects random allowed flips. At epsilon 0, it uses the Q-based policy and its STOP rule. During zero-epsilon collection, the trainer raises an error after 1,000 consecutive episodes that stop before gathering even one transition. The shared 1,000-transition random warm-up still runs for the `0 → 0` schedule.
7. Set up LaTeX in the `IML_project` environment, created the report and schematic figures, and compiled the PDF. The report includes the baseline parameter table in the baseline section. The baseline **current-energy** plot was removed from the report after discussion of its similarity to the baseline best-so-far plot. The standard test command still supports both metrics. Simulated annealing was discussed and deferred, so the figures compare RL with naive greedy.

## 3. Matched testing and raw data

- [experiments/1.initial_test/test_policy.yaml](experiments/1.initial_test/test_policy.yaml) specifies `num_samples: 100`, `lattice_seed: 88`, a periodic $8\times8$ lattice inherited from the saved model with a size override, and `max_flip: 64`. Sample index $s$ uses seed `88 + s` for zero-based $s$, hence seeds 88–187. RL and greedy use the same instance couplings and initial spin configuration. Under the saved settings, the seed for initial spins defaults to that sample's lattice seed. The sample parameter is a count, and all samples use the same configuration and checkpoint.
- Test configuration paths are relative to the process working directory. A YAML `null` override inherits the corresponding saved `ising_model.json` setting. Load the matching saved checkpoint and Ising configuration together. The standard comparison plotting entry point expects `compare_with: greedy`; the evaluator also has an exact-enumeration path for small systems.
- Each history contains **the initial energy at index 0 and one energy per executed flip**. Thus a history of length 33 represents 32 flips. Use the original history length minus one for ending times. Computing it from a padded array incorrectly assigns the plotting horizon to ended episodes.
- The test YAML keys are `plot_mean_energy_difference`, `plot_best_so_far_difference`, `plot_scatter`, `plot_flip_times`, and `plot_best_energy_distribution`. Integer 1 enables the plot, 0 skips it. With one enabled plot the output uses the exact YAML `output` filename. With multiple enabled plots the filename gets a suffix identifying the metric. This means `energy_history.png` alone does not identify the original metric, checkpoint, or test settings.
- `--save-histories energy_histories.json` exports the per-instance lattice seed and the unpadded RL and greedy trajectories. With all figure flags set to 0 it can export histories only. Exploration JSON uses a list of records with `lattice_seed`, `rl`, and `greedy` keys. The transfer cache has a top-level `metadata` and a `histories` list of RL/greedy pairs. Preserve the schema distinction when loading them.

## 4. What each test plot actually shows

### 4.1 Current energy and best-so-far energy

For sample $s$ and method $m\in\{\mathrm{RL},\mathrm{greedy}\}$, let $E_s^m(k)$ be the energy recorded after $k$ flips and $\tau_s^m$ the actual ending flip. At displayed flip $t$ the two measures are

$$
E_s^{m,\mathrm{cur}}(t)=E_s^m(\min(t,\tau_s^m)),
\qquad
E_s^{m,\mathrm{best}}(t)=\min_{0\le k\le\min(t,\tau_s^m)}E_s^m(k).
$$

- **Current-energy difference** asks which policy occupies the lower-energy state at that flip. A stopped policy contributes its last configuration's energy at every later displayed flip.
- **Best-so-far energy difference** asks which policy has found the lower-energy state by that flip. A stopped policy contributes its lowest visited energy at every later displayed flip, even if it finished in a higher-energy state. The minimum includes the initial configuration and is computed separately for each policy and sample before subtraction. Taking a running minimum of the energy difference would answer a different question.
- Both plots use flips on the horizontal axis. The vertical axis is the **mean paired energy difference** $\overline D^q(t)=S^{-1}\sum_{s=1}^S D_s^q(t)$, with $D_s^q(t)=E_s^{\mathrm{RL},q}(t)-E_s^{\mathrm{greedy},q}(t)$ for metric $q$. Negative favors RL, positive favors greedy, and zero is equal mean energy. At flip 0 each matched pair has equal starting energy, so both curves begin at zero.
- **All $S$ pairs stay in the mean at every flip.** If greedy has ended and RL continues, hold greedy's appropriate energy fixed and update RL from its own history. The same rule holds if RL ends first. If both have ended, keep the pair's constant difference in the sum with the same weight. The denominator remains 100 in these studies. This is not an average of just the unfinished runs.
- The report uses equal weighting across instances. Weighting or dividing by each sample's original total energy was discussed but not used. Initial total energy can be signed and close to zero, and such scaling can make small-denominator cases dominate. For cross-size comparison we use a physical scale, the number of spins $N$.
- Best-so-far energies for individual methods are nonincreasing, but **their difference need not be monotonic**. For example, RL and greedy running minima of $(-8,-7)$ give a difference of $-1$. If those minima become $(-9,-10)$, both methods improved but their difference rose to $+1$. After all greedy histories end, the mean best-so-far difference can only stay flat or improve downward as RL finds new minima. In that same interval, the current-energy difference can move upward if the still-active RL runs collectively move to worse configurations.
- The curves often look similar when policies end near their best visited energy. Compare both when diagnosing extra flips. Once both policies finish, the current mean minus the best-so-far mean equals the mean RL ending-to-minimum gap minus the analogous greedy gap. For this greedy comparator the greedy gap is zero, because its accepted moves never increase energy.

### 4.2 Shaded uncertainty band

At each flip, compute the sample standard deviation of the **paired differences** with denominator $S-1$, then divide by $\sqrt S$. Equivalently,

$$
\mathrm{SE}_q(t)=
\sqrt{\frac{\sum_s[D_s^q(t)-\overline D^q(t)]^2}{S(S-1)}}.
$$

The band is $\overline D^q(t)\pm1\,\mathrm{SE}_q(t)$. It describes pointwise variation of the estimated mean across test instances with the trained policy fixed. It is neither the spread of individual outcomes nor a 95% confidence interval, and it does not include training-seed variability. The 95% stopping circle has no connection to the uncertainty band. The standard tester omits the band for a one-sample test. Overlap of bands does not establish a statistical tie between two settings. A formal setting-to-setting comparison would use differences between the two settings on matched test instances and address training-seed variation separately.

### 4.3 Shared horizon, padding, and long tails

- A single-setting figure goes to the largest actual ending flip among its RL and greedy trajectories.
- In each depth, embedding-width, or exploration energy overlay, **all settings are extended to the longest trajectory across all settings, both methods, and all samples in that overlay**. In the reported studies this common endpoint is 64. In symbols, $t_{\mathrm{plot}}=\max_{a,s,m}\tau_{a,s}^m$ over setting $a$, sample $s$, and method $m$. The rule holds for both current and best-so-far overlays. Each trajectory carries forward its relevant energy after termination.
- One trajectory reaching flip 64 is sufficient to extend the entire figure to flip 64. If the other 99 pairs in that setting both ended by flip 32, those 99 pairs still contribute fixed differences. Other settings also stay on the figure through 64 even if all their runs ended much earlier. A flat tail can mean padded ended runs, active runs that change no recorded minima, or offsetting movements. A changing late tail can be driven by only a few active runs. Read the timing panels and marker to find out when runs ended.
- The lattice-size transfer plot uses each lattice size's own observed horizon before rescaling. The horizontal axis is flips per spin, $t/N$, and the vertical axis is the mean paired best-energy difference divided by $N$. The uncertainty band is also divided by $N$. This compares search progress and energy on an intensive scale. It does not compare equal wall-clock times or equal numbers of distinct spins visited by both algorithms.

### 4.4 The 95% circle on an energy curve

The circle is at $t_{95}$, the **first flip by which at least 95% of the RL trajectories for that setting have ended**. For $S$ test instances, sort the actual RL ending flips and take the $\lceil0.95S\rceil$-th value (one-indexed). For 100 instances, this is the 95th value. Ties can mean more than 95 runs have ended at that flip. Zero-flip trajectories enter at zero. A run at its flip limit counts as ending at that limit. Greedy ending times are not used to compute the circle.

The circle's horizontal coordinate is $t_{95}$, or $t_{95}/N$ on the transfer plot. Its vertical coordinate is just the ordinary paired energy mean at that flip. The legend lists the threshold for each curve. The same setting has the same horizontal marker in both metrics. The averaging rule does not change at the circle, and greedy can still affect the energy curve after it. The circle alone does not tell why the runs ended, how many ended on their minimum, or how far the last few runs continued. For example, the frozen baseline has $t_{95}=29$ and 97 RL runs ended by flip 29. All RL runs ended by flip 31. The greedy maximum of 32 sets the baseline's plotted endpoint.

### 4.5 Best RL energy versus best greedy energy scatter

One point per matched test instance. **X** is the lowest greedy energy anywhere in its trajectory. **Y** is the lowest RL energy anywhere in its trajectory. The reference line is $y=x$. A point below the line favors RL, one above favors greedy, and one on it represents equal energies. Coordinates are total energies in the report's per-size scatter panels, even though the size-transfer overlay uses per-spin units. Points can overlap. A scatter point uses final **best visited** values, not necessarily the two ending configurations. It is a comparison with greedy, without a certificate of ground-state recovery.

### 4.6 Distribution of final best-energy differences

For each instance, subtract greedy's lowest visited energy from RL's lowest visited energy. **X** is that signed difference and **Y** is the number of instances in a bin. Left of zero favors RL. Right of zero favors greedy. The zero reference indicates equal energy. The standard plot reports RL win, tie, and loss fractions, using an absolute tie tolerance of $10^{-5}$. A density plot and a histogram of current or ending energies would answer different questions. The depth report uses a common binning scheme and a consistent comparison across depth panels.

### 4.7 First minimum flip versus ending flip for RL

Each point is one RL test instance. **X** is $t_{\min}$, the **first** flip where the RL trajectory attains its overall minimum. **Y** is $t_{\mathrm{end}}$, the actual number of executed flips. Flip zero is eligible as the minimum. Use unpadded histories. The ending flip includes learned STOP, budget exhaustion, or exhaustion of the allowed spins.

- On $y=x$, the run ends at the first time it reached its minimum. A point above the diagonal means additional flips were taken after first reaching the minimum. Those flips could return to the same minimum. To detect how much energy was lost on ending, use $E_{\mathrm{end}}-E_{\min}$ in addition to timing.
- Coincident points can represent several instances. A row of points at the budget needs separate interpretation from early endings. If the budget and once-per-spin limit coincide, the history lengths alone need not distinguish those two forced-ending mechanisms.
- When the standard timing plot reports a ratio it averages $t_{\min,s}/t_{\mathrm{end},s}$ across episodes with $t_{\mathrm{end},s}>0$. This is the mean of per-instance ratios. Zero-flip episodes make that ratio undefined and are excluded only from this ratio. They remain valid observations in the timing scatter, energy curves, and ending quantile. A value near one indicates little time between first minimum and end. It does not quantify the ending energy gap.

## 5. What each training plot actually shows

All three training plots use **optimizer steps** on the horizontal axis. A training period contains a collection phase and 50 optimizer steps in the baseline. A period is not an epoch over a fixed dataset.

| Plot and YAML key | TensorBoard scalar | Vertical axis and interpretation |
| --- | --- | --- |
| Training TD loss, `plot_train_loss` | `train/loss` | Mean squared TD error for the current replay minibatch. Recorded each optimizer step. It reflects prediction fit to moving targets and the sampled replay distribution. |
| Validation TD loss, `plot_validation_loss` | `validation/loss` | Mean squared TD error on transitions generated by greedy evaluation of the learned policy on a fixed pool of validation lattices. The policy, visited states/actions, and bootstrap targets can change during training. It is possible for validation loss to be smaller than training loss. When no validation flips occur, the recorded loss is infinite. |
| Mean final validation energy gain, `plot_validation_energy_gain` | `validation/mean_final_energy_gain` | Mean $E_{\mathrm{initial}}-E_{\mathrm{end}}$ across validation episodes. Higher is better. This measures ending energy and does not replace it with the best intermediate energy. It is the default selection criterion for the best checkpoint. |

The training YAML syntax is e.g. `plot_train_loss: 1 0.9`, `plot_validation_loss: 1 0.5`, `plot_validation_energy_gain: 1 0.2`. The first value is 0/1, the second is an optional exponential moving average weight $\alpha\in[0,1)$. An integer flag alone also works. Weight 0 disables smoothing. The EMA starts at the first recorded point, then updates as $\widetilde x_k=\alpha\widetilde x_{k-1}+(1-\alpha)x_k$. The darker trace is the EMA, and the faint trace shows raw values when smoothing is enabled. EMA runs over observations in that series, so a validation EMA observation represents a different step interval than a training observation. Smoothing does not change recorded data, the training objective, or checkpoint selection.

[experiments/plot_training.py](experiments/plot_training.py) is standalone. It takes the YAML and optionally `--event-file` to replot a specific run. Without the option it selects the most recently modified event file in `train_dir`. Use the original event file explicitly when reproducing a report figure. Best and latest checkpoints may differ. Lowest TD loss can occur in a checkpoint with lower validation energy gain or weaker test search.

## 6. Experiment results and provenance

### Frozen report baseline

The frozen baseline is a periodic $8\times8$ lattice with unit coupling standard deviation, `random_init: true`, `use_history: true`, `higher_order_stability: 2`, `no_regret: true`, and `max_flip: 64`. The GNN uses 5 tied message-passing rounds, embedding width 64, and normalization floor $10^{-6}$. It has 22,816 trainable parameters. Training uses CPU, global seed 42, $\gamma=1$, Adam learning rate $3\times10^{-4}$, 1,000 warm-up transitions, 200 new transitions per period, replay capacity 5,000, minibatch 64, 80 periods × 50 updates, target synchronization every 5 periods, and an epsilon schedule of 0.25 to 0.1 by period 60. It uses 5 fixed validation lattices, with a validation evaluation every 25 optimizer steps within a period.

- [report/baseline/provenance.json](report/baseline/provenance.json) records the report run's event file and checkpoint metadata. Its best checkpoint is period 71 / step 3,550 with mean final validation energy gain 75.6371 and validation loss 0.86883. The latest checkpoint at step 4,000 had gain 74.8748 and lower validation loss 0.41700. This is a concrete reason to check the search metric as well as the loss.
- The reported best-energy advantage appears after approximately flips 15–16. The final best-so-far mean difference is −4.6488 energy units. RL wins on 81, ties on 0, and loses on 19 of the 100 matched best-energy comparisons. The mean RL timing ratio is 0.963. The 95% ending marker is flip 29.
- The live `experiments/1.initial_test/train_double_dqn.yaml` was observed with **3 validation lattices**, and the live `best_checkpoint.ckpt` has different bytes from the report baseline. Use the report's frozen YAML under [report/baseline/](report/baseline/) and the checkpoint at `experiments/2.advanced_test/HighDim_pred/baseline_checkpoint.ckpt` for the report policy. The depth-5 and width-64 best weights have the same SHA-256 as that frozen checkpoint in this checkout. The initial-test figures and `energy_history.png` can represent other runs. The settings for the earlier standalone `energy_history.png` figure discussed in chat were not conclusively recovered.
- The selected baseline training event file named in provenance is absent from the current checkout. The training plot snapshots are saved in `report/figures/baseline/`. The depth-5 and width-64 folders have their own recorded training metrics. Check the provenance before treating them as the original baseline event log.

### Transfer to larger lattices

[experiments/2.advanced_test/HighDim_pred/](experiments/2.advanced_test/HighDim_pred/) uses one frozen baseline checkpoint trained at $L=8$. There is no larger-lattice retraining. Size and flip budget change together, with $T=N=L^2$. Each case is in `size_<L>_max_flip_<T>/`. The manifest stores the checkpoint hash, checkpoint step, seeds, and cases.

| Side length $L$ | Flip budget | Final mean best difference per spin | RL wins / 100 | RL $t_{95}$ | $t_{95}/N$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 64 | −0.07264 | 81 | 29 | 0.453 |
| 12 | 144 | −0.07899 | 97 | 58 | 0.403 |
| 16 | 256 | −0.07461 | 100 | 98 | 0.383 |
| 20 | 400 | −0.06723 | 99 | 152 | 0.380 |
| 24 | 576 | −0.07640 | 100 | 215 | 0.373 |

The normalized curves are similar and cross into RL's favor around 0.21–0.25 flips per spin. Large sizes have more wins counted by instance, but the final **per-spin mean advantage is not monotonic in size**. This distinction matters when someone says the larger systems perform better. Reusing seed numbers across different sizes shares parts of the random arrays, so treat the size trends as descriptive. The absolute 95% ending flip increases as lattices grow, while the fraction of the budget at the marker decreases. The report shows one normalized overlay and a separate two-row, four-column figure for sizes 12, 16, 20, and 24. The first row contains best-energy scatters, the second contains RL timing scatters.

### Message-passing depth

[experiments/2.advanced_test/Num_layers/](experiments/2.advanced_test/Num_layers/) contains `num_layers_2`, `num_layers_3`, `num_layers_5`, and `num_layers_7`. Separate training runs change the number of message-passing rounds with tied weights, so each model has the same 22,816 trainable parameters. The report includes the two four-curve overlays and a two-row, four-column figure with per-instance difference histograms above RL timing panels.

| Rounds | Final mean best difference | Final mean current difference | Wins / ties / losses | RL $t_{95}$ |
| ---: | ---: | ---: | --- | ---: |
| 2 | +0.01 | +1.07 | 42 / 2 / 56 | 28 |
| 3 | −3.42 | −2.37 | 77 / 1 / 22 | 30 |
| 5 | −4.65 | −4.21 | 81 / 0 / 19 | 29 |
| 7 | −4.36 | −2.25 | 80 / 5 / 15 | 34 |

The large jump is between 2 and 3 rounds. Five rounds has the lowest mean best and ending energy in this test. Seven rounds leads earlier than five and has the highest mean final validation gain among these depth checkpoints. Seven rounds continues after its first minimum in 65 cases versus 20 for five rounds, and ends 2.11 units above its own minimum on average versus 0.44. Two rounds reaches the 95% threshold earliest, yet one two-round trajectory reaches 64 and sets the shared horizon for every curve. That is an example where a short 95% threshold and a long maximum describe the same population.

### Embedding width

[experiments/2.advanced_test/Embed_dim/](experiments/2.advanced_test/Embed_dim/) contains `embedding_dim_8`, `embedding_dim_16`, `embedding_dim_32`, `embedding_dim_64`, and `embedding_dim_96`. Width 96 replaced the proposed width 128. The training uses five tied message-passing rounds. The parameter counts are 388, 1,480, 5,776, 22,816, and 51,120. The report includes both five-curve test overlays, a 2 × 5 loss figure with training above validation, and a separate five-panel timing figure.

| Width | Final mean best difference | Final mean current difference | RL $t_{95}$ | Instances continuing after first minimum |
| ---: | ---: | ---: | ---: | ---: |
| 8 | −1.67 | −1.14 | 30 | 69 |
| 16 | −3.29 | +2.69 | 42 | 63 |
| 32 | −2.04 | −1.04 | 32 | 68 |
| 64 | −4.65 | −4.21 | 29 | 20 |
| 96 | −3.61 | −3.16 | 27 | 16 |

Width 64 has the strongest both-mean test outcome in this sweep. Width 96 has the lowest late training and validation TD losses. Width 16 illustrates the split between finding good states and keeping them. It ends about 5.99 units above its own visited minima on average. It has the latest 95% marker, 24 trajectories beyond flip 32, and two that reach the 64-flip limit. Those two extend both width overlays to 64. Widths 64 and 96 end roughly 0.44 and 0.45 units above their own minima on average. Different embedding sizes can consume different numbers of random draws at initialization, so the same global seed does not guarantee identical validation lattices across widths. The test instances are matched.

### Exploration

[experiments/2.advanced_test/Exploration/](experiments/2.advanced_test/Exploration/) contains five `epsilon_*` case folders with saved weights, loss plots, phase logs, raw training metrics and test trajectories. These saved cases use **10 validation lattices**, unlike the report baseline and the depth/width studies, which use 5. Tests share the same 100 test instances and use no exploration. The report includes the five best-so-far curves, the five current-energy curves, and five RL timing panels.

| Training epsilon schedule | Final mean best difference | Final mean current difference | RL best-energy wins / 100 | RL $t_{95}$ | RL runs at flip limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.0 → 0.1 | −0.65 | +0.18 | 51 | 30 | 0 |
| 0.5 → 0.1 | −2.93 | −1.39 | 72 | 31 | 1 |
| 0.25 → 0.1 | −4.09 | +2.62 | 84 | 64 | 6 |
| 0.1 → 0.1 | −5.49 | −5.05 | 94 | 27 | 0 |
| 0.0 → 0.0 | −5.41 | −2.21 | 86 | 35 | 2 |

- Constant 0.1 has the strongest mean results and the most wins in this sweep. Every RL trajectory for this setting ends by flip 30. Both plotted curves still reach 64 because they share a horizon with the late trajectories of other settings.
- The 0.25 → 0.1 schedule has only 94 runs ended by flip 63, as six reach flip 64. The 95% marker is therefore at the budget, even though medians across the five schedules are 24–27. At flip 32, all greedy runs and 85 RL runs for this schedule have ended. The best-so-far mean stays at −4.09 from flip 32 through 64, while the current mean rises from −2.07 to +2.62. The remaining moves alter active configurations without improving their recorded minima. The average RL ending-to-minimum energy gap is 6.71, versus 0.44 for constant 0.1.
- The zero-epsilon schedule still had the random replay warm-up. It has similar best mean energy to constant 0.1, but a weaker ending mean energy. These rankings are one-run-per-setting findings on the saved checkpoints. The test standard-error bands do not measure whether a ranking would repeat across training seeds.

## 7. Files and replotting without retraining

| Need | Files and workflow |
| --- | --- |
| Project implementation | `spinglass/ising.py` for lattices, energy, and flips. `spinglass/graph_features.py` for PyG features. `spinglass/q_network.py` for the GNN. `spinglass/reinforcement_learning.py` for the policy and trainer. `experiments/train_double_dqn.py` and `experiments/test_policy.py` are the CLI entry points. |
| Depth and width training data | Their case folders contain TensorBoard events and `training_metrics.csv`, alongside YAMLs, checkpoints, Ising configs, logs, and plot files. The CSV may leave validation fields blank at steps with no validation observation. Their comparison scripts evaluate saved checkpoints to reconstruct the unpadded RL/greedy trajectories. No separate raw per-instance JSON is required by these scripts. |
| Exploration training and testing data | Each case contains `training_metrics.csv`, a TensorBoard event file, checkpoint files, and `energy_histories.json`. These support plotting the exploration energy curves from cache. The exploration runner exports training metrics and histories as part of the run. |
| Transfer testing data | Each case contains `energy_histories.json` and `rescaled_best_energy_difference.csv`. The CSV columns are flips per spin, mean best difference per spin, and its standard error. `plot_rescaled.py` reads matching caches and can regenerate the normalized overlay. `run_tests.py` runs test-only cases using the frozen checkpoint. |
| Report figures | `report/make_stopping_threshold_figures.py` generates the eight annotated energy-difference charts used in the report, from cached transfer/exploration histories and saved depth/width checkpoints. The report also has generators for schematics, depth instance panels, width loss panels, exploration/width timing panels, and transfer instance panels. Already generated figures live in `report/figures/`. |
| TensorBoard logs | Event files contain raw training scalars. Removing them leaves saved weights and existing images intact but prevents event-based replotting of those runs unless the scalars were exported separately. Keep the study logs tied to the report. |
| Rebuild the PDF | With the repository's `IML_project` environment active, run `cd report && tectonic --only-cached main.tex` if its TeX resources are already cached. Tectonic 0.17.0 is listed in `environment.yml`. The source has an intentionally blank author line. |

Example commands, after activating `IML_project`. These use the working directory to resolve relative YAML paths.

```bash
# Replot raw and smoothed training metrics from a case's existing event file.
cd experiments/2.advanced_test/Embed_dim/embedding_dim_64
python ../../../plot_training.py train_double_dqn.yaml --event-file events.out.tfevents.1797643622.Luchangs-MacBook-Air.local.82871.0

# From the repository root, regenerate the report's energy overlays without training.
python report/make_stopping_threshold_figures.py
```

From any case directory, use the relative path to `experiments/test_policy.py` and its saved `test_policy.yaml`; optionally provide `--save-histories`. A test or plot generator can overwrite existing outputs with the same names. For a repro check, use an isolated output folder or a copied YAML with paths adjusted. A new training run in an existing output directory can replace checkpoint and plot files. The depth, width, and exploration sweep launchers guard their case directories by refusing to overwrite nonempty cases. Treat the copied per-case YAMLs as historical inputs, since the live templates are mutable.

## 8. Boundaries for future interpretation

- These experiments compare low-energy search and stopping with naive greedy on fixed held-out lattices. A smaller best visited energy is evidence of beating this comparator on a particular instance. It does not establish a ground state without an exact reference.
- If a newer baseline fails to stop, first verify the exact checkpoint, validation-pool size, seeds, Ising episode options, and budget against the frozen case. Inspect the actual ending times and, if needed, the allowed Q-values at the last decisions. A curve drawn through flip 64 is insufficient evidence on its own. A run reaching the limit must be distinguished from an early learned STOP, and finding a good minimum must be distinguished from ending there.
- Preserve both current and best-so-far metrics when comparing new settings. The best curve is the main search-quality result. The current curve and per-instance timing/energy gaps show whether the policy keeps the benefit at termination. Keep `use_history` enabled for comparisons against the saved models, and keep one clearly identified setting change per sweep.
- Compare across independent training seeds before drawing broad hyperparameter conclusions. Treat reused test seeds and the reported test-instance standard errors as useful for matched evaluation, without claiming they measure training uncertainty.
- Repository snapshot before writing this handoff showed commit `7c02d35` (Add experiment results and update project report) at local `main` and the locally recorded `origin/main`. One previously tracked TensorBoard file in `experiments/1.initial_test/` was deleted locally and outside the scope of this note. This handoff does not change any experiment code, regenerate results, or alter Git history.
