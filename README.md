# SDS365PJ

## Goal

Find ground states or low-energy configurations of the Edwards–Anderson spin glass. On a graph $G=(V,E)$ with $N$ spins and $M$ undirected bonds, the energy is

$$
H_J(\boldsymbol{\sigma})=-\sum_{\langle i,j\rangle\in E}J_{ij}\sigma_i\sigma_j,
\qquad \sigma_i\in\{-1,+1\}.
$$

The couplings $J_{ij}$ are fixed during a search. Each undirected bond is counted once in the energy.

## Basic Approach

We formulate the search as a sequence of single-spin flips. The Q-network scores each candidate flip from the current graph state. Its purpose is to estimate the future value of a move, which can differ from its immediate energy change. The design is inspired by DIRAC [1] and uses the simpler encoder specified in [model_architecture.md](model_architecture.md).

### Finite-Horizon Deep Q-Learning

1. The environment state is $s_t=(J,\boldsymbol{\sigma}_t,\mathbf C_t)$, where $C_i$ is the number of times spin $i$ has been flipped. The specified initial state has all spins $+1$ and all counts zero. An action $a=1,\dots,N$ flip exactly one spin, or stop.
2. An action flips one spin and increments its count. By default, every spin is available at each nonterminal step. Set `no_regret=True` to restrict flips to spins with $C_i=0$ during exploration, evaluation, and target calculation. The episode has a positive flip budget $T$, which may exceed $N$, and $t=\sum_i C_i$ counts the flips used. With `no_regret=True`, exhausting the set of available spins ends the episode. The network produces one score per spin.
3. Flipping spin $i$ changes the energy by $\Delta H_i=2\sum_{j\in\mathcal N(i)}J_{ij}\sigma_i\sigma_j$. A reward defined as energy reduction would therefore be $-\Delta H_i$, which is the reward.
<!-- 4. The repository implements the Q-network and graph feature preparation. [The training-step example](examples/training_step.py) illustrates one TD update on fixed transitions using separate online and target networks. -->

### Learning Algorithm
The Q-function $Q_\theta(s, a)$ is parameterized as a GNN using the architecture below. $Q(s, \text{stop})=0$.
Each training run uses one lattice geometry, such as square or Kagome, with $N$ and $M$ fixed. The initial spins can be all-up or random.

Warm-up and each on-the-fly collection period call `roll_out` with a fixed exploration rate and start on a fresh graph. The function runs as many episodes as needed and returns a list of exactly `num_data` spin-flip transitions. `STOP` ends the episode without adding a replay entry. If the quota is reached mid-episode, the last flip remains nonterminal in replay.

1. **Episode setup.** Sample a new graph with fresh bond couplings at the start of every episode, during both replay warm-up and on-the-fly data generation. Keep those couplings fixed until the episode ends.
2. **Replay warm-up.** Call `roll_out` with `num_data=num_initial_data` and `epsilon=2`. Values of $\epsilon\geq1$ select a spin uniformly at random without evaluating the Q-network or drawing an exploration coin toss. Each replay entry is a flip transition $(s, a, r, s', \text{done})$, where $r$ is the reward and $s'$ is the configuration after the flip. A flip that exhausts the budget stores its resulting configuration with `done=True`.
3. On-the-fly data preparation and training: Each training period has 2 steps: $\epsilon$-greedy generation of data and training. Make a copy of $Q$ and fix its parameter $Q_{\bar{\theta}}$ (the target network), and flush it every `periods_to_flush_target` periods to the latest online network.
   1. **Data generation.** Keep $\epsilon$ fixed within each `roll_out` call. It changes linearly from `epsilon_init` in the first period to `epsilon_final` at `epsilon_anneal_periods` and stays there for later periods. By default, annealing ends in the last training period. An annealing period of zero or one uses `epsilon_final` from the start. Both epsilon values must lie in $[0,1]$. Collect `num_data_per_period` flips by choosing the online network's greedy action with probability $1-\epsilon$ or sampling a random flip with probability $\epsilon$. Append the flips to replay and discard the oldest entries beyond `buffer_size`. If the policy stops or the flip budget is exhausted before reaching the quota, start a new episode with fresh couplings. At $\epsilon=0$, collection raises an error after 1,000 consecutive immediate stops.
   2. Train for `num_steps_per_period` epochs ("double DQN" with $\gamma=1$): Draw `minibatch_size` transitions, fit the Bellman target: for $(s, a, r, s')$, choose next-step optimal from the online network: $a_*=\argmax_{a'}Q_\theta(s', a')$ or `stop` if all $Q(s',a)<0$. The target is $y=r+ Q_{\bar{\theta}}(s',a_*)$ if $s'$ is not done and $a_*$ is not stop, else $y=r$. Fit with loss $L=|Q_{\theta}(s,a)-y|^2$ (average over minibatch).
4. Stop after `num_total_periods` periods.


Technical details:
1. Create each lattice on the model's device, which defaults to CUDA. Store independent replay snapshots on CPU so later flips cannot change them. During a training update, move the sampled graphs and global features to the model's device.
2. During evaluation, compare the lowest visited energy with the final energy to assess the stopping policy.
3. Pass `global_seed` to `train_double_dqn` to seed Python, NumPy, and PyTorch, including CUDA. Pass a seed directly to a lattice constructor when creating a reproducible test instance.

Launch training from the checkout with the `IML_project` environment active.

```bash
PYTHONPATH=. python experiments/train_double_dqn.py path/to/config.yaml
```

The YAML file supplies keyword arguments for `train_double_dqn`. Set `device: cpu` for CPU training or `device: cuda` for GPU training. Relative paths such as `train_dir` use the working directory.

Pass `lattice_factory="Square2D"`, `"Square3D"`, or `"Kagome2D"` to `train_double_dqn`, and set the lattice size through `lattice_kwargs`. Before warm-up, the trainer records the lattice name, effective constructor arguments, and `episode_kwargs` (`max_flip`, `random_init`, `higher_order_stability`, `use_history`, and `no_regret`) in `train_dir/ising_model.json`. The trainer infers `node_feature_dim` and `global_features_dim` from the feature settings. Omit both from the trainer's `model_kwargs`. Checkpoints include both widths in `model_kwargs` for reconstructing `SpinGlassQNetwork` directly.

The trainer logs `train/loss` once per optimizer step and always writes `latest_checkpoint.pt` and `best_checkpoint.pt` at the end. `save_every_period` controls intermediate saves. Set it to `0` to save only at the end. If `train_dir` is `runs/experiment`, view the loss with `tensorboard --logdir runs/experiment`.

Set `validate_every_step` to a positive interval to enable validation and supply a positive `validation_lattice_num` for the pool size. The trainer uses fixed bond couplings and initial spins for each validation lattice. At each validation step, `evaluate` runs one greedy episode on every lattice. Each episode's energy gain is its initial energy minus its final energy. The trainer logs the mean over episodes as `validation/mean_final_energy_gain` in TensorBoard and returns it in `TrainingResult.validation_energy_gains`. The trainer also records mean TD loss over collected flips in `validation/loss` and `TrainingResult.validation_losses`, with `inf` when there are no flips. For best-checkpoint selection, `best_saved_by="energy"` (default) maximizes mean energy gain and `best_saved_by="loss"` minimizes TD loss.

To score a fixed test set, call `validation_loss(online=model, transitions=test_transitions, minibatch_size=64)`. Pass `target=target_model` to use a separate network for the bootstrap values.

### Neural Network Architecture

1. **Graph embedding.** The model uses a PyTorch Geometric (PyG) graph. A physical bond is represented by two directed edges carrying the same signed feature $e_{ij}=J_{ij}\sigma_i\sigma_j$. The first node feature is local stability $\lambda_i=\sum_{j\in\mathcal N(i)}e_{ij}$. Callers can append columns such as a spin's normalized flip count $C_i/T$. For $p$ node features, the input tensors are `x` of shape `[N, p]`, `edge_index` of shape `[2, 2M]`, and `edge_attr` of shape `[2M, 1]`. [Graph feature builder](spinglass/graph_features.py)

   The encoder projects the node features to width $d$ with a bias-free linear layer and ReLU. In each of $K$ message-passing layers (`num_layers`), it sums signed neighbor messages.

   $$
   \mathbf m_i^{(k)}=\sum_{j\in\mathcal N(i)}e_{ij}\mathbf h_j^{(k-1)}.
   $$

   Separate linear projections map the neighbor sum and the previous node embedding to width $d/2$. The encoder concatenates the projections, applies ReLU, and concatenates the result with the previous embedding. A residual linear projection maps back to width $d$, followed by per-node $L^2$ normalization with an epsilon floor. The default `tie_weights=True` shares the message-passing weights across layers. Set `tie_weights=False` to give each layer its own weights.

2. **Output layers.** The network averages the final node embeddings within each graph, $\mathbf z_s=\frac{1}{N}\sum_{i\in V}\mathbf z_i$. A shared bias-free MLP takes $[\mathbf z_s,\mathbf z_i,\mathbf f]$ for each spin and predicts its Q-value. The graph-level vector $\mathbf f$ carries episode progress $t/T$ and is shared across all spins in that graph. With $g$ global features, the decoder widths are $(2d+g)\to d\to d/2\to1$, with ReLU after each hidden layer and a linear output. [Q-network implementation](spinglass/q_network.py)

   Set `global_features_dim=1` to use $t/T$ and pass `global_features` with shape `[B, 1]`, one row per graph. For a single graph, use `torch.tensor([[t / T]])`. The default `global_features_dim=0` lets callers omit `global_features`, giving a decoder input width of $2d$. A positive global feature width requires the tensor.

   `SpinGlassQNetwork` accepts a PyG `Data` or `Batch` and returns a tensor of shape `[total_num_nodes]` in input node order. In a batch, PyG offsets edge indices so messages stay within each graph, and the model uses `global_mean_pool` to compute each graph's average independently. To select local action `a` in graph `b`, index the output at `q_values[batch.ptr[b] + a]`. [Q-network usage and examples](Q_NETWORK.md)

## Reference

[1] C. Fan et al., “Searching for spin glass ground states through deep reinforcement learning,” *Nature Communications* 14, 725 (2023).
