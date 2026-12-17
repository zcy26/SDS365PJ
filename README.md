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
2. An action flips one spin and increments its count. Every spin is available at each nonterminal step, including spins that have already been flipped. The episode has a positive flip budget $T$, which may exceed $N$, and $t=\sum_i C_i$ counts the flips used. The network produces one score per spin.
3. Flipping spin $i$ changes the energy by $\Delta H_i=2\sum_{j\in\mathcal N(i)}J_{ij}\sigma_i\sigma_j$. A reward defined as energy reduction would therefore be $-\Delta H_i$, which is the reward.
<!-- 4. The repository implements the Q-network and graph feature preparation. [The training-step example](examples/training_step.py) illustrates one TD update on fixed transitions using separate online and target networks. -->

### Learning Algorithm
The Q-function $Q_\theta(s, a)$ is parameterized as a GNN using the architecture below. $Q(s, \text{stop})=0$.
Each training run uses one lattice geometry, such as square or Kagome, with $N$ and $M$ fixed. The initial spins can be all-up or random.

Warm-up and each on-the-fly collection period call `roll_out` with a fixed exploration rate and start on a fresh graph. The function runs as many episodes as needed and returns a list of exactly `num_data` spin-flip transitions. `STOP` ends the episode without adding a replay entry. If the quota is reached mid-episode, the last flip remains nonterminal in replay.

1. **Episode setup.** Sample a new graph with fresh bond couplings at the start of every episode, during both replay warm-up and on-the-fly data generation. Keep those couplings fixed until the episode ends.
2. **Replay warm-up.** Call `roll_out` with `num_data=num_initial_data` and `epsilon=2`. Values of $\epsilon\geq1$ select a spin uniformly at random without evaluating the Q-network or drawing an exploration coin toss. Each replay entry is a flip transition $(s, a, r, s', \text{done})$, where $r$ is the reward and $s'$ is the configuration after the flip. A flip that exhausts the budget stores its resulting configuration with `done=True`.
3. On-the-fly data preparation and training: Each training period has 2 steps: $\epsilon$-greedy generation of data and training. Make a copy of $Q$ and fix its parameter $Q_{\bar{\theta}}$ (the target network), and flush it every `periods_to_flush_target` periods to the latest online network.
   1. **Data generation.** Call `roll_out` with `num_data=num_data_per_period` and a fixed $0<\epsilon<1$. Use the online network's greedy action with probability $1-\epsilon$, or sample a random flip with probability $\epsilon$. Append the flips to replay and discard the oldest entries beyond `buffer_size`. If the policy stops or the flip budget is exhausted before reaching the quota, start a new episode with fresh couplings.
   2. Train for `num_steps_per_period` epochs ("double DQN" with $\gamma=1$): Draw `minibatch_size` transitions, fit the Bellman target: for $(s, a, r, s')$, choose next-step optimal from the online network: $a_*=\argmax_{a'}Q_\theta(s', a')$ or `stop` if all $Q(s',a)<0$. The target is $y=r+ Q_{\bar{\theta}}(s',a_*)$ if $s'$ is not done and $a_*$ is not stop, else $y=r$. Fit with loss $L=|Q_{\theta}(s,a)-y|^2$ (average over minibatch).
4. Stop after `num_total_periods` periods.


Technical details:
1. Create each lattice on the model's device, which defaults to CUDA. Store independent replay snapshots on CPU so later flips cannot change them. During a training update, move the sampled graphs and global features to the model's device.
2. During evaluation, compare the lowest visited energy with the final energy to assess the stopping policy.
3. For reproducible runs, call `random.seed(...)` and `torch.manual_seed(...)` before training and let training lattices use the global RNG. Pass a seed directly to a lattice constructor when creating a reproducible test instance.

Code: One module for Ising model handling, one module for Deep-Q learning.

### Neural Network Architecture

1. **Graph embedding.** The model uses a PyTorch Geometric (PyG) graph. A physical bond is represented by two directed edges carrying the same signed feature $e_{ij}=J_{ij}\sigma_i\sigma_j$. The first node feature is local stability $\lambda_i=\sum_{j\in\mathcal N(i)}e_{ij}$. Callers can append columns such as a spin's normalized flip count $C_i/T$. For $p$ node features, the input tensors are `x` of shape `[N, p]`, `edge_index` of shape `[2, 2M]`, and `edge_attr` of shape `[2M, 1]`. [Graph feature builder](spinglass/graph_features.py)

   The encoder projects the node features to width $d$ with a bias-free linear layer and ReLU. In each of $K$ message-passing rounds, it sums signed neighbor messages.

   $$
   \mathbf m_i^{(k)}=\sum_{j\in\mathcal N(i)}e_{ij}\mathbf h_j^{(k-1)}.
   $$

   Separate linear projections map the neighbor sum and the previous node embedding to width $d/2$. The encoder concatenates the projections, applies ReLU, and concatenates the result with the previous embedding. A residual linear projection maps back to width $d$, followed by per-node $L^2$ normalization with an epsilon floor. All rounds reuse the same weights.

2. **Output layers.** The network sums the final node embeddings within each graph, $\mathbf z_s=\sum_{i\in V}\mathbf z_i$. A shared bias-free MLP takes $[\mathbf z_s,\mathbf z_i,\mathbf f]$ for each spin and predicts its Q-value. The graph-level vector $\mathbf f$ carries episode progress $t/T$ and is shared across all spins in that graph. With $g$ global features, the decoder widths are $(2d+g)\to d\to d/2\to1$, with ReLU after each hidden layer and a linear output. [Q-network implementation](spinglass/q_network.py)

   Set `global_features_dim=1` to use $t/T$ and pass `global_features` with shape `[B, 1]`, one row per graph. For a single graph, use `torch.tensor([[t / T]])`. The default `global_features_dim=0` lets callers omit `global_features`, giving a decoder input width of $2d$. A positive global feature width requires the tensor.

   `SpinGlassQNetwork` accepts a PyG `Data` or `Batch` and returns a tensor of shape `[total_num_nodes]` in input node order. In a batch, PyG offsets edge indices so messages stay within each graph, and the model uses `global_add_pool` to compute each graph's sum independently. To select local action `a` in graph `b`, index the output at `q_values[batch.ptr[b] + a]`. [Q-network usage and examples](Q_NETWORK.md)

## Reference

[1] C. Fan et al., “Searching for spin glass ground states through deep reinforcement learning,” *Nature Communications* 14, 725 (2023).
