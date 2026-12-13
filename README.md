# SDS365PJ


## Goal

Define the Edwards-Anderson spin-glass model on a graph $G=(V,E)$:
$$
H(\{\sigma_i\}) =-j\sum_{(i,j)\in E}J_{ij}\sigma_i\sigma_j,
$$
where $\sigma_i\in\{-1,+1\}$ are classical spins, and $J_{ij}$ are drawn from a Gaussian distribution.
We want to find its ground state or low-energy state.

## Basic Approach
Finding the ground state of the spin glass is a combinatorial problem, and can be formulated as a markov decision process where we flip one spin in each step to lower the energy. Ref [1] proposes approach it through Reinforcement Learning (RL).

Here we aims at a variation of the RL architecture proposed in [1], which we believed to be slightly more physically reasonable, and also easier to implement.

Following approach: discussed with ChatGPT.

### Finite Horizon Deep-Q learning
For a fixed model ($J_{ij}$ fixed) with $M$ edges and $N$ spins, let $\bm{sigma}\in\{\pm 1\}^N$ be the spin configuration, $\bm{J}\in\mathbb{R}^M$ be the (fixed) edge weights, $\bm{n}\in\mathbb{Z}^N$ be the flip count of each spin (e.g., $n_i=2$ means spin $i$ has been flipped 2 times), and $t$ be the number of actions taken since the initial state. For the RL:
1. One state of the model is $s=(\bm{Sigma}, \bm{J}, \bm{n}, t)$.
2. An action $a\in\{1,\dots,N,\text{stop}\}$ is to flip one spin, or to stop flippin spins.
3. The reward function $R(s,a)$ is the energy change of a flip, or 0 if $a$ is stop.
4. The agent is allowed to do at most $T$ actions (finite-horizon), and we want it to minimize the energy by flippin spins from some initial configurations.

To learn such a spin-flipping agent, we use Deep-Q learning:
1. Parametrize the Q-function as a neural network: $Q_{\theta}(s, a)$.
2. Use DeepQ learning: collect a lot of transition data through simulation / on-the-fly generation: $(s, a, r, s')$.
3. Use Bellman loss: $y=r+\gamma(1-t/T)\max_{a'}Q(s',a')$ if $s'$ does not terminate, or $y=r$ if $s'$ terminate, and use the loss $|y-Q(s,a)|^2$.
4. TODO: need to figure out how to handle termination / stopping.

### Possible Neural Network Architecture
We can implement. Since $R(s, a)$ is deterministic, we can implement $Q(s, a)=R(s,a)+f_\theta(s, a)$. The $f_\theta$ can be implemented as a message passsing graph neural network. The input is $s=(\bm{\sigma}, \bm{J}, \bm{n}, t)$, we output one number on each node $a=1,\dots,N$.

1. Graph Embedding:
    1. Input to GNN:
       1. Define edge features: $e_{ij}=J_{ij}\sigma_i\sigma_j$, which is fully gauge invariant.
       2. Define vertex features $v_i$: flip counts $n_i/T$, local stability $\lambda_i=\sum_{j\in\partial i B_{ij}}$ (or potentially higher moments like sum of $B^2$), degree $d_i$ (if not a regular graph), and history features if necessary (eg time since last flip).
    2. Feature embedding: project features to higher dimension $y_{ij}=W_ee_{ij}+b_e$, $x_i^{(i)}=W_vv_{i}+b_v$ (or possibly through MLP). For simplicity edge features are fixed and node features are updated through message passing.
    3. Message passing update:
       1. Calculate message:
         $$m_{i}^{(k)}=\sum_{j\in\partial i}MLP(x^{(k)}_i,x^{(k)}_j,y_{ij}).$$
       2. message passing:
         $$x_{i}^{(k+1)}=x_{i}^{(k)}+MLP(x_i^{(k)}, m_i^{(k)}).$$
    4. After K layer of message passing, we obtain $x_i^{(k)}$.

2. Output layers:
   1. Graph-level pooling: $z=\sum_i x_i^{(k)}$.
   2. Output: $Q(s,a)=MLP(z, x_a^{(k)})$.


## Reference
[1] C. Fan et al., Nat Commun 14, 725 (2023).
