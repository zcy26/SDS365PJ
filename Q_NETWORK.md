# Spin-glass Q-network

`SpinGlassQNetwork` scores every possible single-spin flip in an Edwards–Anderson spin-glass state. Pass it one PyTorch Geometric (PyG) `Data` object or a `Batch` of states, and it returns **one differentiable scalar per input node**, in the same order as the node features. The network combines a message-passing encoder, an average of node embeddings within each graph, and a shared MLP decoder. The mathematical specification is in [model_architecture.md](model_architecture.md).

## From a spin state to a PyG graph

Each spin is $\sigma_i\in\{-1,+1\}$. An undirected bond $\langle i,j\rangle$ has a fixed coupling $J_{ij}$ and a state-dependent feature $e_{ij}$:

$$
H_J(\boldsymbol{\sigma})=-\sum_{\langle i,j\rangle}J_{ij}\sigma_i\sigma_j,
\qquad e_{ij}=J_{ij}\sigma_i\sigma_j,
\qquad \lambda_i=\sum_{j\in\mathcal N(i)}e_{ij}.
$$

Local stability $\lambda_i$ is the first node feature. It determines the immediate energy change from flipping spin $i$, $\Delta H_i=2\lambda_i$. The network predicts a Q-value from the graph state. Its output is a learned score for the flip, and the forward pass does not flip a spin or calculate a reward.

For a graph with $N$ spins and $M$ undirected bonds, supply these arguments to `build_graph_data`. [graph_features.py](spinglass/graph_features.py)

| Argument | Shape | Meaning |
|---|---|---|
| `couplings` | `[M]` | One finite floating-point value per undirected bond |
| `spins` | `[N]` | One value, $-1$ or $+1$, per node in input order |
| `undirected_edge_index` | `[2, M]` | One column per bond, aligned with `couplings`. Endpoints are zero-based; use `torch.int32` or `torch.int64`. Supply each bond once, with distinct endpoints. |
| `additional_node_features` | `[N, p-1]`, optional | Extra real-valued columns in caller-defined order. They must be finite after conversion to the coupling dtype. |

The helper produces `x` with local stability followed by the extra columns. Omit the extras for $p=1$. For $p=2$, one option is to supply normalized flip counts as `(flip_counts / flip_budget).unsqueeze(1)`. The caller computes those values, and any positive feature width $p$ is supported.

The helper raises `ValueError` if accumulated local stability becomes nonfinite in the coupling dtype. Use a wider coupling dtype when the incident bond sum exceeds that dtype's range.

The helper creates two directed edges for each undirected bond, in two blocks: the input directions followed by their reversals. Both directions have the same edge feature. Each column of `edge_index` is a source/destination pair, and column $k$ uses row $k$ of `edge_attr`. For the bond $0\!-\!1$, the helper takes `[[0], [1]]` and produces `[[0, 1], [1, 0]]`.

## Episode progress

Pass the fraction of the flip budget used, $t/T$, as a global feature. Here $t=\sum_i C_i$ is the number of flips already used and $T$ is the episode's flip budget. The decoder uses the same value for every spin in the graph. The optional node feature $C_i/T$ records how many times that particular spin has been flipped.

Set `global_features_dim=1` for $t/T$ alone and pass `global_features` with shape `[B, 1]`. Each row corresponds to one graph in batch order, and a single graph uses shape `[1, 1]`. In general the shape is `[B, global_features_dim]`. The default `global_features_dim=0` allows you to omit the tensor and adds no decoder input columns. With a positive dimension, an omitted tensor or an incorrect shape raises `ValueError`.

For a fixed $T$, the fraction tracks how much of the episode budget remains even when a sequence of flips restores the spin configuration. If $T$ varies and the policy needs the exact remaining budget, supply $T$ or the remaining flip count as another global feature.

### Mini example with one graph

```python
import torch

from spinglass.graph_features import build_graph_data
from spinglass.q_network import SpinGlassQNetwork

torch.manual_seed(42)

chain = build_graph_data(
    couplings=torch.tensor([2.0, -3.0]),
    spins=torch.tensor([1, -1, 1]),
    undirected_edge_index=torch.tensor([[0, 1], [1, 2]]),
)
# Bond features are -2 and +3, so x = [[-2], [1], [3]].
model = SpinGlassQNetwork(
    node_feature_dim=1, embedding_dim=8, num_layers=2, eps_norm=1e-6, global_features_dim=1
)
t, T = 1, 3

model.eval()
with torch.no_grad():
    q_values = model(chain, global_features=torch.tensor([[t / T]]))  # [3]

print(q_values)
print(q_values[1])  # Q-value for flipping local spin 1
```

## Batching and Q-value indexing

`Batch.from_data_list([graph_0, graph_1, ...])` concatenates nodes and edges into one **disconnected** graph. PyG offsets each graph's edge indices by the number of nodes in preceding graphs. Consequently, message passing cannot cross from one example to another. Graphs may have different sizes, with no padding. Every graph in the batch uses the same feature width, column meanings, and compatible dtypes and devices.

Let $B$ be the number of graphs, $N_*=\sum_b N_b$ the total node count, $E_*=2\sum_b M_b$ the total directed edge count, and $g$ the configured global feature width.

| Tensor | Single `Data` | `Batch` | Meaning |
|---|---|---|---|
| `x` | `[N, p]` | `[N_*, p]` | Floating-point node features |
| `edge_index` | `[2, 2M]` | `[2, E_*]` | Directed source and destination indices, `torch.long` |
| `edge_attr` | `[2M, 1]` | `[E_*, 1]` | One signed, floating-point weight per directed edge |
| `global_features` | `[1, g]` | `[B, g]` | One row of decoder features per graph |
| `batch.batch` | — | `[N_*]` | Graph ID of each node row |
| `batch.ptr` | — | `[B+1]` | Start row of each graph, followed by the total row count |
| Q-values | `[N]` | `[N_*]` | One scalar Q-value for each input node, in input row order |

The helper uses the coupling dtype for `x` and `edge_attr`. Match these tensors to the model's floating-point dtype, and place the model and graph tensors on the same device. The model converts `global_features` to the node embeddings' dtype and device. The model returns scores for all spins, including previously flipped spins. Its output has no extra stop-action row.

The public model validates that `edge_attr` has shape `[E, 1]` with one row per directed edge in `edge_index`, including `[0, 1]` for an edgeless graph. Malformed shapes raise `ValueError`.

For a three-node chain followed by a two-node pair:

| Graph $b$ | Local node indices | Rows in `batch.x` and `q_values` |
|---|---|---|
| 0 (chain) | 0, 1, 2 | 0, 1, 2 |
| 1 (pair) | 0, 1 | 3, 4 |

Here `batch.batch = [0, 0, 0, 1, 1]` and `batch.ptr = [0, 3, 5]`. The pair's local directed edges $0\to1$ and $1\to0$ become $3\to4$ and $4\to3$. For local action $a_b$ in graph $b$, read `q_values[batch.ptr[b] + a_b]`.

Callers must use integer local actions satisfying $0\leq a_b<N_b$, where `N_b = batch.ptr[b + 1] - batch.ptr[b]`. Check these bounds before adding offsets. An out-of-range action can otherwise select a row belonging to another graph. For a single graph, the valid range is `0 <= a < graph.num_nodes`.

### Mini example with two graph sizes

Continue from the single graph example.

```python
from torch_geometric.data import Batch

pair = build_graph_data(
    torch.tensor([0.75]), torch.tensor([1, 1]), torch.tensor([[0], [1]])
)
batch = Batch.from_data_list([chain, pair])
elapsed_steps = torch.tensor([1, 0])
flip_budgets = torch.tensor([3, 2])
global_features = (elapsed_steps / flip_budgets).unsqueeze(1)  # [2, 1]
with torch.no_grad():
    q_values = model(batch, global_features=global_features)  # [5]

local_actions = torch.tensor([1, 1])
action_rows = batch.ptr[:-1] + local_actions  # [1, 4]
selected_q = q_values[action_rows]            # [2], one score per graph

max_q = q_values.new_full((batch.num_graphs,), -torch.inf)
max_q.scatter_reduce_(0, batch.batch, q_values, reduce="amax")
print(selected_q, max_q)
```

`batch.ptr` translates local actions into output rows. `batch.batch` does the inverse kind of lookup: given an output row, it identifies the graph to which the score belongs. The max reduction uses those graph IDs and starts at $-\infty$ so graphs with only negative Q-values keep their true maximum.

## How the network computes Q-values

### 1. Encode nodes using signed messages

The bias-free input projection gives $\mathbf h_i^{(0)}=\operatorname{ReLU}(W_1\mathbf v_i)$, where $\mathbf v_i$ is row $i$ of `x` written as a column vector. Initialization uses no normalization. Each of the $K$ rounds then computes:

$$
\begin{aligned}
\mathbf m_i^{(k)} &= \sum_{j\in\mathcal N(i)}e_{ij}\mathbf h_j^{(k-1)},\\
\tilde{\mathbf h}_i^{(k)} &=
\operatorname{ReLU}([W_2\mathbf m_i^{(k)},\,W_3\mathbf h_i^{(k-1)}]),\\
\bar{\mathbf h}_i^{(k)} &= W_4[\mathbf h_i^{(k-1)},\,\tilde{\mathbf h}_i^{(k)}],\\
\mathbf h_i^{(k)} &=
\frac{\bar{\mathbf h}_i^{(k)}}{\max(\|\bar{\mathbf h}_i^{(k)}\|_2,\epsilon_{\rm norm})}.
\end{aligned}
$$

`_SpinGlassMessagePassing` uses PyG's `MessagePassing` with source-to-target flow and sum aggregation. Each directed edge multiplies the source embedding by its signed scalar. The separate neighbor and self projections each produce $d/2$ components. The residual projection takes the old embedding followed by the update, and the normalization acts independently on each node row. With `tie_weights=True`, every layer shares $W_2,W_3,W_4$. With `tie_weights=False`, layer $k$ has its own $W_2^{(k)},W_3^{(k)},W_4^{(k)}$. [q_network.py](spinglass/q_network.py)

### 2. Pool within each graph and decode every action

Let $\mathbf z_i=\mathbf h_i^{(K)}$, let $b(i)$ be the graph containing node $i$, and let $\mathbf f_b$ be the global feature vector for graph $b$. The decoder combines the pooled graph embedding, the node embedding, and the graph's global features. Graph $b$ contains $N_b$ nodes.

$$
\mathbf z_{s,b}=\frac{1}{N_b}\sum_{i:b(i)=b}\mathbf z_i,\qquad
\mathbf u_i=[\mathbf z_{s,b(i)},\,\mathbf z_i,\,\mathbf f_{b(i)}],\qquad
Q_\Theta(s_{b(i)},a_i)=W_7\operatorname{ReLU}\!\big(W_6\operatorname{ReLU}(W_5\mathbf u_i)\big).
$$

`global_mean_pool(node_embeddings, batch.batch)` computes the node average within each graph. The model gathers each node's graph embedding and global features with `graph_embeddings[batch.batch]` and `global_features[batch.batch]`. For a plain `Data` object, it broadcasts both rows to all nodes. `_SpinGlassDecoder` applies the same MLP to every state-action row. The output layer is linear, so it can return positive or negative scores.

| Representation | Batch shape | With a 3-node chain, a 2-node pair, $p=1$, $d=8$, and $g=1$ |
|---|---|---|
| Input features | `[N_*, p]` | `[5, 1]` |
| Node embeddings and neighbor sums | `[N_*, d]` | `[5, 8]` |
| Each neighbor or self projection | `[N_*, d/2]` | `[5, 4]` |
| Residual concatenation | `[N_*, 2d]` | `[5, 16]` |
| Pooled graph embeddings | `[B, d]` | `[2, 8]` |
| Global features per node | `[N_*, g]` | `[5, 1]` |
| Concatenated decoder inputs | `[N_*, 2d + g]` | `[5, 17]` |
| Decoder hidden layers | `[N_*, d]`, `[N_*, d/2]` | `[5, 8]`, `[5, 4]` |
| Q-values | `[N_*]` | `[5]` |

### Model hyperparameters

| Argument | Constraint | What it controls | Example |
|---|---|---|---|
| `node_feature_dim` | Positive integer $p$ | Input width, equal to `x.size(1)` | `1` |
| `embedding_dim` | Positive even integer $d$ | Node embedding and first decoder-layer width | `8` |
| `num_layers` | Positive integer $K$ | Number of message-passing layers | `2` |
| `eps_norm` | Positive finite $\epsilon_{\rm norm}$ that remains positive and finite in the normalization dtype | Lower bound on each normalization denominator | `1e-6` |
| `global_features_dim` | Nonnegative integer $g$, default `0` | Global feature width added to the decoder input | `1` for $t/T$ |
| `tie_weights` | Boolean, default `True` | Share message-passing weights across layers | `False` for independent weights |

Each message-passing round checks `eps_norm` in the dtype of the computed row norms. An epsilon that rounds to zero or infinity raises `ValueError` during the forward pass. This check follows model dtype conversion and autocast. Choose an epsilon appropriate for the execution dtype.

All linear transformations are bias-free. With `tie_weights=True` (default), the parameter count is $\frac{11}{2}d^2+d(p+g)+\frac{d}{2}$, giving 372 parameters for $d=8$, $p=1$, and $g=1$. With `tie_weights=False`, each additional layer adds $3d^2$ parameters. The caller supplies $t/T$ at each forward pass.

To load a checkpoint saved before the rename, use `num_layers` in place of `num_steps` in its `model_kwargs`. The default tied model loads the saved `model_state_dict` directly.

## Running the examples and tests

From the repository root, use the `IML_project` Conda environment defined by [environment.yml](environment.yml).

```sh
conda run -n IML_project python -B -m examples.single_graph
conda run -n IML_project python -B -m examples.batched_graphs
conda run -n IML_project python -B -m examples.training_step
conda run -n IML_project python -B -m unittest discover -s tests -v
```

With `IML_project` active, you can also run `python -B single_graph.py`, `python -B batched_graphs.py`, or `python -B training_step.py` from inside `examples/`.

- [Single graph](examples/single_graph.py) includes normalized flip counts and prints graph tensors and per-spin Q-values.
- [Batched graphs](examples/batched_graphs.py) prints node membership, row offsets, action scores, and maxima for two graph sizes.
- [Simulated training step](examples/training_step.py) runs one optimizer update on two fixed transitions. It reads next-state maxima from a separate target network under `torch.no_grad()`, uses $y_b=r_b+\gamma(1-\mathrm{done}_b)\max_a Q_{\rm target}(s'_b,a)$, and backpropagates mean squared error against selected online scores. It then copies the updated weights with `target_network.load_state_dict(online_network.state_dict())`. The rewards and terminal flags are illustrative, and the script demonstrates the model interface for a training pipeline.

Scientific reference: C. Fan et al., “Searching for spin glass ground states through deep reinforcement learning,” *Nature Communications* 14, 725 (2023).
