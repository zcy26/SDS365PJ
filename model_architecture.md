# Simplified Spin Glass GNN — Model Architecture Specification

## 1. Notation and hyperparameters

| Symbol | Definition |
|---|---|
| $D$ | Spatial dimension of the lattice |
| $L$ | Lattice side length |
| $N=L^D$ | Number of vertices (spins) |
| $M$ | Number of undirected edges (bonds) |
| $B$ | Number of graphs in a batch, or 1 for a single graph |
| $\mathcal G=(\mathcal V,\mathcal E)$ | Undirected lattice graph |
| $\mathcal N(i)$ | Nearest neighbors of vertex $i$ |
| $J_{ij}$ | Coupling constant between spins $i,j$ |
| $\sigma_i$ | Spin value in $\{-1,+1\}$ |
| $T$ | Maximum spin flips per episode |
| $t$ | Current decision step |
| $C_i$ | Number of times spin $i$ has been flipped |
| $e_{ij}$ | Scalar edge feature |
| $\mathbf v_i$ | Vertex input feature vector |
| $p$ | Vertex input feature dimension |
| $\mathbf f$ | Global feature vector for one graph |
| $g$ | Global feature dimension |
| $d$ | Vertex embedding dimension |
| $K$ | Number of message-passing layers |
| $\epsilon_{\mathrm{norm}}$ | Positive numerical stability constant |
| $[\cdot,\ldots,\cdot]$ | Concatenation along the feature dimension |

| Hyperparameter / design choice | Setting |
|---|---|
| Vertex input dimension $p$ | Any positive integer; local stability is the first feature |
| Global feature dimension $g$ | Nonnegative integer; use $g=1$ for $t/T$ and $g=0$ to omit global features |
| Embedding dimension $d$ | Configurable positive even integer |
| Message-passing depth $K$ | Configurable positive integer |
| Maximum episode length $T$ | Configurable positive integer that may exceed $N$ |
| Activation | ReLU |
| Neighborhood aggregation | Edge-weighted summation |
| Residual connection | Concatenation followed by linear transformation |
| Embedding normalization | Row-wise $L^2$ after each message-passing layer |
| Initial embedding normalization | None |
| Global pooling | Mean |
| GNN parameter sharing | Shared across all $K$ layers with `tie_weights=True` (default), independent with `tie_weights=False` |
| Linear transformation biases | None |

Numerical values of $d$, $K$, $T$, and $\epsilon_{\mathrm{norm}}$ remain to be finalized. The code configures $K$ with `num_layers`. All transformations are bias-free.

## 2. Physical system and state representation

The Hamiltonian is

$$
H_J(\boldsymbol\sigma)=-\sum_{\langle i,j\rangle}J_{ij}\sigma_i\sigma_j,
$$

where each undirected bond is counted once. The environment state is

$$
s_t=(J,\boldsymbol\sigma_t,\mathbf C_t),\qquad
\boldsymbol\sigma_t\in\{-1,+1\}^N,\quad \mathbf C_t\in\mathbb N_0^N.
$$

Initialize $\boldsymbol\sigma_0=\mathbf 1_N$ and $\mathbf C_0=\mathbf 0_N$. Action $a_t=i$ updates

$$
\sigma_i\leftarrow-\sigma_i,\qquad C_i\leftarrow C_i+1.
$$

Repeated flips are allowed, and $\sum_i C_i=t$ with $0\leq t\leq T$. All spins are available actions at every nonterminal decision step.

## 3. Graph input features

### 3.1 Edge features

$$
e_{ij}=J_{ij}\sigma_i\sigma_j,\qquad e_{ij}=e_{ji}\in\mathbb R.
$$

Each edge carries a single scalar. There are no trainable edge embeddings or edge-centric transformation layers. Edge features remain fixed within one forward pass and are updated whenever the spin configuration changes.

### 3.2 Vertex features

$$
\lambda_i=\sum_{j\in\mathcal N(i)}e_{ij},\qquad c_i=\frac{C_i}{T}.
$$

$$
\mathbf v_i=\begin{cases}
(\lambda_i),&p=1,\\
(\lambda_i,c_i)^\top,&p=2.
\end{cases}
$$

These are two feature configurations. In general, $\mathbf v_i$ starts with
$\lambda_i$ and may include any number of caller-defined features in a fixed
column order. The helper `build_graph_data` infers $p$ by prepending that
stability column to `additional_node_features` of shape $N\times(p-1)$.
Without extra features, $p=1$. To use normalized flip count, the caller
computes $C_i/T$ and supplies it as a column. The model's configured input
dimension must match the resulting $p$.

### 3.3 Global features

For episode progress alone, use $\mathbf f=(t/T)\in\mathbb R^1$, where $t=\sum_i C_i$. The caller supplies one row of `global_features` per graph, in a tensor of shape $B\times g$. Every spin uses its graph's row in the decoder. The normalized flip count $C_i/T$ is an optional vertex feature for the history of spin $i$.

For a fixed $T$, $t/T$ distinguishes episode progress when two flips of the same spin restore the spin configuration. For variable $T$, include the budget or remaining flip count as an additional global feature when the exact remaining budget matters.

### 3.4 Graph data representation

Each undirected edge is represented computationally by two directed edges with identical scalar features.

| Data | Symbol | Shape |
|---|---|---|
| Spin configuration | $\boldsymbol\sigma$ | $N$ |
| Flip counts | $\mathbf C$ | $N$ |
| Vertex feature matrix | $X_V$ | $N\times p$ |
| Directed edge feature matrix | $X_E$ | $2M\times1$ |
| Directed edge index | $I_E$ | $2\times2M$ |

Graph connectivity is fixed for a given instance. Vertex and edge features are dynamic. Rows of $X_V$ contain $\mathbf v_i^\top$; columns of $I_E$ identify the endpoints of the corresponding rows of $X_E$.

## 4. GNN encoder

The encoder maps each vertex input $\mathbf v_i\in\mathbb R^p$ to an embedding $\mathbf z_i\in\mathbb R^d$ using an initialization transformation followed by $K$ message-passing layers.

### 4.1 Initialization

$$
\mathbf h_i^{(0)}=\operatorname{ReLU}(W_1\mathbf v_i),
\qquad W_1\in\mathbb R^{d\times p},\quad \mathbf h_i^{(0)}\in\mathbb R^d.
$$

No normalization is applied at initialization.

### 4.2 Message-passing layer

For each $k=1,\ldots,K$, perform the following four operations synchronously for all vertices, using the embeddings from layer $k-1$.

**Step 1 — Edge-weighted neighborhood aggregation**

$$
\mathbf m_i^{(k)}=\sum_{j\in\mathcal N(i)}e_{ij}\mathbf h_j^{(k-1)},\qquad
\mathbf m_i^{(k)}\in\mathbb R^d.
$$

**Step 2 — Separate transformations, concatenation and ReLU**

$$
\tilde{\mathbf h}_i^{(k)}=\operatorname{ReLU}\left([W_2\mathbf m_i^{(k)},W_3\mathbf h_i^{(k-1)}]\right).
$$

Both $W_2,W_3\in\mathbb R^{(d/2)\times d}$. Each transformed vector has dimension $d/2$; their concatenation and the resulting $\tilde{\mathbf h}_i^{(k)}$ have dimension $d$.

**Step 3 — Residual connection**

$$
\bar{\mathbf h}_i^{(k)}=W_4[\mathbf h_i^{(k-1)},\tilde{\mathbf h}_i^{(k)}],\qquad W_4\in\mathbb R^{d\times2d}.
$$

The residual concatenation has dimension $2d$, and $\bar{\mathbf h}_i^{(k)}\in\mathbb R^d$. No activation is applied after $W_4$.

**Step 4 — Numerically safe $L^2$ normalization**

$$
\mathbf h_i^{(k)}=\frac{\bar{\mathbf h}_i^{(k)}}{\max(\|\bar{\mathbf h}_i^{(k)}\|_2,\epsilon_{\mathrm{norm}})}.
$$

Normalization is independent for each vertex along its embedding dimension. A zero vector remains zero. With tied weights, every layer shares $W_2,W_3,W_4$. With independent weights, the formulas at layer $k$ use $W_2^{(k)},W_3^{(k)},W_4^{(k)}$.

The implementation checks that $\epsilon_{\mathrm{norm}}$ remains positive and finite in the runtime row-norm dtype, including after dtype conversion or autocast. A value that rounds to zero or infinity raises `ValueError` during the forward pass.

### 4.3 Final embeddings

$$
\mathbf z_i=\mathbf h_i^{(K)}\in\mathbb R^d,\qquad
Z=\begin{pmatrix}\mathbf z_1^\top\\\vdots\\\mathbf z_N^\top\end{pmatrix}\in\mathbb R^{N\times d}.
$$

## 5. Encoder in matrix form

Define the weighted adjacency matrix $A_e\in\mathbb R^{N\times N}$ by

$$
(A_e)_{ij}=\begin{cases}e_{ij},&j\in\mathcal N(i),\\0,&\text{otherwise}.\end{cases}
$$

Let $H^{(k)}\in\mathbb R^{N\times d}$ contain the row-wise embeddings. Then

$$
\begin{aligned}
H^{(0)}&=\operatorname{ReLU}(X_VW_1^\top),\\
M^{(k)}&=A_eH^{(k-1)},\\
\widetilde H^{(k)}&=\operatorname{ReLU}([M^{(k)}W_2^\top,H^{(k-1)}W_3^\top]),\\
\overline H^{(k)}&=[H^{(k-1)},\widetilde H^{(k)}]W_4^\top,\\
H^{(k)}&=\operatorname{Normalize}_{\mathrm{row}}(\overline H^{(k)}),\\
Z&=H^{(K)}.
\end{aligned}
$$

All concatenations are along the feature dimension. The adjacency operation is represented using the edge index and scalar edge features, without materializing a dense adjacency matrix.

## 6. Global state embedding and decoder input

Average the node embeddings within each graph.

$$
\mathbf z_s=\frac{1}{N}\sum_{i=1}^N\mathbf z_i=\frac{1}{N}Z^\top\mathbf 1_N\in\mathbb R^d.
$$

Append the graph's global feature vector to the pooled and vertex embeddings for every spin.

$$
\mathbf u_i=[\mathbf z_s,\mathbf z_i,\mathbf f]\in\mathbb R^{2d+g}.
$$

For a batch, pool independently within each graph. Each vertex uses its own graph's pooled embedding and global feature row. Global features enter at this concatenation, after message passing and pooling. For $g=0$, the decoder input is $[\mathbf z_s,\mathbf z_i]$ with width $2d$.

## 7. MLP decoder

Retain the original DIRAC decoder structure, with two ReLU hidden layers and a scalar linear output. Decoder matrices are renumbered as $W_5,W_6,W_7$.

$$
\begin{aligned}
\mathbf g_i^{(1)}&=\operatorname{ReLU}(W_5\mathbf u_i),\\
\mathbf g_i^{(2)}&=\operatorname{ReLU}(W_6\mathbf g_i^{(1)}),\\
Q(s,a^{(i)};\Theta)&=W_7\mathbf g_i^{(2)}.
\end{aligned}
$$

$$
W_5\in\mathbb R^{d\times(2d+g)},\quad W_6\in\mathbb R^{(d/2)\times d},\quad W_7\in\mathbb R^{1\times(d/2)}.
$$

No activation or normalization is applied to the final Q-value. Decoder parameters are shared across all vertices.

### 7.1 Matrix form

$$
U=[\mathbf 1_N\mathbf z_s^\top,Z,\mathbf 1_N\mathbf f^\top]\in\mathbb R^{N\times(2d+g)}.
$$

$$
\begin{aligned}
G^{(1)}&=\operatorname{ReLU}(UW_5^\top)\in\mathbb R^{N\times d},\\
G^{(2)}&=\operatorname{ReLU}(G^{(1)}W_6^\top)\in\mathbb R^{N\times(d/2)},\\
\mathbf Q&=G^{(2)}W_7^\top\in\mathbb R^{N\times1}.
\end{aligned}
$$

All $N$ Q-values are computed in a single forward pass. The public model removes the decoder's trailing size-one dimension and returns a tensor of shape `[N]`.

## 8. Trainable parameters

$$
\Theta=\{\Theta_E,\Theta_D\},\qquad
\Theta_E=\{W_1,W_2,W_3,W_4\},\qquad
\Theta_D=\{W_5,W_6,W_7\}.
$$

| Component | Parameter | Shape | Parameter count |
|---|---|---|---:|
| Encoder initialization | $W_1$ | $d\times p$ | $dp$ |
| Neighbor transformation | $W_2$ | $d/2\times d$ | $d^2/2$ |
| Self transformation | $W_3$ | $d/2\times d$ | $d^2/2$ |
| Residual transformation | $W_4$ | $d\times2d$ | $2d^2$ |
| Decoder hidden layer 1 | $W_5$ | $d\times(2d+g)$ | $2d^2+dg$ |
| Decoder hidden layer 2 | $W_6$ | $d/2\times d$ | $d^2/2$ |
| Decoder output | $W_7$ | $1\times d/2$ | $d/2$ |

$$
P_E=dp+3d^2,\qquad P_D=\frac52d^2+dg+\frac d2.
$$

$$
P_{\mathrm{total}}=\frac{11}{2}d^2+d\left(p+g+\frac12\right).
$$

All seven matrices are optimized jointly. Aggregation, concatenation, normalization, pooling, edge features and graph connectivity have no trainable parameters.

| $d$ | Encoder ($p=2$) | Decoder ($g=1$) | Total ($p=1$, $g=1$) | Total ($p=2$, $g=1$) |
|---:|---:|---:|---:|---:|
| 8 | 208 | 172 | 372 | 380 |
| 16 | 800 | 664 | 1,448 | 1,464 |
| 32 | 3,136 | 2,608 | 5,712 | 5,744 |
| 64 | 12,416 | 10,336 | 22,688 | 22,752 |

## 9. Model input and output contract

**Inputs**

$$
X_V\in\mathbb R^{N\times p},\qquad X_E\in\mathbb R^{2M\times1},\qquad I_E\in\mathbb N_0^{2\times2M}.
$$

Pass `global_features` of shape $B\times g$ alongside the graph, with $B=1$ for a single graph. For $t/T$ alone, use `global_features_dim=1`. The default `global_features_dim=0` allows `global_features=None`. For $g>0$, `None` or a tensor of the wrong shape raises `ValueError`.

| Intermediate representation | Shape |
|---|---|
| Initial vertex embeddings | $N\times d$ |
| Neighbor aggregations | $N\times d$ |
| Transformed neighbor embeddings | $N\times d/2$ |
| Transformed self embeddings | $N\times d/2$ |
| Concatenated vertex embeddings | $N\times d$ |
| Residual concatenation | $N\times2d$ |
| Normalized vertex embeddings | $N\times d$ |
| Final vertex embeddings | $N\times d$ |
| Global state embedding | $d$ |
| Global features broadcast to vertices | $N\times g$ |
| State-action embeddings | $N\times(2d+g)$ |
| Decoder hidden layer 1 | $N\times d$ |
| Decoder hidden layer 2 | $N\times d/2$ |

**Output**

$$
\mathbf Q_\Theta(s)=\begin{pmatrix}Q(s,a^{(1)};\Theta)\\Q(s,a^{(2)};\Theta)\\\vdots\\Q(s,a^{(N)};\Theta)\end{pmatrix}\in\mathbb R^{N}.
$$

Each output is the predicted Q-value of flipping its corresponding spin. Previously flipped spins are not masked at nonterminal decision steps.
