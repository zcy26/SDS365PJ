"""Finite-horizon Double DQN for single-spin flips."""

import random
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from .ising import IsingBase
from .q_network import SpinGlassQNetwork


GraphState = tuple[Data, Tensor]  # Graph and its global-feature vector [g].


@dataclass(frozen=True)
class Transition:
    """One CPU replay entry for a flip, including its next state and terminal flag."""

    state: GraphState
    action: int
    reward: float
    next_state: GraphState
    done: bool = False


@dataclass
class TrainingResult:
    model: SpinGlassQNetwork
    losses: list[float]


def _batch_states(states: Sequence[GraphState]) -> tuple[Batch, Tensor | None]:
    """Collate graph states while preserving their device and dtype."""
    graphs, global_features = zip(*states)
    features = torch.stack(global_features)
    return Batch.from_data_list(graphs), features if features.size(1) else None


def _to_model_device(
    graph: Data | Batch, features: Tensor | None, *, network: SpinGlassQNetwork
) -> tuple[Data | Batch, Tensor | None]:  # convert dtype and device
    parameter = next(network.parameters())
    graph.x = graph.x.to(parameter)
    graph.edge_attr = graph.edge_attr.to(parameter)
    if features is not None:
        features = features.to(parameter)
    return graph.to(parameter.device), features


@torch.no_grad()
def select_action(
    *,
    network: SpinGlassQNetwork,
    state: GraphState,
    epsilon: float = 0.0,
) -> int | None:
    """Pick a spin or return None for STOP. Epsilon >= 1 always samples a flip."""
    if not epsilon >= 0:
        raise ValueError("epsilon must be nonnegative")
    if epsilon >= 1 or (epsilon > 0 and random.random() < epsilon):
        return random.randrange(state[0].num_nodes)

    graph, features = state
    features = features.unsqueeze(0) if features.numel() else None
    # PyG moves Data tensors in place, so keep replay's graph object separate.
    graph, features = _to_model_device(copy(graph), features, network=network)
    best_value, best_spin = network(graph, features).max(dim=0)
    if best_value.item() < 0:
        return None
    return int(best_spin.item())


def _best_flip_rows(scores: Tensor, batch: Batch) -> tuple[Tensor, Tensor]:
    """Find the best flip in each graph from the flat scores of shape [N].
    Parameters
    ----------
    scores : Tensor
        Shape [N], with one Q-value per spin in the concatenated batch.
    batch : Batch
        PyG Batch object.
 
    Returns
    -------
    best_scores : Tensor
        Shape [B], with one maximum Q-value per graph.
    best_rows : Tensor
        Shape [B], with the first maximizing row in the concatenated batch
        per graph. B is the number of graphs in the batch. Note: NOT zero-based for each graph.
    """
    graph_ids = batch.batch
    best_scores = scores.new_full((batch.num_graphs,), -torch.inf)
    best_scores.scatter_reduce_(0, graph_ids, scores, reduce="amax")  # (B,)

    total_nodes = scores.numel()
    rows = torch.arange(total_nodes, device=scores.device)
    candidates = rows.masked_fill(scores != best_scores[graph_ids], total_nodes)
    best_rows = rows.new_full((batch.num_graphs,), total_nodes)
    best_rows.scatter_reduce_(0, graph_ids, candidates, reduce="amin")
    return best_scores, best_rows


@torch.no_grad()
def _double_dqn_targets(
    *,
    online: SpinGlassQNetwork,
    target: SpinGlassQNetwork,
    transitions: Sequence[Transition],
    gamma: float,
) -> Tensor:
    '''
    Returns
    -----
    values : Tensor
        Shape [B], with one target value per replay entry. B is the number of transitions.
    
    '''
    parameter = next(online.parameters())
    values = parameter.new_tensor([transition.reward for transition in transitions])  # (B,)
    if gamma == 0:
        return values

    continuing = [
        (row, transition.next_state)
        for row, transition in enumerate(transitions)
        if not transition.done
    ]
    if not continuing:
        return values

    rows, states = zip(*continuing)  # both len = num_continuing
    next_batch, next_features = _to_model_device(*_batch_states(states), network=online)
    best_scores, best_rows = _best_flip_rows(online(next_batch, next_features), next_batch)  # (num_continuing,), best_rows are idnex in (N_concat,)
    choose_flip = best_scores >= 0  # (num_continuing,) bool
    if choose_flip.any():
        next_values = target(next_batch, next_features)  # (N_concat,)
        replay_rows = torch.tensor(rows, device=values.device)  # (num_continuing,), store the index in (B,)
        values[replay_rows[choose_flip]] += gamma * next_values[best_rows[choose_flip]]

    return values


def optimize_batch(
    *,
    online: SpinGlassQNetwork,
    target: SpinGlassQNetwork,
    optimizer: torch.optim.Optimizer,
    transitions: Sequence[Transition],
    gamma: float = 1.0,
) -> float:
    """Take one optimizer step on a replay minibatch and return its mean TD loss."""
    if not transitions:
        raise ValueError("transitions must contain at least one replay entry")
    if any(
        type(transition.action) is not int or not 0 <= transition.action < transition.state[0].num_nodes
        for transition in transitions
    ):
        raise ValueError("each replay action must index a spin in its own graph")

    batch, features = _to_model_device(
        *_batch_states([transition.state for transition in transitions]), network=online
    )
    actions = batch.ptr.new_tensor([transition.action for transition in transitions])
    predictions = online(batch, features)[batch.ptr[:-1] + actions]  # Q(s, a)
    targets = _double_dqn_targets(
        online=online, target=target, transitions=transitions, gamma=gamma
    )  # r + gamma * max_a' Q(s', a')
    loss = F.mse_loss(predictions, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def _cpu_state(state: GraphState) -> GraphState:
    graph, features = state
    if graph.x.device.type == "cpu" and features.device.type == "cpu":
        return state
    return copy(graph).cpu(), features.cpu()


def roll_out(
    *,
    lattice_factory: Callable[..., IsingBase],
    lattice_kwargs: Mapping[str, Any],
    network: SpinGlassQNetwork,
    num_data: int,
    epsilon: float,
    max_flip: int,
    random_init: bool,
    higher_order_stability: int,
    use_history: bool,
) -> list[Transition]:
    """Collect num_data flips across fresh episodes using a fixed epsilon."""
    if type(num_data) is not int or num_data < 0:
        raise ValueError("num_data must be a nonnegative integer")
    if type(max_flip) is not int or max_flip <= 0:
        raise ValueError("max_flip must be a positive integer")
    if not epsilon > 0:
        raise ValueError("epsilon must be positive when collecting flips")

    lattice_options = dict(lattice_kwargs, device=next(network.parameters()).device)
    transitions: list[Transition] = []
    snapshot_kwargs = dict(
        higher_order_stability=higher_order_stability, use_history=use_history, max_flip=max_flip
    )
    while len(transitions) < num_data:
        lattice = lattice_factory(**lattice_options)
        lattice.reset(random_init=random_init)
        state = lattice.snapshot_to_data(**snapshot_kwargs)

        num_steps = min(max_flip, num_data - len(transitions))
        for num_flips in range(1, num_steps + 1):
            action = select_action(network=network, state=state, epsilon=epsilon)
            if action is None:
                break

            reward = -lattice.flip(action).item()
            next_state = lattice.snapshot_to_data(**snapshot_kwargs)
            transitions.append(
                Transition(
                    _cpu_state(state), action, reward, _cpu_state(next_state), done=num_flips == max_flip
                )
            )
            state = next_state

    return transitions


def train_double_dqn(
    *,
    lattice_factory: Callable[..., IsingBase],
    lattice_kwargs: Mapping[str, Any],
    model_kwargs: Mapping[str, Any],
    max_flip: int,
    num_initial_data: int,
    num_data_per_period: int,
    buffer_size: int,
    minibatch_size: int,
    num_steps_per_period: int,
    periods_to_flush_target: int,
    num_total_periods: int,
    epsilon: float,
    use_history: bool = False,
    higher_order_stability: int = 0,
    random_init: bool = False,
    gamma: float = 1.0,
    optimizer_factory: Callable[..., torch.optim.Optimizer] = torch.optim.Adam,
    optimizer_kwargs: Mapping[str, Any] | None = None,
    device: torch.device | str = "cuda",
) -> TrainingResult:
    """Train on freshly sampled lattices and return the model and TD losses.

    Each episode calls the lattice factory with lattice_kwargs and the model's
    device, which defaults to CUDA. For reproducible training, omit the lattice
    seed and seed Python's random module and PyTorch before calling this function.
    Replay snapshots stay on CPU. With use_history enabled, node
    features include C_i/T and global features include t/T. Feature widths are
    inferred and may also be supplied in model_kwargs if they match. Warm-up
    and each training period start a new rollout, with epsilon=2 for warm-up.
    """
    positive_counts = dict(
        max_flip=max_flip, buffer_size=buffer_size,
        minibatch_size=minibatch_size, periods_to_flush_target=periods_to_flush_target,
    )
    for name, value in positive_counts.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    nonnegative_counts = dict(
        num_initial_data=num_initial_data, num_data_per_period=num_data_per_period,
        num_steps_per_period=num_steps_per_period, num_total_periods=num_total_periods,
    )
    for name, value in nonnegative_counts.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be in (0, 1) for on-the-fly data collection")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if num_total_periods and num_steps_per_period:
        if minibatch_size > min(buffer_size, num_initial_data + num_data_per_period):
            raise ValueError("the replay buffer must hold a full minibatch before the first update")
    if type(higher_order_stability) is not int:
        raise ValueError("higher_order_stability must be an integer")

    model_options = dict(model_kwargs)
    feature_widths = dict(
        node_feature_dim=max(1, higher_order_stability) + int(use_history),
        global_features_dim=int(use_history),
    )
    for name, width in feature_widths.items():
        if model_options.setdefault(name, width) != width:
            raise ValueError(f"{name} must be {width} for the selected state features")

    with torch.device("cpu"):
        online = SpinGlassQNetwork(**model_options).to(device)
    target = deepcopy(online).requires_grad_(False).eval()
    optimizer = optimizer_factory(online.parameters(), **(optimizer_kwargs or {}))
    rollout_kwargs = dict(
        lattice_factory=lattice_factory, lattice_kwargs=lattice_kwargs,
        network=online,
        max_flip=max_flip, random_init=random_init, higher_order_stability=higher_order_stability,
        use_history=use_history,
    )
    replay: deque[Transition] = deque(maxlen=buffer_size)
    losses: list[float] = []

    # warmup
    online.eval()
    replay.extend(roll_out(**rollout_kwargs, num_data=num_initial_data, epsilon=2.0))
    # train
    for period in range(1, num_total_periods + 1):
        # generate data
        online.eval()
        replay.extend(roll_out(**rollout_kwargs, num_data=num_data_per_period, epsilon=epsilon))
        online.train()
        population = list(replay)
        # optimization
        for _ in range(num_steps_per_period):
            losses.append(optimize_batch(
                online=online, target=target, optimizer=optimizer,
                transitions=random.sample(population, minibatch_size), gamma=gamma,
            ))
        if period % periods_to_flush_target == 0:
            target.load_state_dict(online.state_dict())

    return TrainingResult(online, losses)
