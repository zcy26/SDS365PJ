"""Finite-horizon Double DQN for single-spin flips."""

import json
import random
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, field
from inspect import signature
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from .ising import IsingBase, get_lattice_factory
from .q_network import SpinGlassQNetwork


GraphState = tuple[Data, Tensor]  # Graph and its global-feature vector [g].


@dataclass(frozen=True)
class Transition:
    """One recorded flip, including its next state and terminal flag."""

    state: GraphState
    action: int
    reward: float
    next_state: GraphState
    done: bool = False


@dataclass
class TrainingResult:
    model: SpinGlassQNetwork
    losses: list[float]
    validation_losses: list[float] = field(default_factory=list)
    validation_energy_gains: list[float] = field(default_factory=list)


def _batch_states(states: Sequence[GraphState]) -> tuple[Batch, Tensor | None]:
    """Collate graph states while preserving their device and dtype."""
    graphs, global_features = zip(*states)
    features = torch.stack(global_features)
    batch = Batch.from_data_list(graphs, exclude_keys=["allowed_flips"])
    masks = [graph.get("allowed_flips") for graph in graphs]
    if any(mask is not None for mask in masks):
        batch.allowed_flips = torch.cat([
            mask if mask is not None else graph.x.new_ones(graph.num_nodes, dtype=torch.bool)
            for graph, mask in zip(graphs, masks)
        ])
    return batch, features if features.size(1) else None


def _to_model_device(
    graph: Data | Batch, features: Tensor | None, *, network: SpinGlassQNetwork
) -> tuple[Data | Batch, Tensor | None]:  # convert dtype and device
    parameter = next(network.parameters())
    graph.x = graph.x.to(parameter)
    graph.edge_attr = graph.edge_attr.to(parameter)
    if features is not None:
        features = features.to(parameter)
    return graph.to(parameter.device), features


def _mask_flip_scores(graph: Data | Batch, scores: Tensor) -> Tensor:
    allowed_flips = graph.get("allowed_flips")
    return scores if allowed_flips is None else scores.masked_fill(~allowed_flips, -torch.inf)


@torch.no_grad()
def select_action(
    *,
    network: SpinGlassQNetwork,
    state: GraphState,
    epsilon: float = 0.0,
) -> int | None:
    """Pick an allowed spin or return None for STOP. Epsilon >= 1 skips scoring."""
    if not epsilon >= 0:
        raise ValueError("epsilon must be nonnegative")
    graph, features = state
    if epsilon >= 1 or (epsilon > 0 and random.random() < epsilon):
        allowed_flips = graph.get("allowed_flips")
        if allowed_flips is None:
            return random.randrange(graph.num_nodes)
        choices = allowed_flips.nonzero(as_tuple=True)[0]
        return choices[random.randrange(choices.numel())].item() if choices.numel() else None

    features = features.unsqueeze(0) if features.numel() else None
    # PyG moves Data tensors in place, so keep replay's graph object separate.
    graph, features = _to_model_device(copy(graph), features, network=network)
    best_value, best_spin = _mask_flip_scores(graph, network(graph, features)).max(dim=0)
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
    scores = _mask_flip_scores(next_batch, online(next_batch, next_features))
    best_scores, best_rows = _best_flip_rows(scores, next_batch)
    choose_flip = best_scores >= 0  # (num_continuing,) bool
    if choose_flip.any():
        next_values = target(next_batch, next_features)  # (N_concat,)
        replay_rows = torch.tensor(rows, device=values.device)  # (num_continuing,), store the index in (B,)
        values[replay_rows[choose_flip]] += gamma * next_values[best_rows[choose_flip]]

    return values


def _compute_loss(
    *,
    online: SpinGlassQNetwork,
    target: SpinGlassQNetwork,
    transitions: Sequence[Transition],
    gamma: float,
) -> Tensor:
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
    if torch.isnan(loss):
        raise FloatingPointError("TD loss is NaN")
    return loss


def optimize_batch(
    *,
    online: SpinGlassQNetwork,
    target: SpinGlassQNetwork,
    optimizer: torch.optim.Optimizer,
    transitions: Sequence[Transition],
    gamma: float = 1.0,
) -> float:
    """Take one optimizer step on a replay minibatch and return its mean TD loss."""
    loss = _compute_loss(online=online, target=target, transitions=transitions, gamma=gamma)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_value_(online.parameters(), 1.0)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def validation_loss(
    *,
    online: SpinGlassQNetwork,
    transitions: Sequence[Transition],
    minibatch_size: int,
    target: SpinGlassQNetwork | None = None,
    gamma: float = 1.0,
) -> float:
    """Compute mean TD loss on fixed transitions without updating either model.

    Use the online model for bootstrap values when target is None. A separate
    target should share the online model's device and dtype. Return inf if
    there are no transitions to score.
    """
    if type(minibatch_size) is not int or minibatch_size <= 0:
        raise ValueError("minibatch_size must be a positive integer")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if not transitions:
        return float("inf")

    target = online if target is None else target
    online_training, target_training = online.training, target.training
    parameter = next(online.parameters())
    total = parameter.new_zeros((), dtype=torch.promote_types(parameter.dtype, torch.float32))
    online.eval()
    target.eval()
    try:
        for start in tqdm(
            range(0, len(transitions), minibatch_size),
            desc="Scoring validation batches", unit="batch", leave=False,
        ):
            batch = transitions[start : start + minibatch_size]
            loss = _compute_loss(online=online, target=target, transitions=batch, gamma=gamma)
            total.add_(loss.to(total.dtype), alpha=len(batch))
        return (total / len(transitions)).item()
    finally:
        online.train(online_training)
        target.train(target_training)


def _save_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        staged = Path(staging_dir) / path.name
        torch.save(checkpoint, staged)
        staged.replace(path)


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
    no_regret: bool = False,
) -> list[Transition]:
    """Collect num_data flips across fresh episodes using a fixed epsilon."""
    if type(num_data) is not int or num_data < 0:
        raise ValueError("num_data must be a nonnegative integer")
    if type(max_flip) is not int or max_flip <= 0:
        raise ValueError("max_flip must be a positive integer")
    if not epsilon >= 0:
        raise ValueError("epsilon must be nonnegative when collecting flips")
    if "seed" in lattice_kwargs:
        raise ValueError("Omit seed from lattice_kwargs and use torch.manual_seed for reproducibility")

    lattice_options = dict(lattice_kwargs, device=next(network.parameters()).device)
    transitions: list[Transition] = []
    snapshot_kwargs = dict(
        higher_order_stability=higher_order_stability, use_history=use_history,
        max_flip=max_flip, no_regret=no_regret,
    )
    empty_episodes = 0
    with tqdm(total=num_data, desc="Collecting rollout flips", unit="flip", leave=False) as progress:
        while len(transitions) < num_data:
            lattice = lattice_factory(**lattice_options)
            lattice.reset(random_init=random_init)
            state = lattice.snapshot_to_data(**snapshot_kwargs)

            flip_limit = min(max_flip, lattice.num_spins) if no_regret else max_flip
            num_steps = min(flip_limit, num_data - len(transitions))
            for num_flips in range(1, num_steps + 1):
                action = select_action(network=network, state=state, epsilon=epsilon)
                if action is None:
                    if epsilon == 0 and num_flips == 1:
                        empty_episodes += 1
                        if empty_episodes == 1000:
                            raise RuntimeError("Greedy rollout stopped immediately on 1,000 consecutive lattices")
                    break

                empty_episodes = 0
                reward = -lattice.flip(action).item()
                next_state = lattice.snapshot_to_data(**snapshot_kwargs)
                transitions.append(
                    Transition(
                        _cpu_state(state), action, reward, _cpu_state(next_state), done=num_flips == flip_limit
                    )
                )
                progress.update(1)
                state = next_state

    return transitions


@torch.no_grad()
def evaluate(
    *,
    lattice: IsingBase,
    network: SpinGlassQNetwork,
    max_flip: int,
    random_init: bool = False,
    higher_order_stability: int = 0,
    use_history: bool = False,
    random_seed: int | None = None,
    store_on_cpu: bool = True,
    no_regret: bool = False,
) -> list[Transition]:
    """Return the flips from a greedy episode, optionally seeding the initial spins.

    Set ``store_on_cpu=False`` to keep the returned states on the lattice device.
    """
    if type(max_flip) is not int or max_flip <= 0:
        raise ValueError("max_flip must be a positive integer")

    transitions: list[Transition] = []
    snapshot_kwargs = dict(
        higher_order_stability=higher_order_stability, use_history=use_history,
        max_flip=max_flip, no_regret=no_regret,
    )
    flip_limit = min(max_flip, lattice.num_spins) if no_regret else max_flip
    was_training = network.training
    network.eval()
    try:
        lattice.reset(random_init=random_init, random_seed=random_seed)
        state = lattice.snapshot_to_data(**snapshot_kwargs)
        for num_flips in tqdm(
            range(1, flip_limit + 1), desc="Greedy evaluation", unit="flip", leave=False,
        ):
            action = select_action(network=network, state=state, epsilon=0.0)
            if action is None:
                break

            reward = -lattice.flip(action).item()
            next_state = lattice.snapshot_to_data(**snapshot_kwargs)
            transitions.append(
                Transition(
                    _cpu_state(state) if store_on_cpu else state,
                    action,
                    reward,
                    _cpu_state(next_state) if store_on_cpu else next_state,
                    done=num_flips == flip_limit,
                )
            )
            state = next_state
    finally:
        network.train(was_training)
    return transitions


def train_double_dqn(
    *,
    lattice_factory: str,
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
    epsilon_init: float,
    epsilon_final: float,
    train_dir: str | Path,
    epsilon_anneal_periods: int | None = None,
    save_every_period: int = 1,
    best_saved_by: str = "energy",
    validation_lattice_num: int = 0,
    validate_every_step: int = 0,
    use_history: bool = False,
    higher_order_stability: int = 0,
    random_init: bool = False,
    no_regret: bool = False,
    gamma: float = 1.0,
    optimizer_kwargs: Mapping[str, Any] | None = None,
    global_seed: int | None = None,
    device: torch.device | str = "cuda",
) -> TrainingResult:
    """Train a Double DQN agent on freshly sampled Ising lattices.

    Parameters
    ----------
    lattice_factory : {"Square2D", "Square3D", "Kagome2D"}
        Name of the lattice constructor used to start each episode.
    lattice_kwargs : mapping
        Lattice constructor arguments, including the lattice size. The trainer
        uses the model's device for each lattice. Omit ``seed`` so lattices
        draw couplings from the global PyTorch RNG.
    model_kwargs : mapping
        Arguments for ``SpinGlassQNetwork``. Omit ``node_feature_dim`` and
        ``global_features_dim`` so the trainer can infer them from the features.
        Checkpoints include the inferred widths for model reconstruction.
    max_flip : int
        Positive flip budget per episode.
    num_initial_data : int
        Number of random flip transitions collected during replay warm-up.
    num_data_per_period : int
        Number of flip transitions collected at the start of each training period.
    buffer_size : int
        Maximum number of transitions retained in CPU replay.
    minibatch_size : int
        Number of replay transitions sampled for each optimizer step.
    num_steps_per_period : int
        Number of optimizer steps per training period.
    periods_to_flush_target : int
        Number of training periods between target network updates.
    num_total_periods : int
        Number of data collection and optimization periods.
    epsilon_init : float
        Initial probability of choosing a random flip, in [0, 1].
    epsilon_final : float
        Probability of choosing a random flip from the end of annealing onward.
        Must lie in [0, 1].
    train_dir : str or pathlib.Path
        Output directory for the Ising model JSON, TensorBoard events, and
        checkpoint. The trainer creates the directory as needed.
    epsilon_anneal_periods : int or None, default=None
        Period when the linear schedule reaches ``epsilon_final``. None uses
        ``num_total_periods``. Zero or one uses ``epsilon_final`` from the first
        period.
    save_every_period : int, default=1
        Number of periods between intermediate checkpoint saves. Set to zero
        to save only at the end of training. Both final checkpoints store model
        weights on CPU and record validation metrics when available.
    best_saved_by : {"energy", "loss"}, default="energy"
        Select the best checkpoint by highest mean validation energy gain or
        lowest validation TD loss, respectively.
    validation_lattice_num : int, default=0
        Number of lattices sampled before warm-up for the fixed validation pool.
    validate_every_step : int, default=0
        Number of optimizer steps between validations within each period.
        Set to zero to disable validation.
    use_history : bool, default=False
        Include the normalized per-spin flip count ``C_i/T`` as a node feature
        and elapsed episode progress ``t/T`` as a global feature.
    higher_order_stability : int, default=0
        When at least two, add incident bond energy sums for powers two through
        this value as node features.
    random_init : bool, default=False
        Start each episode with randomly initialized spins. The default starts
        with all spins up.
    no_regret : bool, default=False
        Allow each spin to be flipped at most once per episode when enabled.
    gamma : float, default=1.0
        Discount factor for Double DQN targets, in the interval [0, 1].
    optimizer_kwargs : mapping or None, default=None
        Keyword arguments passed to ``torch.optim.Adam``, such as ``lr``.
    global_seed : int or None, default=None
        Seed from 0 through 2**32 - 1 for Python, NumPy, and PyTorch, including
        CUDA. None uses their existing global RNG states.
    device : torch.device or str, default="cuda"
        Device used by both Q-networks and by live lattices.

    Returns
    -------
    TrainingResult
        The trained online network, training TD losses, validation TD losses,
        and mean validation energy gains in the order they were recorded.

    Notes
    -----
    Warm-up and each training period start with a fresh lattice. Warm-up uses
    ``epsilon=2`` to select only random flips. The trainer clamps each gradient
    value to [-1, 1] before updating the online network.

    Before warm-up, the trainer writes the lattice and episode settings to
    ``ising_model.json``. It records ``train/loss`` in TensorBoard after each
    optimizer step. Validation starts greedy episodes on fixed lattices and
    initial spins. It logs mean energy gain from the start to the end of each
    episode and TD loss, using infinite TD loss if the pool produces no flips.
    The best checkpoint uses the metric selected by ``best_saved_by`` and
    uses the current model until a finite value is available.
    """
    if global_seed is not None:
        np.random.seed(global_seed)
        random.seed(global_seed)
        torch.manual_seed(global_seed)

    positive_counts = dict(
        max_flip=max_flip, buffer_size=buffer_size,
        minibatch_size=minibatch_size, periods_to_flush_target=periods_to_flush_target,
    )
    for name, value in positive_counts.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if epsilon_anneal_periods is None:
        epsilon_anneal_periods = num_total_periods
    nonnegative_counts = dict(
        num_initial_data=num_initial_data, num_data_per_period=num_data_per_period,
        num_steps_per_period=num_steps_per_period, num_total_periods=num_total_periods,
        epsilon_anneal_periods=epsilon_anneal_periods,
        validation_lattice_num=validation_lattice_num, validate_every_step=validate_every_step,
    )
    for name, value in nonnegative_counts.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name, value in (("epsilon_init", epsilon_init), ("epsilon_final", epsilon_final)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1] for on-the-fly data collection")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if not isinstance(save_every_period, int) or save_every_period < 0:
        raise ValueError("save_every_period must be a nonnegative integer")
    if best_saved_by not in ("energy", "loss"):
        raise ValueError("best_saved_by must be 'energy' or 'loss'")
    if validate_every_step and not validation_lattice_num:
        raise ValueError("validation_lattice_num must be positive for validation")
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
    for name in feature_widths:
        if name in model_options:
            raise ValueError(f"Omit {name} from model_kwargs. The trainer infers it from the features.")
    model_options.update(feature_widths)

    if "seed" in lattice_kwargs:
        raise ValueError("Omit seed from lattice_kwargs and use torch.manual_seed for reproducibility")
    factory = get_lattice_factory(lattice_factory)
    lattice_arguments = signature(factory).bind(**lattice_kwargs)
    lattice_arguments.apply_defaults()
    lattice_options = lattice_arguments.arguments
    lattice_options.pop("seed", None)
    episode_kwargs = dict(
        max_flip=max_flip, random_init=random_init, higher_order_stability=higher_order_stability,
        use_history=use_history, no_regret=no_regret,
    )

    train_dir = Path(train_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    config = dict(
        lattice_factory=lattice_factory,
        lattice_kwargs=dict(lattice_options, device=str(device)),
        episode_kwargs=episode_kwargs,
    )
    ising_model_path = train_dir / "ising_model.json"
    with TemporaryDirectory(dir=train_dir) as staging_dir:
        staged = Path(staging_dir) / ising_model_path.name
        staged.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        staged.replace(ising_model_path)

    with torch.device("cpu"):
        online = SpinGlassQNetwork(**model_options).to(device)
    target = deepcopy(online).requires_grad_(False).eval()
    optimizer = torch.optim.Adam(online.parameters(), **(optimizer_kwargs or {}))
    validation_pool = []
    if validate_every_step:
        pool_kwargs = dict(lattice_options, device=next(online.parameters()).device)
        validation_pool = [factory(**pool_kwargs) for _ in range(validation_lattice_num)]
    rollout_kwargs = dict(
        lattice_factory=factory, lattice_kwargs=lattice_options, network=online, **episode_kwargs
    )
    replay: deque[Transition] = deque(maxlen=buffer_size)
    losses: list[float] = []
    validation_losses: list[float] = []
    validation_energy_gains: list[float] = []
    val_loss = None
    val_gain = None
    best_score = -float("inf")
    best_checkpoint = None

    def make_checkpoint(period: int, val_loss: float | None, val_gain: float | None) -> dict[str, Any]:
        return {
            "period": period,
            "step": len(losses),
            "validation_loss": val_loss,
            "validation_energy_gain": val_gain,
            "model_kwargs": model_options,
            "model_state_dict": {
                name: tensor.to("cpu", copy=True) for name, tensor in online.state_dict().items()
            },
        }

    with SummaryWriter(log_dir=str(train_dir)) as writer:
        # warmup
        online.eval()
        replay.extend(roll_out(**rollout_kwargs, num_data=num_initial_data, epsilon=2.0))
        # train
        for period in range(1, num_total_periods + 1):
            # generate data
            epsilon = epsilon_final
            if period < epsilon_anneal_periods:
                fraction = (period - 1) / (epsilon_anneal_periods - 1)
                epsilon = (1 - fraction) * epsilon_init + fraction * epsilon_final
            online.eval()
            replay.extend(roll_out(**rollout_kwargs, num_data=num_data_per_period, epsilon=epsilon))
            online.train()
            population = list(replay)
            # optimize
            for step in tqdm(
                range(1, num_steps_per_period + 1),
                desc=f"Training period {period}/{num_total_periods}", unit="step",
            ):
                # train
                loss = optimize_batch(
                    online=online, target=target, optimizer=optimizer,
                    transitions=random.sample(population, minibatch_size), gamma=gamma,
                )
                losses.append(loss)
                writer.add_scalar("train/loss", loss, len(losses))
                # validation
                val_loss = None
                val_gain = None
                if validate_every_step and step % validate_every_step == 0:
                    online.eval()
                    validation_data = [
                        transition
                        for seed, lattice in enumerate(validation_pool)
                        for transition in evaluate(
                            lattice=lattice, network=online, random_seed=seed, **episode_kwargs,
                        )
                    ]
                    val_gain = sum(transition.reward for transition in validation_data) / len(validation_pool)
                    val_loss = validation_loss(
                        online=online, target=target, transitions=validation_data,
                        minibatch_size=minibatch_size, gamma=gamma,
                    )
                    validation_losses.append(val_loss)
                    validation_energy_gains.append(val_gain)
                    writer.add_scalar("validation/loss", val_loss, len(losses))
                    writer.add_scalar("validation/mean_final_energy_gain", val_gain, len(losses))
                    # maintain best checkpoint
                    score = val_gain if best_saved_by == "energy" else -val_loss
                    if isfinite(score) and score > best_score:
                        best_score = score
                        best_checkpoint = make_checkpoint(period, val_loss, val_gain)
                    online.train()
            # flush target
            if period % periods_to_flush_target == 0:
                target.load_state_dict(online.state_dict())
            # save checkpoint
            if save_every_period and period % save_every_period == 0:
                latest_checkpoint = make_checkpoint(period, val_loss, val_gain)
                _save_checkpoint(train_dir / "latest_checkpoint.ckpt", latest_checkpoint)
                if validate_every_step:
                    _save_checkpoint(train_dir / "best_checkpoint.ckpt", best_checkpoint or latest_checkpoint)

        # save final
        latest_checkpoint = make_checkpoint(num_total_periods, val_loss, val_gain)
        _save_checkpoint(train_dir / "latest_checkpoint.ckpt", latest_checkpoint)
        _save_checkpoint(train_dir / "best_checkpoint.ckpt", best_checkpoint or latest_checkpoint)

    return TrainingResult(online, losses, validation_losses, validation_energy_gains)
