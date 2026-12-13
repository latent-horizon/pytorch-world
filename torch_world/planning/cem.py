import torch
from torch import Tensor

from torch_world.models.base import WorldModel


class CEM:
    """Cross-entropy method over action sequences in the latent space of a ``WorldModel``.

    Each iteration samples ``num_samples`` sequences from a diagonal Gaussian, rolls them out with the model and
    refits the Gaussian to the ``num_elites`` cheapest under ``model.cost``. The ``"final"`` objective scores the last
    imagined latent; ``"path"`` averages the cost of every imagined latent, which rewards getting close early. Under
    MPC, where only the first action runs, ``"path"`` keeps the planner from postponing its moves. With ``keep_mean``
    the first sample of every iteration is the current mean, as in stable-worldmodel's CEM, so a good mean is never
    lost to an unlucky draw.

    Costs are ranked in fp32 and the sampling distribution is kept in fp32 even when the caller runs under
    ``torch.autocast``: bf16 keeps about three significant digits, too few to order close candidate costs.
    """

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        num_samples: int = 300,
        num_elites: int = 30,
        iterations: int = 10,
        std: float = 1.0,
        bounds: tuple[float, float] | None = None,
        objective: str = "final",
        keep_mean: bool = False,
    ):
        if not 0 < num_elites <= num_samples:
            raise ValueError("CEM needs 0 < num_elites <= num_samples")
        if objective not in ("final", "path"):
            raise ValueError(f"objective must be 'final' or 'path', not {objective!r}")
        self.horizon, self.action_dim = horizon, action_dim
        self.num_samples, self.num_elites, self.iterations = num_samples, num_elites, iterations
        self.std = std
        self.bounds = bounds
        self.objective = objective
        self.keep_mean = keep_mean

    @torch.no_grad()
    def __call__(
        self,
        model: WorldModel,
        z: Tensor,
        goal: Tensor,
        past_actions: Tensor | None = None,
        generator: torch.Generator | None = None,
        initial_mean: Tensor | None = None,
        **cond,
    ) -> Tensor:
        """Plan ``(B, horizon, action_dim)`` from context latents ``z`` ``(B, T0, ...)`` toward ``goal`` ``(B, ...)``.

        ``past_actions`` ``(B, T0 - 1, action_dim)`` are the actions between context frames; ``cond`` tensors with a
        batch dim are forwarded to ``model.rollout``.
        """
        B, S, T0 = z.size(0), self.num_samples, z.size(1)
        shape = (B, self.horizon, self.action_dim)
        if initial_mean is not None and initial_mean.shape != shape:
            raise ValueError(f"Expected initial_mean of shape {shape}")
        mean = (
            z.new_zeros(shape, dtype=torch.float32)
            if initial_mean is None
            else initial_mean.to(z.device, torch.float32)
        )
        std = torch.full_like(mean, self.std)
        past = _context_actions(z, past_actions, self.action_dim, S)
        batch = torch.arange(B, device=z.device)[:, None]
        z, goal, cond = _repeat(z, S), _repeat(goal, S), {k: _repeat(v, S) for k, v in cond.items()}
        for _ in range(self.iterations):
            noise = torch.randn(B, S, self.horizon, self.action_dim, device=z.device, generator=generator)
            samples = mean[:, None] + std[:, None] * noise
            if self.keep_mean:
                samples[:, 0] = mean
            if self.bounds is not None:
                samples = samples.clamp(*self.bounds)
            actions = samples.flatten(0, 1).to(z.dtype)
            if past.size(1):
                actions = torch.cat([past, actions], dim=1)
            rollout = model.rollout(z, actions, **cond)
            if self.objective == "path":
                cost = torch.stack([fp32_cost(model, rollout[:, : t + 1], goal) for t in range(T0, rollout.size(1))])
                cost = cost.mean(0)
            else:
                cost = fp32_cost(model, rollout, goal)
            cost = cost.view(B, S)
            elites = samples[batch, cost.topk(self.num_elites, largest=False).indices]
            mean, std = elites.mean(1), elites.std(1, unbiased=self.num_elites > 1)
        return mean.to(z.dtype)


def fp32_cost(model, rollout: Tensor, goal: Tensor) -> Tensor:
    """``model.cost(rollout, goal)`` in fp32, for ranking candidates.

    Under ``torch.autocast`` the cost runs with autocast disabled on fp32 copies of its inputs, so a cost network
    with fp32 weights scores in full precision; otherwise the inputs keep their dtype and only the result is upcast.
    """
    device = rollout.device.type
    try:
        autocast = torch.is_autocast_enabled(device)
    except TypeError:  # torch < 2.4 takes no device
        autocast = torch.is_autocast_cpu_enabled() if device == "cpu" else torch.is_autocast_enabled()
    if autocast:
        with torch.autocast(device, enabled=False):
            return model.cost(rollout.float(), goal.float()).float()
    return model.cost(rollout, goal).float()


def _context_actions(z: Tensor, past_actions: Tensor | None, action_dim: int, samples: int = 1) -> Tensor:
    expected = (z.size(0), z.size(1) - 1, action_dim)
    if past_actions is None and expected[1] == 0:
        return z.new_empty(z.size(0) * samples, 0, action_dim)
    if past_actions is None or past_actions.shape != expected:
        raise ValueError(f"Expected past_actions of shape {expected} between context frames")
    past = past_actions.detach().to(z)
    return past if samples == 1 else _repeat(past, samples)


def _repeat(x, n: int):
    return x.repeat_interleave(n, dim=0) if isinstance(x, Tensor) else x
