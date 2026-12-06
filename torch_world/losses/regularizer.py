from collections.abc import Callable

import torch
from torch import Tensor


def check_regularizer(
    regularizer: Callable[[Tensor], Tensor], dim: int = 16, samples: int = 512, seed: int = 0
) -> dict[str, float]:
    """Check that ``regularizer`` meets the anti-collapse contract and return its value on four test latents.

    The contract is the one ``RegJEPA`` relies on: ``regularizer(x)`` takes latents ``(..., N, D)`` with samples on
    dim ``-2``, returns a finite scalar, passes gradients back to ``x``, and penalizes a collapsed latent (every sample
    the same up to tiny noise) and a rank-one latent (every coordinate a copy of one) more than a spread one (i.i.d.
    standard normal). Raises ``AssertionError`` naming the first broken rule.

    Returns:
        the penalty on ``"spread"``, ``"collapsed"`` and ``"rank_one"`` latents ``(samples, dim)``, and
        ``"per_frame"``, the spread latent reshaped to ``(4, samples // 4, dim)``.
    """
    g = torch.Generator().manual_seed(seed)
    spread = torch.randn(samples, dim, generator=g)
    latents = {
        "spread": spread,
        "collapsed": torch.randn(1, dim, generator=g) + 1e-3 * torch.randn(samples, dim, generator=g),
        "rank_one": torch.randn(samples, 1, generator=g).expand(-1, dim).contiguous(),
        "per_frame": spread[: samples // 4 * 4].reshape(4, samples // 4, dim),
    }
    values = {}
    for name, x in latents.items():
        x = x.clone().requires_grad_(True)
        value = regularizer(x)
        assert isinstance(value, Tensor) and value.dim() == 0, f"{name}: expected a scalar tensor, got {value!r}"
        assert value.isfinite(), f"{name}: penalty is {value.item()}"
        (grad,) = torch.autograd.grad(value, x, allow_unused=True)
        assert grad is not None and grad.isfinite().all(), f"{name}: no finite gradient reaches the latent"
        values[name] = value.item()
    for name in ("collapsed", "rank_one"):
        assert values[name] > values["spread"], f"{name} latent is not penalized more than a spread one: {values}"
    return values
