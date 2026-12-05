import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SVReg(nn.Module):
    """Sliced Variance Regularization: a one-sided floor on the standard deviation of the latent along random directions.

    Projects the samples on ``num_slices`` random unit directions ``u`` and penalizes every direction whose standard
    deviation falls below ``floor``: ``mean_u max(0, floor - std(z @ u))^2``. It constrains no shape of the
    distribution, only that no direction collapses, so a latent can keep the geometry of a smoothly moving state.
    Restricting ``u`` to the coordinate axes gives the squared form of VICReg's variance term; random directions also
    catch two coordinates that copy each other.

    Ren et al., "The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps", 2026.
    Paper: https://arxiv.org/abs/2611.35007

    Args:
        num_slices: random directions drawn at each call.
        floor: the standard deviation below which a direction is penalized.
    """

    def __init__(self, num_slices: int = 1024, floor: float = 1.0, eps: float = 1e-4):
        super().__init__()
        self.num_slices, self.floor, self.eps = num_slices, floor, eps

    def forward(self, x: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """``x`` is ``(..., N, D)`` with samples on dim ``-2``; returns the penalty averaged over slices and leading dims."""
        u = torch.randn(x.size(-1), self.num_slices, generator=generator).to(x)
        std = ((x @ F.normalize(u, dim=0)).var(-2) + self.eps).sqrt()
        return (self.floor - std).relu().square().mean()


def slowness(b: Tensor, eps: float = 1e-6) -> Tensor:
    """Variance-normalized slowness of trajectories ``b`` ``(B, T, K)``: ``E_t ||b_{t+1} - b_t||^2 / (2 tr Var(b))``.

    Slow feature analysis's objective, divided by the total variance over all frames so that shrinking ``b`` cannot
    lower it: 0 for a constant trajectory, about 1 for frames drawn independently.

    Ren et al., "The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps", 2026.
    Paper: https://arxiv.org/abs/2611.35007
    """
    step = (b[:, 1:] - b[:, :-1]).square().sum(-1).mean()
    return step / (2 * b.flatten(0, 1).var(0).sum() + eps)
