from torch import Tensor, nn


class VICReg(nn.Module):
    """VICReg's variance and covariance terms, without the invariance term (in a JEPA, the prediction loss).

    The variance term is a hinge ``mean_d max(0, floor - std(x_d))`` on each coordinate; the covariance term is the
    mean squared off-diagonal entry of the sample covariance, which decorrelates the coordinates:
    ``std_coeff * variance + cov_coeff * covariance``.

    Bardes et al., "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning", 2022.
    Paper: https://arxiv.org/abs/2105.04906
    """

    def __init__(self, std_coeff: float = 1.0, cov_coeff: float = 0.04, floor: float = 1.0, eps: float = 1e-4):
        super().__init__()
        self.std_coeff, self.cov_coeff, self.floor, self.eps = std_coeff, cov_coeff, floor, eps

    def forward(self, x: Tensor) -> Tensor:
        """``x`` is ``(..., N, D)`` with samples on dim ``-2``; returns the penalty averaged over leading dims."""
        D = x.size(-1)
        variance = (self.floor - (x.var(-2) + self.eps).sqrt()).relu().mean(-1)
        x = x - x.mean(-2, keepdim=True)
        cov = x.transpose(-1, -2) @ x / (x.size(-2) - 1)
        off_diagonal = cov.square().sum((-1, -2)) - cov.diagonal(dim1=-2, dim2=-1).square().sum(-1)
        return (self.std_coeff * variance + self.cov_coeff * off_diagonal / (D * (D - 1))).mean()
