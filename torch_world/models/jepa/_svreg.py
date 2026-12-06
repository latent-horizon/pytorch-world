from collections.abc import Callable

import torch
from torch import Tensor, nn

from torch_world.losses.svreg import SVReg, slowness
from torch_world.models.base import WorldModel
from torch_world.nn.transformer import MLP, Transformer


class RegJEPA(WorldModel):
    """A JEPA world model trained end to end with a pluggable anti-collapse regularizer, to compare regularizers.

    Each frame is encoded to one embedding. A causal transformer, conditioned on action embeddings through adaLN-zero,
    predicts the next embedding from the last ``history`` frames. There is no EMA target and no stop-gradient, so the
    regularizer alone keeps the latent from collapsing: ``loss = pred + lamb * reg (+ beta * slow)``.

    ``regularizer`` is any module mapping latents ``(..., N, D)``, samples on dim ``-2``, to a scalar
    (``SVReg``, ``SIGReg``, ``VICReg`` or your own; ``losses.check_regularizer`` tests the contract). It sees the
    latents of every frame of the batch pooled, ``(B * T, D)``, or each frame's batch apart, ``(T, B, D)``, with
    ``per_frame``. Two options favor slowly changing factors, as in Slow SVReg: ``slow_fraction`` of the channels (the
    last ones) get the variance-normalized slowness term with weight ``beta``, and ``gate`` turns the predictor into a
    gated residual, ``z_t + c * f(z_{<=t}, a_t)`` with a learned per-channel ``c`` starting at ``gate``.

    Args:
        encoder: module mapping images ``(N, C, H, W)`` to embeddings ``(N, embed_dim)``.
        action_dim: dimension of one action.
        regularizer: the anti-collapse term; ``SVReg()`` by default.
        lamb: weight of the regularizer.
        per_frame: apply the regularizer to each frame's batch instead of all frames pooled.
        proj_dim: hidden width of a BatchNorm MLP projector after the encoder, as in LeWM (none by default).
        slow_fraction: fraction of the channels trained to change slowly.
        beta: weight of the slowness term; ``1 / lamb`` by default (0 when ``lamb`` is 0).
        gate: initial gate of the gated residual predictor; a plain predictor when ``None``.
    """

    def __init__(
        self,
        encoder: nn.Module,
        action_dim: int,
        regularizer: Callable[[Tensor], Tensor] | None = None,
        embed_dim: int = 128,
        history: int = 3,
        depth: int = 4,
        num_heads: int = 4,
        head_dim: int = 32,
        mlp_dim: int = 512,
        dropout: float = 0.0,
        lamb: float = 10.0,
        per_frame: bool = False,
        proj_dim: int | None = None,
        slow_fraction: float = 0.0,
        beta: float | None = None,
        gate: float | None = None,
    ):
        super().__init__()
        self.history, self.lamb, self.per_frame = history, lamb, per_frame
        self.num_slow = round(slow_fraction * embed_dim)
        self.beta = (1 / lamb if lamb else 0.0) if beta is None else beta
        self.encoder = encoder
        self.projector = MLP([embed_dim, proj_dim, embed_dim], norm=nn.BatchNorm1d) if proj_dim else nn.Identity()
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, action_dim), MLP([action_dim, 4 * embed_dim, embed_dim], act=nn.SiLU)
        )
        self.pos_embed = nn.Parameter(torch.randn(1, history, embed_dim) * 0.02)
        self.predictor = Transformer(
            embed_dim, depth, num_heads, conditional=True, mlp_dim=mlp_dim, head_dim=head_dim, dropout=dropout
        )
        self.pred_proj = nn.Linear(embed_dim, embed_dim)
        self.gate = None if gate is None else nn.Parameter(torch.full((embed_dim,), float(gate)))
        self.regularizer = regularizer if regularizer is not None else SVReg()

    def encode(self, pixels: Tensor) -> Tensor:
        """``(B, T, C, H, W)`` to ``(B, T, embed_dim)``."""
        return self.projector(self.encoder(pixels.flatten(0, 1))).unflatten(0, pixels.shape[:2])

    def predict(self, z: Tensor, actions: Tensor) -> Tensor:
        T = z.size(1)
        h = self.pred_proj(self.predictor(z + self.pos_embed[:, :T], self.action_encoder(actions), is_causal=True))
        return h if self.gate is None else z + self.gate * h

    def forward(self, pixels: Tensor, actions: Tensor) -> dict[str, Tensor]:
        """``pixels`` ``(B, history + 1, C, H, W)`` and ``actions`` ``(B, history + 1, action_dim)``."""
        z = self.encode(pixels)
        pred = self.predict(z[:, : self.history], actions[:, : self.history])
        pred_loss = (pred - z[:, 1 : self.history + 1]).square().mean()
        reg = self.regularizer(z.transpose(0, 1) if self.per_frame else z.flatten(0, 1))
        out = {"pred_loss": pred_loss, "reg_loss": reg}
        loss = pred_loss + self.lamb * reg
        if self.num_slow:
            out["slow_loss"] = slowness(z[..., -self.num_slow :])
            loss = loss + self.beta * out["slow_loss"]
        return {"loss": loss, **out}


class SlowSVReg(RegJEPA):
    """Slow SVReg: an end-to-end JEPA world model with SVReg, slow channels and a gated residual predictor.

    SVReg puts a floor of 1 on the standard deviation of the latent along random directions, which keeps a smooth map of
    the agent's state (geometry) but can drop slowly changing, hard-to-predict factors such as a resting object
    (content). Two additions keep them: the last ``slow_fraction`` of the channels get the variance-normalized
    slowness term, ``E_t ||b_{t+1} - b_t||^2 / (2 tr Var(b))``, with weight ``beta`` (``1 / lamb``), and the predictor
    is a gated residual, ``z_t + c * f(z_{<=t}, a_t)``, with a learned gate ``c`` starting at ``0.1``:
    ``loss = pred + lamb * svreg + beta * slow``. ``RegJEPA`` with ``SVReg()`` and no slow channels or gate is plain
    SVReg.

    Ren et al., "The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps", 2026.
    Paper: https://arxiv.org/abs/2611.35007

    Args:
        encoder: module mapping images ``(N, C, H, W)`` to embeddings ``(N, embed_dim)``.
        action_dim: dimension of one action.
        regularizer: the anti-collapse term; ``SVReg()`` by default.
    """

    def __init__(
        self,
        encoder: nn.Module,
        action_dim: int,
        lamb: float = 10.0,
        slow_fraction: float = 1 / 8,
        gate: float | None = 0.1,
        regularizer: Callable[[Tensor], Tensor] | None = None,
        **kwargs,
    ):
        super().__init__(
            encoder,
            action_dim,
            regularizer=regularizer if regularizer is not None else SVReg(),
            lamb=lamb,
            slow_fraction=slow_fraction,
            gate=gate,
            **kwargs,
        )
