# SVReg and Slow SVReg

> Ren et al., *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*, 2026. [Paper](https://arxiv.org/abs/2611.35007) · [Experiment](https://github.com/latent-horizon/pytorch-world/tree/main/experiments/regularizers)

An end-to-end JEPA world model, trained without stop-gradient, needs one term that keeps its latent from collapsing. SIGReg pulls the latent toward an isotropic Gaussian and VICReg toward decorrelated coordinates; both were designed for i.i.d. views, while a world model sees correlated trajectories. **Sliced variance regularization (SVReg)** asks for less: only that the standard deviation of the latent along every random direction $u$ stay above 1,

$$
\mathcal{R}_{\mathrm{SVReg}}(z) = \mathbb{E}_{u \sim \mathcal{U}(\mathbb{S}^{d-1})}\Big[\max\big(0,\ 1 - \operatorname{std}_t(z_t \cdot u)\big)^2\Big].
$$

The paper finds that SVReg learns a smooth map of the agent's state (geometry), whose distances track progress in navigation, but can drop slowly changing, hard-to-predict factors such as a resting object (content). **Slow SVReg** keeps them with two additions: a variance-normalized slowness term on a fixed set of slow channels $b_t$ (the last eighth of the latent), and a gated residual predictor that copies the current latent and learns the change,

$$
\mathcal{R}_{\mathrm{slow}}(b) = \frac{\mathbb{E}_t \lVert b_{t+1} - b_t \rVert^2}{2\,\operatorname{tr}\operatorname{Var}(b)}, \qquad \hat z_{t+1} = z_t + c \odot f(z_{\le t}, a_t),
$$

with a learned per-channel gate $c$ initialized at 0.1. The loss is $\lVert \hat z_{t+1} - z_{t+1} \rVert^2 + \lambda\,\mathcal{R}_{\mathrm{SVReg}} + \beta\,\mathcal{R}_{\mathrm{slow}}$, with $\beta = 1/\lambda$.

## Usage

`RegJEPA` is the JEPA of the paper's comparisons with the anti-collapse term as an argument: any module mapping latents `(..., N, D)` to a scalar. `SlowSVReg` is `RegJEPA` with SVReg, slow channels and the gate.

```python
from torch_world.losses import SIGReg, SVReg, VICReg
from torch_world.models import RegJEPA, SlowSVReg
from torch_world.nn import CLSEncoder

encoder = CLSEncoder(img_size=64, patch_size=8, embed_dim=128, depth=4, num_heads=4)
model = SlowSVReg(encoder, action_dim=2, embed_dim=128, lamb=10.0)

svreg = RegJEPA(encoder, action_dim=2, regularizer=SVReg(), lamb=10.0)                           # plain SVReg
sigreg = RegJEPA(encoder, action_dim=2, regularizer=SIGReg(), per_frame=True, proj_dim=512, lamb=0.05)  # LeWM's SIGReg-BN
vicreg = RegJEPA(encoder, action_dim=2, regularizer=VICReg(), lamb=10.0)

out = model(pixels, actions)        # (B, history + 1, C, H, W), (B, history + 1, A)
# out: {"loss", "pred_loss", "reg_loss", "slow_loss"}
```

The regularizer sees the latents of all frames of the batch pooled, `(B * T, D)`, as in the paper, or each frame's batch apart, `(T, B, D)`, with `per_frame=True`. `proj_dim` adds LeWM's BatchNorm MLP projector after the encoder; call [`recompute_batchnorm`](../../guides/training.md#batchnorm-before-evaluation) before planning when you use it (`utils.fit` does). To plug in a regularizer of your own, see [Bring your own regularizer](../../guides/custom-regularizer.md).

The paper selects $\lambda$ and the encoder learning rate per task: $\lambda$ = 100 on the U-maze and PushT, 10 on the Medium maze, 1 on Reacher and 30 on Cube.

## Reference

Arguments and methods: [`RegJEPA`](../../api/models.md#torch_world.models.RegJEPA), [`SlowSVReg`](../../api/models.md#torch_world.models.SlowSVReg), [`SVReg`](../../api/losses.md#torch_world.losses.SVReg) and [`slowness`](../../api/losses.md#torch_world.losses.slowness) in the API reference.
