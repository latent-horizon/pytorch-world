# Bring your own regularizer

An end-to-end JEPA keeps its latent from collapsing with one term: SIGReg, VICReg, SVReg, or yours. A regularizer is any module, or function, that maps latents to a scalar penalty:

```python
penalty = regularizer(x)     # x (..., N, D), samples on dim -2  ->  scalar
```

Leading dimensions are independent groups, averaged in the result. [`RegJEPA`](../models/jepa/svreg.md) passes every frame of the batch pooled, `(B * T, D)`, or each frame's batch apart, `(T, B, D)`, with `per_frame=True`. The built-in `SIGReg`, `VICReg` and `SVReg` follow this contract.

## An example: whitening

```python
import torch
from torch import nn


class Whitening(nn.Module):
    """Pull the sample covariance of the latent toward the identity: unit variance, decorrelated coordinates."""

    def forward(self, x):
        x = x - x.mean(-2, keepdim=True)
        cov = x.transpose(-1, -2) @ x / (x.size(-2) - 1)
        return (cov - torch.eye(x.size(-1), device=x.device)).square().mean()
```

## Test it

`check_regularizer` runs the contract on four latents: a spread one (i.i.d. standard normal), a collapsed one (every sample the same), a rank-one one (every coordinate a copy of one value) and a per-frame one `(4, N, D)`. It asserts a finite scalar, gradients back to the latent, and a higher penalty for the collapsed and rank-one latents than for the spread one, and returns the four values:

```python
from torch_world.losses import SVReg, check_regularizer

check_regularizer(SVReg())
# about {'spread': 0.0004, 'collapsed': 0.98, 'rank_one': 0.24, 'per_frame': 0.002}; SVReg draws new directions per call

check_regularizer(Whitening())
# {'spread': 0.002, 'collapsed': 0.062, 'rank_one': 0.997, 'per_frame': 0.008}

check_regularizer(lambda x: 0 * x.sum())
# AssertionError: collapsed latent is not penalized more than a spread one: ...
```

A penalty that is blind to one of the failure modes fails with the name of the latent it missed. A floor on each coordinate's variance alone, for example, passes the collapsed latent but not the rank-one one: every coordinate keeps its variance while they all copy one value. To keep a new built-in regularizer covered, add it to the parametrized `test_regularizers_meet_the_contract` in `tests/test_losses.py`.

## Train and compare

```python
from torch_world.models import RegJEPA
from torch_world.nn import CLSEncoder
from torch_world.utils import fit

model = RegJEPA(CLSEncoder(img_size=64, patch_size=8, embed_dim=128), action_dim=2, regularizer=Whitening(), lamb=10.0)
fit(model, loader, epochs=5)          # logs loss, pred_loss and reg_loss
```

The [regularizer comparison](https://github.com/latent-horizon/pytorch-world/tree/main/experiments/regularizers) trains each entry of `REGULARIZERS` in `experiments/regularizers/run.py` on the U-maze, the Medium maze and Two-Rooms with the same encoder, predictor, data and planner, and reports planning success, distance fidelity, position probes and latent maps; add an entry and run `python run.py grid` again: only its cells train, and `python aggregate.py` adds it to every table and figure. To share it as a library loss, put it in `torch_world/losses/`, export it from `torch_world/losses/__init__.py` (so `hub.from_pretrained` can rebuild a model that uses it), and list it in `docs/api/losses.md`.
