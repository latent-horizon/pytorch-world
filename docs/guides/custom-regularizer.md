# Bring your own regularizer

An end-to-end JEPA keeps its latent from collapsing with one term: SIGReg, VICReg, SVReg, or yours. A regularizer is any module, or function, that maps latents to a scalar penalty:

```python
penalty = regularizer(x)     # x (..., N, D), samples on dim -2  ->  scalar
```

Leading dimensions are independent groups, averaged in the result. [`RegJEPA`](../models/jepa/svreg.md) passes every frame of the batch pooled, `(B * T, D)`, or each frame's batch apart, `(T, B, D)`, with `per_frame=True`. The built-in `SIGReg`, `VICReg` and `SVReg` follow this contract.

## An example: a coordinate-wise floor

```python
import torch
from torch import nn


class AxisFloor(nn.Module):
    """A floor of 1 on the standard deviation of each coordinate: SVReg with the coordinate axes as directions."""

    def forward(self, x):
        return (1 - (x.var(-2) + 1e-4).sqrt()).relu().square().mean()
```

## Test it

`check_regularizer` runs the contract on four latents: a spread one (i.i.d. standard normal), a collapsed one (every sample the same), a rank-one one (every coordinate a copy of one value) and a per-frame one `(4, N, D)`. It asserts a finite scalar, gradients back to the latent, and a higher penalty for the collapsed and rank-one latents than for the spread one, and returns the four values:

```python
from torch_world.losses import SVReg, check_regularizer

check_regularizer(SVReg())
# about {'spread': 0.0004, 'collapsed': 0.98, 'rank_one': 0.24, 'per_frame': 0.002}; SVReg draws new directions per call

check_regularizer(AxisFloor())
# AssertionError: rank_one latent is not penalized more than a spread one
```

The axis floor fails: a latent whose coordinates all copy one value keeps every coordinate's variance, so the floor sees nothing, though only one direction of the latent varies. SVReg's random directions catch it. To keep a new built-in regularizer covered, add it to the parametrized `test_regularizers_meet_the_contract` in `tests/test_losses.py`.

## Train and compare

```python
from torch_world.models import RegJEPA
from torch_world.nn import CLSEncoder
from torch_world.utils import fit

model = RegJEPA(CLSEncoder(img_size=64, patch_size=8, embed_dim=128), action_dim=2, regularizer=AxisFloor(), lamb=10.0)
fit(model, loader, epochs=5)          # logs loss, pred_loss and reg_loss
```

The [regularizers comparison](../examples/comparisons/regularizers.md) trains each entry of one dictionary on the U-maze, the Medium maze and Two-Rooms with the same encoder, predictor, data and planner, and reports planning success, distance fidelity and position probes; add a line to that dictionary to add your regularizer to every table. To share it as a library loss, put it in `torch_world/losses/`, export it from `torch_world/losses/__init__.py` (so `hub.from_pretrained` can rebuild a model that uses it), and list it in `docs/api/losses.md`.
