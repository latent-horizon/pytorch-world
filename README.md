<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark-compact.png">
    <img alt="pytorch-world" src="docs/assets/banner-light-compact.png" width="480">
  </picture>
</p>

<p align="center">
  <b>World models for PyTorch.</b><br>
  Shared layers, objectives, planners and environments, so a new model is a short file and models are easy to compare.
</p>

<p align="center">
  <a href="https://pypi.org/project/torch-world/"><img alt="PyPI" src="https://img.shields.io/pypi/v/torch-world"></a>
  <a href="https://pypi.org/project/torch-world/"><img alt="Downloads" src="https://img.shields.io/pypi/dm/torch-world"></a>
  <a href="https://github.com/latent-horizon/pytorch-world/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/latent-horizon/pytorch-world/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://latent-horizon.github.io/pytorch-world/"><img alt="Docs" src="https://github.com/latent-horizon/pytorch-world/actions/workflows/docs.yml/badge.svg"></a>
  <a href="https://huggingface.co/latenthorizon"><img alt="Hugging Face checkpoints" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-ffd21e"></a>
  <a href="LICENSE.md"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-blue"></a>
  <a href="https://colab.research.google.com/github/latent-horizon/pytorch-world/blob/main/examples/quickstart.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

<p align="center">
  <a href="https://latent-horizon.github.io/pytorch-world/">Documentation</a> ·
  <a href="examples/quickstart.ipynb">Quickstart</a> ·
  <a href="#models">Models</a> ·
  <a href="docs/guides/results.md">Benchmarks</a> ·
  <a href="docs/guides/coding-agents.md">For coding agents</a>
</p>

## Install

```bash
uv add torch_world
```

## Quickstart

Train a world model on a toy environment, then plan toward a goal image.

```python
from torch_world.envs import PointMass
from torch_world.models import LeWM
from torch_world.nn import CLSEncoder
from torch_world.planning import CEM

model = LeWM(CLSEncoder(img_size=32, patch_size=8, embed_dim=64), action_dim=2, embed_dim=64)
episodes = PointMass(batch_size=64).collect(4)
loss = model(episodes["pixels"], episodes["actions"])["loss"]

z = model.eval().encode(episodes["pixels"][:, :1])
goal = model.encode(episodes["pixels"][:, -1:])[:, 0]
actions = CEM(horizon=5, action_dim=2)(model, z, goal)
```

## Architecture

Every model implements `encode`, $x_t \mapsto z_t$, and `predict`, $(z_t, a_t) \mapsto \hat{z}_{t+1}$, on one `WorldModel` interface. Training learns them from data; planning reuses them to imagine rollouts and pick actions.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/architecture-dark.svg">
    <img alt="Architecture: envs and datasets feed a WorldModel, which encodes pixels into latents z and predicts the next latent from z and an action. The model is trained with losses, masks, fit and hub, and planned with CEM, MPPI or GRASP, whose actions go back to the environment." src="docs/assets/diagrams/architecture-light.svg" width="100%">
  </picture>
</p>

## Models

### World models

Action-conditioned: predict the next latent from the current one and an action, then plan toward a goal.

<table>
<tr>
<td width="25%" valign="top">
<a href="docs/models/jepa/lewm.md"><b>LeWM</b></a> <sub>JEPA</sub><br>
<sub>End-to-end from pixels: next-embedding MSE plus SIGReg.</sub><br>
<code>SIGReg</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/pldm.md"><b>PLDM</b></a> <sub>JEPA</sub><br>
<sub>Reward-free latent dynamics unrolled open loop.</sub><br>
<code>VICReg</code> <code>multi-step</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/lpwm.md"><b>LpWM</b></a> <sub>JEPA</sub><br>
<sub>LeWM with sparse, non-negative latents.</sub><br>
<code>RDMReg</code> <code>sparse</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/flowjepa.md"><b>Flow-JEPA</b></a> <sub>JEPA</sub><br>
<sub>Flow-matching predictor that samples many futures.</sub><br>
<code>flow matching</code>
</td>
</tr>
<tr>
<td width="25%" valign="top">
<a href="docs/models/jepa/varjepa.md"><b>Variational JEPA</b></a> <sub>JEPA</sub><br>
<sub>Gaussian predictor whose variance measures uncertainty.</sub><br>
<code>NLL + KL</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/adajepa.md"><b>AdaJEPA</b></a> <sub>JEPA</sub><br>
<sub>Keeps adapting its predictor while it plans.</sub><br>
<code>test-time adaptation</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/causaljepa.md"><b>Causal-JEPA</b></a> <sub>JEPA</sub><br>
<sub>Object-level dynamics over frozen slots.</sub><br>
<code>object masking</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/cfjepa.md"><b>CF-JEPA</b></a> <sub>JEPA</sub><br>
<sub>Splits the latent into controllable and distractor parts.</sub><br>
<code>distractors</code>
</td>
</tr>
<tr>
<td width="25%" valign="top">
<a href="docs/models/jepa/tdjepa.md"><b>TD-JEPA</b></a> <sub>JEPA</sub><br>
<sub>Zero-shot RL from successor-feature prediction.</sub><br>
<code>zero-shot RL</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/hwm.md"><b>HWM</b></a> <sub>JEPA</sub><br>
<sub>A second level over waypoints, driven by macro-actions.</sub><br>
<code>hierarchical</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/hjepa.md"><b>H-JEPA</b></a> <sub>JEPA</sub><br>
<sub>Two JEPA levels trained together end to end.</sub><br>
<code>hierarchical</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/robojepa.md"><b>RoboJEPA</b></a> <sub>JEPA</sub><br>
<sub>One predictor for many robots and cameras.</sub><br>
<code>multi-embodiment</code>
</td>
</tr>
<tr>
<td width="25%" valign="top">
<a href="docs/models/dino/dinowm.md"><b>DINO-WM</b></a> <sub>DINO</sub><br>
<sub>Dynamics over frozen DINOv2 patch features.</sub><br>
<code>frozen encoder</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/tdmpc/tdmpc2.md"><b>TD-MPC2</b></a> <sub>TD-MPC</sub><br>
<sub>Reward-driven latent model with Q-ensemble, planned by MPPI.</sub><br>
<code>TD learning</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/dreamer/dreamerv3.md"><b>DreamerV3</b></a> <sub>Dreamer</sub><br>
<sub>RSSM with a pixel decoder and an actor-critic in imagination.</sub><br>
<code>reconstruction</code>
</td>
<td width="25%"></td>
</tr>
</table>

### World action models

Predict the future and generate the actions that reach it, in one network.

<table>
<tr>
<td width="25%" valign="top">
<a href="docs/models/jepa/lewam.md"><b>LeWAM</b></a> <sub>JEPA</sub><br>
<sub>Latent dynamics plus a flow-matching action policy.</sub><br>
<code>flow matching</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/vlajepa.md"><b>VLA-JEPA</b></a> <sub>JEPA</sub><br>
<sub>A vision-language-action policy that also drives a world model.</sub><br>
<code>language</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/wam/dreamzero.md"><b>DreamZero</b></a> <sub>WAM</sub><br>
<sub>Autoregressive video-action diffusion on video-VAE latents.</sub><br>
<code>diffusion</code>
</td>
<td width="25%"></td>
</tr>
</table>

### Representation learning

Self-supervised encoders for images, video and language, evaluated with frozen-feature probes.

<table>
<tr>
<td width="25%" valign="top">
<a href="docs/models/jepa/ijepa.md"><b>I-JEPA</b></a> <sub>JEPA</sub><br>
<sub>Predict masked image blocks from a context block.</sub><br>
<code>image</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/vjepa.md"><b>V-JEPA</b></a> <sub>JEPA</sub><br>
<sub>Predict masked spatio-temporal tubes; covers V-JEPA 2.</sub><br>
<code>video</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/vjepa21.md"><b>V-JEPA 2.1</b></a> <sub>JEPA</sub><br>
<sub>Deep self-supervision over four levels for dense features.</sub><br>
<code>video</code> <code>dense</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/lejepa.md"><b>LeJEPA</b></a> <sub>JEPA</sub><br>
<sub>Views predict the global mean; no teacher, no schedules.</sub><br>
<code>image</code> <code>SIGReg</code>
</td>
</tr>
<tr>
<td width="25%" valign="top">
<a href="docs/models/jepa/levjepa.md"><b>LeVJEPA</b></a> <sub>JEPA</sub><br>
<sub>LeJEPA for video with 95% of tokens dropped.</sub><br>
<code>video</code> <code>SIGReg</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/jepa/vljepa.md"><b>VL-JEPA</b></a> <sub>JEPA</sub><br>
<sub>Predict a text answer's embedding from vision and a query.</sub><br>
<code>vision-language</code>
</td>
<td width="25%" valign="top">
<a href="docs/models/dino/dinov2.md"><b>DINOv2</b></a> <sub>DINO</sub><br>
<sub>Self-distillation with DINO, iBOT and KoLeo.</sub><br>
<code>image</code>
</td>
<td width="25%"></td>
</tr>
</table>


## Links

[Documentation](https://latent-horizon.github.io/pytorch-world/) · [Cloud GPUs](docs/guides/cloud-gpus.md) · [Environments](docs/guides/benchmark-environments.md) · [Contributing](CONTRIBUTING.md) · [Governance](GOVERNANCE.md) · [Security](SECURITY.md)

## Contributors

<a href="https://github.com/latent-horizon/pytorch-world/graphs/contributors">
  <img alt="Contributors" src="https://contrib.rocks/image?repo=latent-horizon/pytorch-world">
</a>

## License

[Apache 2.0](LICENSE.md). Supported by [Latent Horizon](https://github.com/latent-horizon).
