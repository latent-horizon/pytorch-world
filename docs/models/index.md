# Models

Models are grouped into **families**. Models in a family share a way of learning and a base class, so they can be swapped and compared on the same data, environments and planners. The families are **JEPA**, **DINO**, **TD-MPC**, **Dreamer** and **world action models**; more families and models will be added.

<div class="grid cards tw-models tw-models--families">

-   :material-vector-link:{ .lg } **[JEPA](jepa/index.md)**

    Predict the *representation* of a target, never its pixels; with actions, a latent world model.

-   :material-school-outline:{ .lg } **[DINO](dino/index.md)**

    Self-distillation onto learned prototypes, and world models on its frozen features.

-   :material-chart-timeline-variant:{ .lg } **[TD-MPC](tdmpc/index.md)**

    Decoder-free latent dynamics trained by TD learning, planned for return.

-   :material-weather-night:{ .lg } **[Dreamer](dreamer/index.md)**

    Learn a world model by reconstructing pixels, and learn to act in its imagination.

-   :material-movie-open-play-outline:{ .lg } **[World action models](wam/index.md)**

    Denoise future video and the actions that produce it together; the policy is the model.

</div>

## Every model at a glance

| family | group | model | input | base class | notebook |
|---|---|---|---|---|---|
| JEPA | Action | [LeWM](jepa/lewm.md) | frames + actions | `WorldModel` | [action/lewm](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/lewm.ipynb) |
| JEPA | Action | [PLDM](jepa/pldm.md) | frames + actions | `WorldModel` | [action/pldm](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/pldm.ipynb) |
| JEPA | Action | [LpWM](jepa/lpwm.md) | frames + actions | `WorldModel` | [action/lpwm](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/lpwm.ipynb) |
| JEPA | Action | [SVReg and Slow SVReg](jepa/svreg.md) | frames + actions | `WorldModel` | [experiments/regularizers](https://github.com/latent-horizon/pytorch-world/tree/main/experiments/regularizers) |
| JEPA | Action | [Flow-JEPA](jepa/flowjepa.md) | frames + actions | `WorldModel` | [action/flowjepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/flowjepa.ipynb) |
| JEPA | Action | [Variational JEPA](jepa/varjepa.md) | frames + actions | `WorldModel` | [action/varjepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/varjepa.ipynb) |
| JEPA | Action | [AdaJEPA](jepa/adajepa.md) | frames + actions | `WorldModel` | [action/adajepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/adajepa.ipynb) |
| JEPA | Action | [Causal-JEPA](jepa/causaljepa.md) | object slots (frozen slot encoder) + actions | `WorldModel` | [action/causaljepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/causaljepa.ipynb) |
| JEPA | Action | [CF-JEPA](jepa/cfjepa.md) | frames + actions | `WorldModel` | [action/cfjepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/cfjepa.ipynb) |
| JEPA | Action | [TD-JEPA](jepa/tdjepa.md) | transitions (frames + actions) | `JEPA` (own policy) | [action/tdjepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/tdjepa.ipynb) |
| JEPA | Action | [HWM](jepa/hwm.md) | frames + actions | `WorldModel` | [action/hwm](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/hwm.ipynb) |
| JEPA | Action | [H-JEPA](jepa/hjepa.md) | frames + actions | `WorldModel` | [action/hjepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/hjepa.ipynb) |
| JEPA | Action | [LeWAM](jepa/lewam.md) | frames + actions (+ goal image) | `WorldActionModel` | [action/lewam](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/lewam.ipynb) |
| JEPA | Action | [RoboJEPA](jepa/robojepa.md) | multi-view frames + actions + states | `WorldModel` | [action/robojepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/robojepa.ipynb) |
| JEPA | Vision-language-action | [VLA-JEPA](jepa/vlajepa.md) | image + instruction (+ future frames as targets) | `WorldActionModel` | [action/vlajepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/vlajepa.ipynb) |
| JEPA | Vision | [I-JEPA](jepa/ijepa.md) | images | `JEPA` | [vision/ijepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/vision/ijepa.ipynb) |
| JEPA | Vision | [LeJEPA](jepa/lejepa.md) | images | `JEPA` | [vision/lejepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/vision/lejepa.ipynb) |
| JEPA | Vision | [V-JEPA](jepa/vjepa.md) | video | `JEPA` | [vision/vjepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/vision/vjepa.ipynb) |
| JEPA | Vision | [V-JEPA 2.1](jepa/vjepa21.md) | video or images | `JEPA` | [vision/vjepa21](https://github.com/latent-horizon/pytorch-world/blob/main/examples/vision/vjepa21.ipynb) |
| JEPA | Vision | [LeVJEPA](jepa/levjepa.md) | video | `JEPA` | [vision/levjepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/vision/levjepa.ipynb) |
| JEPA | Vision-language | [VL-JEPA](jepa/vljepa.md) | images or video + text | `JEPA` | [vqa/vljepa](https://github.com/latent-horizon/pytorch-world/blob/main/examples/vqa/vljepa.ipynb) |
| DINO | Action | [DINO-WM](dino/dinowm.md) | frames + actions + proprioception | `WorldModel` | [action/dinowm](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/dinowm.ipynb) |
| DINO | Vision | [DINOv2](dino/dinov2.md) | images | `nn.Module` | [vision/dinov2](https://github.com/latent-horizon/pytorch-world/blob/main/examples/vision/dinov2.ipynb) |
| TD-MPC | Control | [TD-MPC2](tdmpc/tdmpc2.md) | states or frames + actions + rewards | `WorldModel` | [action/tdmpc2](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/tdmpc2.ipynb) |
| Dreamer | Action | [DreamerV3](dreamer/dreamerv3.md) | frames + actions (+ rewards) | `WorldModel` | [action/dreamerv3](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/dreamerv3.ipynb) |
| WAM | Action | [DreamZero](wam/dreamzero.md) | video-VAE latents + actions (+ states, goal image) | `WorldActionModel` | [action/dreamzero](https://github.com/latent-horizon/pytorch-world/blob/main/examples/action/dreamzero.ipynb) |

Every model's `forward` returns a dict with a scalar `"loss"`. Every `WorldModel` also has `encode`, `predict` and `rollout`, and plans with [`CEM`](../guides/planning.md) out of the box; TD-MPC2 plans for reward with `MPPI`. A `WorldActionModel` also samples its own actions (`sample_actions`) and plans with `WAMPlanner`. To add a model, see [Bring your own model](../guides/custom-model.md).
