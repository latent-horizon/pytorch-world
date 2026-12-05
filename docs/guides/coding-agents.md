# Coding agents

<div class="tw-lead">

Point Claude Code, Codex, Cursor or any other coding agent at `torch_world`: where it finds the docs in a form it can read, the few interfaces it needs, and a complete program to start from.

</div>

## Give the agent the docs {#give-the-agent-the-docs}

The site publishes two plain-text files in the [llms.txt](https://llmstxt.org) format:

| file | holds |
|---|---|
| [`llms.txt`](https://latent-horizon.github.io/pytorch-world/llms.txt) | an index: every guide, model and API page with a one-line summary and its link |
| [`llms-full.txt`](https://latent-horizon.github.io/pytorch-world/llms-full.txt) | the guides, model pages and API reference in one file |

Paste a link into the conversation, or add a line to your project's `AGENTS.md` or `CLAUDE.md`:

```markdown
This project uses torch_world (PyPI: torch-world). Read https://latent-horizon.github.io/pytorch-world/llms.txt
before writing code against it, and the pages it links to for the parts you use.
```

Agents that edit `torch_world` itself read [`AGENTS.md`](https://github.com/latent-horizon/pytorch-world/blob/main/AGENTS.md) at the root of the repository: the checks to run, the layout, and the conventions a pull request must keep.

## The interfaces {#the-interfaces}

Everything in the library meets at four contracts. An agent that keeps them can swap any part for another.

| part | contract |
|---|---|
| tensors | batch first, time second: pixels `(B, T, C, H, W)`, actions `(B, T, A)`, latents `(B, T, ...)` |
| model | a `WorldModel` with `encode(pixels) -> z`, `predict(z, actions) -> next z`, and `forward(...) -> {"loss": ..., **parts}` ([Model](custom-model.md)) |
| planner | `planner(model, z, goal) -> actions (B, horizon, A)`, using only `model.rollout` and `model.cost` ([Planner](custom-planner.md)) |
| environment | `reset`, `step(action) -> pixels`, `render`, `collect(steps) -> {"pixels", "actions", "states"}`; registered tasks come from `envs.make(id)` and `envs.list_envs()` ([Environment](custom-environment.md)) |

## A complete program {#a-complete-program}

Collect episodes, train, plan toward goal images in closed loop, and score the result. It runs on a laptop CPU in under a minute; pass `device="cuda", precision="bf16"` to `fit` on a GPU.

```python
import torch
from torch.utils.data import DataLoader

from torch_world.datasets import TrajectoryDataset
from torch_world.envs import PointMass, run_policy
from torch_world.evaluation import goal_policy
from torch_world.models import LeWM
from torch_world.nn import CLSEncoder
from torch_world.planning import CEM
from torch_world.utils import fit

env = PointMass(batch_size=64)
episodes = env.collect(8)                    # {"pixels": (64, 8, 3, 32, 32), "actions": (64, 8, 2), "states": ...}
loader = DataLoader(TrajectoryDataset(episodes, window=4), batch_size=16, shuffle=True)

model = LeWM(CLSEncoder(img_size=32, patch_size=8, embed_dim=64), action_dim=env.action_dim, embed_dim=64)
log = fit(model, loader, epochs=1)           # {"loss": [...], "pred": [...], "sigreg": [...]}; leaves eval mode

planner = CEM(horizon=5, action_dim=env.action_dim, num_samples=64, iterations=3, bounds=(-1, 1))
test = PointMass(batch_size=4)
test.reset()
goal = test.sample_goals()
states = run_policy(test, goal_policy(model, planner, test.render(goal)), steps=10)
print(test.success(states[:, -1], goal).float().mean())
```

## Things agents get wrong {#things-agents-get-wrong}

- **Missing time axis.** `encode` takes `(B, T, ...)`. For one frame, add it: `model.encode(obs[:, None])`, and take `[:, 0]` for a goal latent.
- **Writing a training loop.** [`fit`](../api/utils.md) already handles devices, mixed precision, gradient clipping, EMA steps and BatchNorm statistics.
- **Forgetting eval mode.** Plan with a model in `eval()`; `fit` leaves it there, a hand-written loop does not.
- **Importing a simulator at the top of a file.** Optional backends (MuJoCo, ManiSkill, OGBench) are extras; import them inside the function that needs them.
- **Long runs on a laptop.** Move training to a GPU as [Cloud GPUs](cloud-gpus.md) shows, and keep local runs to smoke tests.
