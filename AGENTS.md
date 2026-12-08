# AGENTS.md

Instructions for coding agents working in this repository. Humans read [CONTRIBUTING.md](CONTRIBUTING.md); this file says the same in the form an agent needs, plus the conventions that are easy to miss.

`torch_world` (PyPI: `torch-world`) is a library of world models for PyTorch: shared layers, objectives, planners and environments, so a new model is a short file and models are easy to compare. Docs: <https://latent-horizon.github.io/pytorch-world/>, with an index for agents at [`llms.txt`](https://latent-horizon.github.io/pytorch-world/llms.txt).

## Setup and checks

```bash
uv sync --extra test --extra examples --extra action     # core development environment
uvx ruff@0.17.0 format .
uvx ruff@0.17.0 check .
uv run pytest -q -n auto                                 # whole suite
uv run pytest -q tests/test_planning.py                  # one file while iterating
```

- Run all three checks before finishing. CI runs them on Python 3.10 and 3.13; do not use syntax newer than 3.10.
- Line length is 120. Ruff skips `*.md` and `*.ipynb` formatting.
- MuJoCo tests need `MUJOCO_GL=egl` (Linux GPU) or `osmesa` (headless Linux); on macOS leave it unset.
- Optional simulators (`ogbench`, `maniskill`, `metaworld`, `dmcontrol`, `myosuite`, `newton`) live in extras. Their tests skip when the extra is missing; install the extra to run them.
- The docs site: `npm install && npm run docs:dev` (needs Node 20+ and uv).

## Layout

| path | holds |
|---|---|
| `torch_world/models/` | `base.py` (`WorldModel`, `JEPA`, `WorldActionModel`) and one folder per family: `jepa/`, `dino/`, `tdmpc/`, `dreamer/`, `wam/` |
| `torch_world/nn/` | shared layers: encoders, attention, MLPs, predictors |
| `torch_world/losses/`, `masks/` | SIGReg, KoLeo, InfoNCE; block, multi-block and tube masks |
| `torch_world/planning/` | `CEM`, `MPPI`, `GRASP`, hierarchical and receding-horizon planners |
| `torch_world/envs/` | `registry.py` (`EnvSpec`, `make`, `list_envs`), `benchmark.py` (`BenchmarkEnv`), tasks and simulator adapters |
| `torch_world/datasets/` | `TrajectoryDataset`, latent shards, OGBench/OCBench/RoboCasa loaders |
| `torch_world/evaluation/`, `metrics/` | `goal_policy`, `goal_reaching`, `benchmark`; probes and control metrics |
| `torch_world/utils/` | `fit` (the training loop), monitors, EMA |
| `torch_world/hub.py` | `save_pretrained`, `from_pretrained`, `push_to_hub` |
| `torch_world/benchmarks/` | `run_experiment` and paper reproduction pipelines |
| `tests/` | pytest; `tests/models/` and `tests/nn/` mirror the package |
| `examples/` | notebooks with their saved outputs, linked from the docs on GitHub; `examples/cloud/` holds GPU training scripts |
| `experiments/` | one folder per experiment: `run.py`, `aggregate.py`, CSV tables, figures and a short README; written up in `docs/notes/` |
| `docs/` | VitePress site; `docs/api/*.md` are generated from docstrings; `docs/notes/` holds experiment write-ups; `docs/<locale>/` are translations |

## Contracts

Every model, planner and environment meets at these interfaces. Keep them when you add one.

- Tensors are batch-first and time-second: pixels `(B, T, C, H, W)`, actions `(B, T, A)`, latents `(B, T, ...)`.
- A `WorldModel` implements `encode(pixels) -> z`, `predict(z, actions) -> z_next` (teacher forced: `z[:, t]`, `actions[:, t]` predict `z[:, t + 1]` for every `t`) and `forward(...) -> {"loss": scalar, **components}`. It sets `history`. `rollout` and `cost` are inherited.
- A planner is a callable `planner(model, z, goal) -> actions (B, horizon, action_dim)` that uses only `model.rollout` and `model.cost`.
- An environment is a `BenchmarkEnv` registered with `register_env(EnvSpec(...))`; variants use `register_task`. Optional simulator imports stay inside their adapter module so `import torch_world` never needs them.
- `utils.fit` logs every output named `loss` or `*_loss`; name loss components accordingly.
- A model saved with `hub.save_pretrained` is rebuilt from a `{"class", "kwargs"}` spec of public names in `torch_world.models`, `nn` and `losses`; a new public class must be exported to be loadable.

## Adding things

| to add | steps | guide |
|---|---|---|
| a model | file `torch_world/models/<family>/_<name>.py`; docstring with what it predicts, its loss, paper and reference code; export from the family `__init__.py` and `torch_world/models/__init__.py`; tests in `tests/models/` (shapes, finite loss, gradients, a planning call); page in `docs/models/<family>/`, linked from the family index and the sidebar in `docs/.vitepress/config.mts` | [custom-model.md](docs/guides/custom-model.md) |
| a planner | file in `torch_world/planning/`, export it, tests in `tests/test_planning.py` | [custom-planner.md](docs/guides/custom-planner.md) |
| a regularizer | module mapping latents `(..., N, D)` to a scalar in `torch_world/losses/`, export it, add it to `test_regularizers_meet_the_contract` in `tests/test_losses.py`, train it with `RegJEPA(regularizer=...)` | [custom-regularizer.md](docs/guides/custom-regularizer.md) |
| an environment | `BenchmarkEnv` subclass and `EnvSpec`; seeded dynamics and terminal-boundary tests | [benchmark-environments.md](docs/guides/benchmark-environments.md) |
| a dataset | a `Dataset` of dicts with `pixels` and `actions`, or episodes `(N, T, ...)` for `TrajectoryDataset` | [custom-dataset.md](docs/guides/custom-dataset.md) |

## Conventions

- Docstrings become the API reference (rendered by `docs/.vitepress/prepare.py` with griffe, Google style). Public classes and functions need one; describe shapes and units.
- Comments explain only what the code cannot; no commented-out code.
- Reuse `nn`, `losses`, `masks` and `utils.fit` rather than writing new loops or layers.
- Tests are small: tiny encoders (`img_size=16`, `embed_dim=32`, `depth=1`), a fixed `torch.Generator().manual_seed(0)`, CPU by default. GPU-only tests skip with `pytest.mark.skipif(not torch.cuda.is_available(), ...)`.
- Notebooks hold outputs from a real run. Never commit an unexecuted notebook or invented numbers; save measured runs with `run_experiment(output_dir=...)`.
- `CONTRIBUTING.md` and `docs/contributing.md` say the same thing; change both together.
- Translations (`docs/pt`, `es`, `zh`, `ja`) mirror English paths. A new English page needs no translation: the build shows the English text with a note. Keep technical terms (world model, planner, dataset) in English inside translations.
- Pull requests carry one change each, with tests and docs for anything user-facing.

## Running on GPUs

Training scripts take `device` and `precision` in `fit(model, loader, epochs, device="cuda", precision="bf16")`. To run on Modal, follow [`examples/cloud/modal_train.py`](examples/cloud/modal_train.py) and [the cloud GPU guide](docs/guides/cloud-gpus.md). Do not run long training on a laptop CPU; keep local runs to smoke tests.
