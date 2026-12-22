# LeWM efficiency across libraries

How fast does each PyTorch library train and plan with [LeWM](https://arxiv.org/abs/2603.19312)? Same architecture, GPU and PyTorch for all; the median of 3 rounds is reported.

![Training and planning speed](figures/efficiency.png)

| library | train, clips/s | compiled | own trainer | train memory | 1 plan | 50 plans |
|---|---|---|---|---|---|---|
| **torch-world** 0.3.0 | 235.2 | 301.0 | 234.3 | 12.15 GB | 0.771 s | 35.6 s |
| [le-wm](https://github.com/lucas-maes/le-wm) `8edfeb3` (official) | 218.3 | 288.5 | 218.8 | 13.36 GB | 0.929 s | 46.5 s |
| [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) `21446f1` | 218.6 | 287.7 | 218.8 | 13.36 GB | 0.771 s | 35.7 s |
| [CleanJepa](https://github.com/HappyFox001/CleanJepa) `19b705d` | 234.3 | 296.0 | 236.2 | 12.15 GB | 0.763 s | 35.1 s |
| [lightly](https://github.com/lightly-ai/lightly) `48dbd27` (smaller predictor) | 237.7 | 306.2 | none | 12.08 GB | 0.613 s | 28.1 s |
| [pyjepa](https://pypi.org/project/pyjepa/) 0.3.0 | 195.9 | 287.7 | 194.5 | 12.15 GB | 0.900 s | not supported |

- **Training.** torch-world matches CleanJepa (within 1%) and is 8% faster than le-wm and stable-worldmodel and 20% faster than pyjepa. `torch.compile` speeds torch-world up by 28% and narrows its lead over those three to 4–5%.
- **Memory.** torch-world needs 9% less than le-wm and stable-worldmodel in eager mode. Compiled, all six are within 0.15 GB.
- **Planning.** torch-world, stable-worldmodel and CleanJepa are within 2% of each other. torch-world takes 17% less time than le-wm for one plan and 24% less for 50, and 14% less than pyjepa for one plan. With compiled prediction, CleanJepa is 5% faster than torch-world for one plan.
- **lightly** is 1–2% faster than torch-world in training and takes 20–21% less time to plan, but with a smaller predictor, so its planning time is not like for like.

`results.csv` has every metric with its minimum and maximum over rounds. For the times and throughputs, the rounds of a library differ by about 1% or less, so gaps under 2% are best read as ties.

## Setup

| | |
|---|---|
| model | paper configuration: 224 px, ViT-tiny/14, 192-d latent, history 3, 6-layer predictor with 16 heads of 64, MLP 2048, dropout 0.1, SIGReg with 1024 projections and 17 knots |
| training | 128 clips of 4 frames, bf16 autocast, gradient clipping at 1, `torch.optim.AdamW`; 5 warm-up and 20 timed steps |
| own trainer | `utils.fit`, `spt.Module` with Lightning (le-wm, stable-worldmodel), `LeWMTrainer` (pyjepa); for CleanJepa, the loop of its `train_wm.py` recipe rebuilt from its own helpers (fused AdamW, TF32) |
| planning | each library's CEM: horizon 5, 300 samples, 30 elites, 30 iterations, 1 context frame, fp32, encoding included |
| compiled | `torch.compile` on the loss, and on the predictor for planning; CleanJepa uses its own `compile_rollout` |
| hardware | one NVIDIA GB10 with no other GPU process, PyTorch 2.14.1+cu130 |
| protocol | a fresh process per library and round, in shuffled order; a cell is rejected if another process is on the GPU when it starts or ends |

Every library does 41.8–42.0 GFLOP per training clip (`gflops_per_clip`).

## Limits

- Inputs are random tensors already on the GPU: data loading and planning success are not measured.
- lightly's predictor ties the head size to its width, so it has 7.1M parameters instead of 10.8M. It ships no trainer and no planner; the CEM here is adapted from its tutorial.
- le-wm's planning cost only accepts one environment at a time, so its 50 plans run in sequence. stable-worldmodel's shipped configuration also plans one at a time (`batch_size: 1`); it is measured here with all 50 in one batch.
- pyjepa's CEM shares one action distribution across the batch, so it cannot plan for several environments. Its encoder averages patch tokens instead of reading a CLS token.
- One GPU model was tested. The causes of the gaps were not profiled.

## Reproduce

```bash
cd experiments/efficiency
git clone https://github.com/lucas-maes/le-wm repos/le-wm && git -C repos/le-wm checkout 8edfeb3
git clone https://github.com/galilai-group/stable-worldmodel repos/stable-worldmodel && git -C repos/stable-worldmodel checkout 21446f1
git clone https://github.com/HappyFox001/CleanJepa repos/CleanJepa && git -C repos/CleanJepa checkout 19b705d
git clone https://github.com/lightly-ai/lightly repos/lightly && git -C repos/lightly checkout 48dbd27
uv venv --python 3.12 .venv
uv pip install -p .venv --extra-index-url https://download.pytorch.org/whl/cu130 "torch==2.14.1+cu130" torchvision \
    -e ../.. -e "repos/stable-worldmodel[train]" -e "repos/lightly[timm]" -e repos/CleanJepa pyjepa==0.3.0 matplotlib
.venv/bin/python run.py grid        # 18 cells, about 80 minutes on a GB10; resumes
.venv/bin/python aggregate.py       # results.csv and figures/efficiency.png
```

To add a library, write an adapter in `adapters.py` and add it to `LIBRARIES`.
