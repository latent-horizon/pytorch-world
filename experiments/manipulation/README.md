# Robot manipulation

What does a world model trained on robot manipulation data get right, and does it plan? Written up in [the note](../../docs/notes/manipulation.md).

| | |
|---|---|
| tasks | OGBench `visual-cube-single`, `visual-cube-double`, `visual-scene`, `visual-puzzle-3x3` (UR5e, play data); RoboCasa `OpenDrawer` (mobile Franka, 102 human demonstrations); RoboDojo `stack_bowls`, `push_T`, `fold_clothes` (two ARX X5 arms, 100 demonstrations each) |
| observations | one camera at 64 × 64; proprioception only for `dinowm-proprio` in `compare.py` |
| models | the same `RoboJEPA` predictor (256-d, depth 6) on chunks of five actions, over one of three frozen encoders with an 8 × 8 grid: raw 8 × 8 pixel patches, DINOv2 ViT-S/14 at 112 px, V-JEPA 2.1 ViT-B/16 at 128 px; 10,000 updates of 64 windows, one seed |
| held out | OGBench's validation episodes; the last ten demonstrations of RoboCasa and RoboDojo; 1,024 windows of five frames per task |
| planner | CEM over five chunks, one action held per chunk, std 0.5, 512 samples, 64 elites, 20 iterations, two chunks run before replanning. The first planner (25 independent actions, std 1, 128 samples, 16 elites, 5 iterations) produced the success column of `results.csv` |
| closed loop | goals from the data: a held-out cube frame and the frame 25, 50 or 100 steps later, twice as many steps, every cube within 4 cm (`diagnose.py`); OGBench's five evaluation goals × 8 episodes; RoboCasa's ten held-out kitchens toward their final frames, judged by RoboCasa's success check; RoboDojo scores in its own Isaac Sim client, so it has none |
| baselines | random actions; on RoboCasa, replaying the demonstration |
| OGBench's own goals | `oracle.py` solves them with OGBench's scripted cube oracle and measures the RoboJEPA goal cost along its path. `compare.py` trains `DINOWM` over DINOv2 with and without the 14 robot joint positions, and `LeWAM` with its own encoder and flow-matching policy, then tests them and the DINOv2 RoboJEPA on goals from the data, on OGBench's goals with the oracle's frames as subgoals, and on OGBench's goals as given, 20 episodes each |

```bash
python run.py prepare                   # cache the RoboDojo episodes (needs XPOLICYLAB set to an XPolicyLab checkout)
python run.py grid --workers 2          # every cell; resumes
python aggregate.py                     # results.csv, figures/held_out.png
python replay.py                        # figures/play_<task>_pixels.webp and .gif, demo_robodojo
python diagnose.py                      # diagnose_cost.csv, diagnose_reach.csv: goal cost and goals from the data
python search.py                        # search.csv: predicted against reached cost of planned actions
python oracle.py                        # oracle_cost.csv: oracle steps and goal cost on OGBench's own cube goals
python compare.py train --task cube-single --method dinowm-proprio    # also dinowm, lewam; cube-double
python compare.py evaluate --task cube-single --method lewam          # also robojepa, dinowm, dinowm-proprio
python compare.py aggregate             # compare.csv and figures/success.png
python run.py grid --smoke              # a tiny run that checks the pipeline
modal run --detach modal_ogbench.py     # the OGBench cells on Modal A100s; see its docstring
```

`closed_loop.csv` holds the benchmark success rates with the final planner, evaluated with the trained predictors of `runs/`.

RoboCasa runs in its own environment, so run its grid and replay with that environment's Python: `run.py grid --tasks open-drawer`, `replay.py --tasks open-drawer`.

`results.csv` has one row per (task, method). For the models it holds, on held-out windows, the prediction skill over copying the first frame forward, how much the prediction worsens with another window's actions, and how often and how highly the model ranks the true action sequence among 64; each with a 95% bootstrap interval. For closed loops it holds the success rate with a 95% Wilson interval. `runs/`, with each cell's `metrics.json` and weights, stays out of the repository.
