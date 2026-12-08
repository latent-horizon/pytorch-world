# Mini-golf

Can a JEPA world model trained on random shots hole out on the 13 [mini-golf holes](../../docs/environments/index.md#mini-golf)? Written up in [the note](../../docs/notes/minigolf.md).

| | |
|---|---|
| holes | the 13 built-in holes, easy (4 shots), medium (6) and hard (8), played from the tee |
| data | 8,192 sequences of 9 uniformly random shots from random resting positions, 64 × 64 pixels, per hole |
| models | `RegJEPA` (ViT encoder, 128-d latent, history 3) with SIGReg or Slow SVReg, 5 epochs, 3 seeds |
| planner | CEM, 2 shots ahead, 512 samples, 64 elites, 8 iterations, replanned after every shot |
| baselines | random shots; the same CEM with the true simulator, scoring straight-line distance (`sim_line`), path length around rails and water (`sim_path`) or the SIGReg model's latent distance to the goal image (`sim_latent`) |
| trials | 32 per hole and seed |

```bash
python run.py grid --workers 4          # every cell; resumes
python aggregate.py                     # results.csv, seeds.csv, tiers.csv, figures/holes.png
python replay.py                        # figures/play_<hole>_<method>.webp and .gif: the game, the model's view and the shot
python replay.py --basins               # basins.csv: how far the bottom of each model's cost map lies from the cup
python easy.py                          # easy.csv: the trained models on the easy holes under planner and budget changes
python easy.py --holes posts island pinball dogleg sand maze zigzag spiral bunkers --variants "as run" "horizon 1" --out horizon.csv
python easy.py --holes all --variants "discount 0.5" ensemble "ensemble, pessimistic" "ensemble, horizon 1" --out fixes.csv
python run.py grid --smoke              # a tiny run that checks the pipeline
```

`results.csv` has one row per (hole, method): the share of trials holed with a 95% Wilson interval, the mean shots of holed trials, the closest approach to the cup as a share of the tee's path distance, and for the models the position R² of a linear probe on the model's prediction of the frame after a shot. `seeds.csv` has the same per seed, and `tiers.csv` the success rate per tier and over all holes with every trial pooled. `runs/`, with each cell's `metrics.json` and weights, stays out of the repository.
