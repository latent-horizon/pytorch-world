"""Animate trained models playing holes, for the note: one GIF per (hole, method), first seed, first trial.

    python replay.py --holes straight spiral --methods sigreg

The model plans each shot exactly as in ``run.py``; the GIF then replays the shots it chose with the ball rolling,
and holds on the ball at rest after each one. Writes ``figures/play_<hole>_<method>.gif``.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from run import HOLES, MODELS, PLANNER, build, make

from torch_world import evaluation
from torch_world.planning import CEM

ROOT = Path(__file__).parent


def frames_of(env, start, shots, size=192):
    """Frames ``(N, 3, size, size)`` of the ball rolling through ``shots`` from ``start``, pausing after each."""
    state, out = start.clone(), [env.render_frame(start)[0]]
    for shot in shots:
        end, path = env.simulate(state, shot[None], path=True)
        for xy in path[::4, 0]:
            out.append(env.render_frame(torch.cat([xy, state[0, 2:]])[None])[0])
        out += [env.render_frame(end)[0]] * 10
        state = end
        if end[0, 2] > 0.5:
            break
    return out


def save_gif(frames, path):
    images = [Image.fromarray((f.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=40, loop=0)


def replay(hole, method, runs, device):
    model = build(method)
    model.load_state_dict(torch.load(runs / hole / method / "seed0" / "model.pt", map_location="cpu"))
    model.to(device).eval()
    torch.manual_seed(0)
    env = make(hole, 1, device)
    env.render_size = 192
    cem = CEM(action_dim=2, bounds=(-1, 1), objective="path", **PLANNER)
    policy = evaluation.goal_policy(model, cem, env.render(env.goal), context=model.history)
    start = env.state.clone()
    result = evaluation.goal_reaching(env, {"p": policy}, start, env.goal, steps=env.max_episode_steps)
    holed = bool(result.reached["p"][0, 1:].any())
    save_gif(frames_of(env, start, result.actions["p"][0].to(device)), ROOT / "figures" / f"play_{hole}_{method}.gif")
    return holed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--holes", nargs="+", choices=HOLES, default=["straight", "spiral"])
    parser.add_argument("--methods", nargs="+", choices=list(MODELS), default=["sigreg"])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (ROOT / "figures").mkdir(exist_ok=True)
    for hole in args.holes:
        for method in args.methods:
            print(hole, method, "holed" if replay(hole, method, args.runs, device) else "missed", flush=True)


if __name__ == "__main__":
    main()
