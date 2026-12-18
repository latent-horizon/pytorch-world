import argparse
from pathlib import Path

import torch

from experiments.manipulation.control import Controller, actor_update
from experiments.manipulation.run import cases, rollout, save, verify_pairs
from experiments.manipulation.tasks import REACH, environment, frame, reset
from torch_world.models import DreamerV3

POLICY = "dreamerv3_online"


class OnlineController(Controller):
    def episode(self, goal, seed):
        torch.manual_seed(seed)
        state = self.model.initial(1)
        action = state.new_zeros(1, self.action_dim)

        def act(pixels):
            nonlocal state, action
            state = self.model.step(state, action, pixels.float() / 255)
            action = self.model.act(state, sample=True)
            return action[:, None]

        return act


@torch.no_grad()
def collect(env, controller, seed, device):
    pixels = [reset(env, seed)]
    act = controller.episode(None, seed)
    actions, rewards, terminated = [], [], []
    while True:
        action = act(pixels[-1][None].to(device))[:, 0].cpu()
        pixels.append(frame(env.step(action)))
        actions.append(action)
        rewards.append(env.transition.reward.clone())
        terminated.append(env.transition.terminated.clone())
        if env.transition.done.item():
            return torch.stack(pixels), torch.cat(actions), torch.cat(rewards), torch.cat(terminated)


def replay_batch(replay, generator, length=64, batch_size=4):
    windows = []
    for index in torch.randint(len(replay), (batch_size,), generator=generator):
        pixels, actions, rewards, terminated = replay[index]
        start = torch.randint(len(actions) - length + 1, (), generator=generator).item()
        end = start + length
        windows.append((pixels[start : end + 1], actions[start:end], rewards[start:end], terminated[start:end]))
    frames, actions, rewards, terminated = map(torch.stack, zip(*windows, strict=True))
    return frames.float() / 255, actions, rewards, terminated


def run(device="cpu", episodes=100, updates_per_episode=10, starts=100):
    if not 0 < episodes <= 10000 or min(starts, updates_per_episode) < 1:
        raise ValueError("Expected positive counts with training seeds below 10000")
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    with environment(REACH) as env:
        model = DreamerV3(
            env.action_dim,
            cnn_depth=8,
            deter_dim=128,
            stoch=16,
            classes=16,
            hidden_dim=128,
            actor_grad="reinforce",
            replay_coef=0.3,
            sample=True,
        ).to(device)
        optimizer = torch.optim.Adam(model.param_groups())
        controller = OnlineController(model, env.action_dim)
        replay = []
        for seed in range(episodes):
            model.eval()
            replay.append(collect(env, controller, seed, device))
            model.train()
            for _ in range(updates_per_episode):
                batch = replay_batch(replay, generator)
                loss = actor_update(model, optimizer, *(x.to(device) for x in batch))
            if (seed + 1) % 10 == 0:
                print(f"episode={seed + 1} loss={loss:.5f} return={replay[-1][2].sum().item()}", flush=True)
        model.eval()
        rows = []
        for seed, demo in cases(env, starts, 10000):
            result = rollout(env, seed, demo, controller, device)
            rows.append(dict(task=REACH, seed=seed, goal_id="", reference_steps=len(demo[1]), policy=POLICY, **result))
        verify_pairs(rows, [POLICY], [row["seed"] for row in rows])
        return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(run(args.device), args.output, [POLICY])
