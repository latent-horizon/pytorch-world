from functools import partial

import torch

from torch_world.evaluation import goal_policy
from torch_world.models import DreamerV3, LeWAM
from torch_world.planning import CEM

GOAL_HORIZON = 10


def visual_input(pixels):
    mean = pixels.new_tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
    std = pixels.new_tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]
    return (pixels.float() / 255 - mean) / std


def check_features(features):
    spread = features.std(0, correction=0).mean().item()
    if not 1e-3 < spread < float("inf"):
        raise RuntimeError(f"LeWAM feature collapse: mean latent std={spread}")
    return spread


def conditioned(pixels, goal):
    return torch.cat([pixels, goal[:, None].expand_as(pixels)], 2).float() / 255


def train_actor(model, data, batches):
    optimizer = torch.optim.Adam(model.param_groups())
    for indices in batches:
        pixels, actions, goal = data.batch(indices)
        rewards, terminated = data.outcomes(indices)
        loss = actor_update(model, optimizer, conditioned(pixels, goal), actions, rewards, terminated)
    return loss


def actor_update(model, optimizer, pixels, actions, rewards, terminated):
    loss = model(pixels, actions, rewards, terminated)["loss"]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norms = model.clip_grad_norm()
    if not torch.isfinite(torch.stack([loss, *norms])).all():
        raise RuntimeError("Nonfinite DreamerV3 update")
    optimizer.step()
    model.update_target()
    return loss.item()


class Controller:
    def __init__(
        self,
        model,
        action_dim,
        goal_steps=GOAL_HORIZON,
        *,
        planner=None,
        cem_horizon=2,
        cem_samples=32,
        cem_elites=6,
        cem_iterations=3,
        cem_objective="final",
    ):
        self.goal_steps = goal_steps
        self.model = model
        self.action_dim = action_dim
        self.planner = planner
        self.cem_horizon = cem_horizon
        self.cem_samples = cem_samples
        self.cem_elites = cem_elites
        self.cem_iterations = cem_iterations
        self.cem_objective = cem_objective

    def episode(self, goal, seed):
        model = self.model
        if isinstance(model, DreamerV3):
            state = model.initial(len(goal))
            action = state.new_zeros(len(goal), model.action_dim)

            def act(pixels):
                nonlocal state, action
                observation = conditioned(pixels[:, None], goal)[:, 0]
                state = model.step(state, action, observation)
                action = model.act(state)
                return action[:, None]

            return act

        generator = torch.Generator(device=goal.device).manual_seed(seed)
        if isinstance(model, LeWAM):
            target = model.encode(visual_input(goal[:, None]))[:, 0]
            previous = None
            remaining = self.goal_steps

            def sample(pixels):
                nonlocal previous, remaining
                current = model.encode(visual_input(pixels[:, None]))
                pad = torch.zeros(len(goal), 2, device=goal.device, dtype=torch.bool)
                pad[:, 0] = previous is None
                history = torch.cat([torch.zeros_like(current) if previous is None else previous, current], 1)
                previous = current
                steps = current.new_full((len(goal),), remaining)
                if self.planner is None:
                    actions = model.sample_actions(
                        history, target, history_pad=pad, remaining=steps / GOAL_HORIZON, generator=generator
                    )
                else:
                    actions = self.planner(
                        model, history, target, history_pad=pad, steps_to_goal=steps, generator=generator
                    )
                remaining = max(1, remaining - 1)
                return actions[:, : model.frameskip]

            return sample

        planner = CEM(
            horizon=self.cem_horizon,
            action_dim=self.action_dim,
            num_samples=self.cem_samples,
            num_elites=self.cem_elites,
            iterations=self.cem_iterations,
            bounds=(-1, 1),
            objective=self.cem_objective,
            keep_mean=True,
        )
        step = goal_policy(model, partial(planner, generator=generator), goal, context=3)
        return lambda pixels: step(pixels)[:, None]
