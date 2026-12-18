from collections.abc import Callable, Iterable

import torch
from torch import nn


@torch.no_grad()
def recompute_batchnorm(model: nn.Module, inputs: Iterable, forward: Callable):
    """Re-estimate BatchNorm running statistics as exact averages of ``forward(x)`` over ``inputs``.

    Running averages lag behind features that move during training; call this before evaluating in eval mode.
    """
    states = {m: m.training for m in model.modules()}
    if model.training:
        targets = [
            m
            for m in model.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training and m.track_running_stats
        ]
    else:
        model.train()
        allowed = {m for m in model.modules() if m.training}
        for m, state in states.items():
            m.train(state)
        targets = [
            m
            for m in allowed
            if isinstance(m, nn.modules.batchnorm._BatchNorm)
            and m.track_running_stats
            and (not list(m.parameters(recurse=False)) or any(p.requires_grad for p in m.parameters(recurse=False)))
        ]
    momenta = {}
    snapshots = []

    def start_calibration(norm, args):
        if norm.training and norm not in momenta:
            momenta[norm] = norm.momentum
            snapshots.extend((buffer, buffer.clone()) for buffer in norm.buffers(recurse=False))
            norm.reset_running_stats()
            norm.momentum = None

    hooks = [m.register_forward_pre_hook(start_calibration) for m in targets]
    try:
        if hooks:
            for m in targets:
                m.train(True)
            for x in inputs:
                forward(x)
    except BaseException:
        for buffer, original in snapshots:
            buffer.copy_(original)
        raise
    finally:
        for hook in hooks:
            hook.remove()
        for norm, momentum in momenta.items():
            norm.momentum = momentum
        for m, state in states.items():
            m.train(state)
