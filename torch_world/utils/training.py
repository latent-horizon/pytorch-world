import itertools
import math
from collections.abc import Callable, Iterable, Iterator

import torch
from torch import Tensor, nn

from torch_world.utils.batchnorm import recompute_batchnorm
from torch_world.utils.monitor import Monitor


def fit(
    model: nn.Module,
    loader: Iterable,
    epochs: int,
    lr: float = 5e-4,
    weight_decay: float = 1e-3,
    inputs: Callable | None = None,
    clip: float | None = None,
    step: Callable[[], None] | None = None,
    monitor: Monitor | None = None,
    device: str | torch.device | None = None,
    precision: str | None = None,
    schedule: str | None = None,
    warmup: int = 0,
) -> dict[str, list[float]]:
    """Train ``model`` with AdamW for ``epochs`` over ``loader``; returns every logged loss, one value per step.

    ``inputs(batch)`` gives the model's positional arguments, ``(batch["pixels"], batch["actions"])`` by default. Every
    output named ``loss`` or ``*_loss`` is logged, and ``monitor``, for example a ``TensorBoardMonitor`` or
    ``RerunMonitor``, receives each of them as a scalar, one call per optimizer step. ``clip`` clips the gradient
    norm, and ``step()`` runs after every optimizer step, for example an EMA target update. At the end, BatchNorm
    statistics are recomputed on 50 batches and the model is put in eval mode, ready to plan with.

    ``device`` moves the model there and every batch with it, so data can stay on the CPU and load in background
    workers. ``precision`` runs the forward pass under autocast, ``"bf16"`` or ``"fp16"`` (with a gradient scaler),
    while the weights and the optimizer stay in fp32. ``schedule="cosine"`` applies optional linear ``warmup``
    followed by cosine decay over ``epochs * len(loader)`` steps.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS, key=str)}, not {precision!r}")
    if schedule not in (None, "cosine"):
        raise ValueError(f"schedule must be None or 'cosine', not {schedule!r}")
    if warmup < 0:
        raise ValueError("warmup must be nonnegative")
    total_steps = len(loader) * epochs if schedule == "cosine" else 0
    if device is not None:
        model.to(device)
    device = torch.device(device) if device is not None else next(model.parameters()).device
    dtype = PRECISIONS[precision]
    unpack = inputs or (lambda batch: (batch["pixels"], batch["actions"]))

    def inputs(batch):
        return _to(unpack(batch), device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype is torch.float16)
    log: dict[str, list[float]] = {}
    steps = 0

    def after_step(optimizer, args, kwargs):
        nonlocal steps
        steps += 1

    opt.register_step_post_hook(after_step)
    if not model.training:
        model.train()
    single_use = isinstance(loader, Iterator)
    calibration = []
    for epoch in range(epochs):
        for batch in loader:
            if single_use and epoch == epochs - 1 and len(calibration) < 50:
                calibration.append(batch)
            if schedule == "cosine" and total_steps:
                current = steps + 1
                factor = (
                    min(current / warmup, 1.0)
                    if warmup and current <= warmup
                    else 0.5 * (1 + math.cos(math.pi * max(0, current - warmup) / max(1, total_steps - warmup)))
                )
                opt.param_groups[0]["lr"] = lr * factor
            with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
                out = model(*inputs(batch))
            opt.zero_grad()
            scaler.scale(out["loss"]).backward()
            if clip is not None:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(params, clip)
            previous = steps
            scaler.step(opt)
            scaler.update()
            if steps == previous:
                continue
            if step is not None:
                step()
            for k, v in out.items():
                if k == "loss" or k.endswith("_loss"):
                    value = v.item()
                    log.setdefault(k.removesuffix("_loss"), []).append(value)
                    if monitor is not None:
                        monitor.scalar(previous, k.removesuffix("_loss"), value)
    if any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()):
        samples = calibration if single_use else itertools.islice(loader, 50)
        recompute_batchnorm(model, samples, lambda batch: model(*inputs(batch)))
    model.eval()
    return log


PRECISIONS = {None: None, "bf16": torch.bfloat16, "fp16": torch.float16}


def _to(value, device: torch.device):
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: _to(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to(v, device) for v in value)
    return value
