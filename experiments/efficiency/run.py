import argparse
import contextlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from adapters import ACTION_DIM, CLIP, FRAMES, IMG, LIBRARIES, LR, WEIGHT_DECAY
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).parent
PACKAGES = ("torch", "torch-world", "stable-worldmodel", "stable-pretraining", "lightly", "cleanjepa", "pyjepa")
PLAN_REPEATS = {1: 10, 50: 2}


class TimedLoader:
    def __init__(self, batch, warmup, steps):
        self.batch, self.warmup, self.steps = batch, warmup, steps
        self.marks = {}

    def __len__(self):
        return self.warmup + self.steps + 1

    def __iter__(self):
        for i in range(len(self)):
            if i in (self.warmup, self.warmup + self.steps) and i not in self.marks:
                torch.cuda.synchronize()
                self.marks[i] = time.perf_counter()
            yield dict(self.batch)

    @property
    def seconds_per_step(self):
        return (self.marks[self.warmup + self.steps] - self.marks[self.warmup]) / self.steps


def other_gpu_processes():
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    pids = subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()
    return [int(pid) for pid in pids if int(pid) != os.getpid()]


def timed(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    return {
        "seconds": statistics.median(seconds),
        "all_seconds": seconds,
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def train_step(adapter, loss, pixels, actions):
    params = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = loss(pixels, actions)
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        optimizer.step()

    return step


def count_gflops(adapter, pixels, actions, clips=8):
    with FlopCounterMode(display=False) as counter:
        adapter.loss(pixels[:clips], actions[:clips]).backward()
    adapter.zero_grad()
    return counter.get_total_flops() / clips / 1e9


def planning(adapter):
    results = {}
    for envs, repeats in PLAN_REPEATS.items():
        if envs > 1 and not adapter.batched_planning:
            continue
        frames = torch.randn(2, envs, 1, 3, IMG, IMG, device="cuda")
        plan = adapter.planner(envs)
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            results[str(envs)] = timed(lambda plan=plan, frames=frames: plan(frames[0], frames[1]), 1, repeats)
    return results


def cell(args):
    if other_gpu_processes() and not args.allow_shared_gpu:
        sys.exit("another process is using the GPU")
    torch.manual_seed(args.round)
    adapter = LIBRARIES[args.lib]().cuda()
    pixels = torch.randn(args.batch, FRAMES, 3, IMG, IMG, device="cuda")
    actions = torch.randn(args.batch, FRAMES, ACTION_DIM, device="cuda")
    result = {
        "lib": args.lib,
        "round": args.round,
        "batch": args.batch,
        "gpu": torch.cuda.get_device_name(),
        "versions": {p: version(p) for p in PACKAGES},
        "matmul_precision": torch.get_float32_matmul_precision(),
        "load_average": os.getloadavg()[0],
        "params_m": sum(p.numel() for p in adapter.parameters() if p.requires_grad) / 1e6,
        "gflops_per_clip": count_gflops(adapter, pixels, actions),
    }
    adapter.train()
    result["train"] = timed(train_step(adapter, adapter.loss, pixels, actions), args.warmup, args.steps)
    adapter.eval()
    result["plan"] = planning(adapter)
    adapter.train()
    compiled = torch.compile(adapter.loss)
    result["train_compiled"] = timed(train_step(adapter, compiled, pixels, actions), args.warmup, args.steps)
    adapter.eval()
    adapter.compile_predict()
    result["plan_compiled"] = planning(adapter)
    if adapter.fit is not None:
        adapter = LIBRARIES[args.lib]().cuda()
        loader = TimedLoader({"pixels": pixels, "actions": actions, "action": actions}, args.warmup, args.steps)
        adapter.fit(loader)
        result["fit"] = {"seconds": loader.seconds_per_step}
    if other_gpu_processes() and not args.allow_shared_gpu:
        sys.exit("another process used the GPU during the measurement")
    path = args.out / f"{args.lib}-{args.round}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))


def grid(args):
    for r in args.rounds:
        libs = list(LIBRARIES)
        random.Random(r).shuffle(libs)
        for lib in libs:
            if (args.out / f"{lib}-{r}.json").exists():
                continue
            start = time.perf_counter()
            command = [sys.executable, __file__, "cell", "--lib", lib, "--round", str(r), "--out", str(args.out)]
            command += ["--batch", str(args.batch), "--warmup", str(args.warmup), "--steps", str(args.steps)]
            code = subprocess.run(command, check=False).returncode
            print(f"round={r} lib={lib} exit={code} minutes={(time.perf_counter() - start) / 60:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("cell", "grid"))
    parser.add_argument("--lib", choices=LIBRARIES)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--rounds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    {"cell": cell, "grid": grid}[args.command](args)


if __name__ == "__main__":
    main()
