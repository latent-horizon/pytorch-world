"""Run the OGBench cells of ``run.py``, ``diagnose.py`` and ``search.py`` on Modal A100s.

    modal run --detach experiments/manipulation/modal_ogbench.py                          # train and evaluate
    modal run --detach experiments/manipulation/modal_ogbench.py --tasks scene,puzzle-3x3
    modal run --detach experiments/manipulation/modal_ogbench.py::closed_loop --tasks cube-double
    modal run --detach experiments/manipulation/modal_ogbench.py::reach --tasks cube-single
    modal run --detach experiments/manipulation/modal_ogbench.py::search
    modal volume get torch-world-manipulation runs/cube-single experiments/manipulation/runs/

The OGBench data, the V-JEPA 2.1 checkpoint and the runs live in the ``torch-world-manipulation`` Volume. A cell whose
``model.pt`` is already in ``runs/`` (trained here, or uploaded with ``modal volume put``) is evaluated without
training; ``closed_loop`` evaluates those predictors again, with the current planner, into ``runs-held/``.
"""

import os
import shutil
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
CODE, VOLUME = "/root/manipulation", "/vol"
VJEPA = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
ENV = {"MUJOCO_GL": "egl", "TORCH_HOME": f"{VOLUME}/torch", "PYTHONPATH": "/root", "PYTHONUNBUFFERED": "1"}
ENCODERS = ("pixels", "dinov2", "vjepa21")

app = modal.App("torch-world-manipulation")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libosmesa6", "git", "curl")
    .uv_pip_install("torch>=2.6", "numpy", "ogbench>=1.2.1,<1.3", "mujoco>=3.3", "timm", "einops")
    .env(ENV)
    .add_local_python_source("torch_world")
    .add_local_file(HERE / "run.py", f"{CODE}/run.py")
    .add_local_file(HERE / "diagnose.py", f"{CODE}/diagnose.py")
    .add_local_file(HERE / "search.py", f"{CODE}/search.py")
)
volume = modal.Volume.from_name("torch-world-manipulation", create_if_missing=True)
GPU = {"image": image, "volumes": {VOLUME: volume}, "gpu": "A100", "cpu": 8, "memory": 98304}


def link_volume():
    for path in (f"{VOLUME}/ogbench", f"{VOLUME}/runs", f"{VOLUME}/torch/hub/checkpoints"):
        os.makedirs(path, exist_ok=True)
    os.makedirs(os.path.expanduser("~/.ogbench"), exist_ok=True)
    for target, link in ((f"{VOLUME}/ogbench", "~/.ogbench/data"), (f"{VOLUME}/runs", f"{CODE}/runs")):
        link = os.path.expanduser(link)
        if not os.path.exists(link):
            os.symlink(target, link)


def python(*args):
    subprocess.run(["python", "-u", *args], cwd=CODE, check=True)


@app.function(image=image, volumes={VOLUME: volume}, cpu=4, memory=32768, timeout=2 * 60 * 60)
def prepare(tasks: list[str]):
    link_volume()
    checkpoint = Path(f"{VOLUME}/torch/hub/checkpoints") / Path(VJEPA).name
    if not checkpoint.exists():
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", f"{checkpoint}.part", VJEPA], check=True)
        os.rename(f"{checkpoint}.part", checkpoint)
    python(
        "-c",
        "import sys; from run import TASKS; from torch_world.datasets import load_ogbench; "
        "[load_ogbench(TASKS[t][1], split=s) for t in sys.argv[1:] for s in ('val', 'train')]",
        *tasks,
    )
    python("-c", "from run import build; [build(m, 5) for m in ('pixels', 'dinov2', 'vjepa21')]")
    volume.commit()


@app.function(**GPU, timeout=8 * 60 * 60)
def cell(task: str, method: str, out: str = "runs"):
    link_volume()
    volume.reload()
    source, target = Path(f"{VOLUME}/runs/{task}/{method}/seed0"), Path(f"{VOLUME}/{out}/{task}/{method}/seed0")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("model.pt", "training.json"):
        if source != target and source.joinpath(name).exists() and not target.joinpath(name).exists():
            shutil.copy(source / name, target / name)
    python("run.py", "cell", "--task", task, "--method", method, "--out", f"{VOLUME}/{out}")
    volume.commit()
    return f"{task}/{method}"


@app.function(**GPU, timeout=8 * 60 * 60)
def diagnose(task: str):
    link_volume()
    volume.reload()
    python("diagnose.py", "--tasks", task)
    for name in ("diagnose.json", "diagnose_cost.csv", "diagnose_reach.csv"):
        shutil.move(f"{CODE}/{name}", f"{VOLUME}/{task}-{name}")
    volume.commit()
    return task


@app.function(**GPU, timeout=6 * 60 * 60)
def search():
    link_volume()
    volume.reload()
    python("search.py")
    shutil.move(f"{CODE}/search.csv", f"{VOLUME}/search.csv")
    volume.commit()


def cells(tasks: str, methods: str, out: str):
    return [(task, method, out) for task in tasks.split(",") for method in methods.split(",")]


@app.local_entrypoint()
def main(tasks: str = "cube-single", methods: str = ",".join(ENCODERS)):
    prepare.remote(tasks.split(","))
    for done in cell.starmap(cells(tasks, methods, "runs")):
        print(f"done {done}", flush=True)


@app.local_entrypoint()
def closed_loop(tasks: str = "cube-single", methods: str = ",".join((*ENCODERS, "random"))):
    prepare.remote(tasks.split(","))
    for done in cell.starmap(cells(tasks, methods, "runs-held")):
        print(f"done {done}", flush=True)


@app.local_entrypoint()
def reach(tasks: str = "cube-single"):
    for done in diagnose.map(tasks.split(",")):
        print(f"done {done}", flush=True)
