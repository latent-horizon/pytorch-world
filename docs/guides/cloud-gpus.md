# Cloud GPUs

<div class="tw-lead">

Train on a rented GPU: Modal for serverless runs billed by the second, or any machine you reach over SSH (RunPod, Lambda, a lab server, a Slurm cluster). The training code is the same everywhere; only how it gets to the GPU changes.

</div>

## The training call {#the-training-call}

[`fit`](../api/utils.md) takes the device and the precision, so the data can stay on the CPU, load in background workers and reach the GPU one batch at a time:

```python
from torch.utils.data import DataLoader
from torch_world.utils import fit

loader = DataLoader(data, batch_size=256, shuffle=True, drop_last=True, num_workers=4, pin_memory=True, persistent_workers=True)
log = fit(model, loader, epochs=10, clip=1.0, device="cuda", precision="bf16")
```

| `precision` | forward pass | use on |
|---|---|---|
| `None` | fp32 | any device; the reference |
| `"bf16"` | autocast to bfloat16 | A100, H100, L4, L40S, A10G and newer: the default on cloud GPUs |
| `"fp16"` | autocast to float16, with a gradient scaler | T4, V100 and other GPUs without bfloat16 |

Weights and optimizer state stay in fp32 either way.

## Modal {#modal}

[Modal](https://modal.com) runs a Python function on a GPU and bills by the second, with nothing to keep running between jobs. [`examples/cloud/modal_train.py`](https://github.com/latent-horizon/pytorch-world/blob/main/examples/cloud/modal_train.py) trains LeWM on `TwoRooms` and saves a checkpoint to a Modal Volume:

```bash
pip install modal && modal setup
modal run examples/cloud/modal_train.py                                   # one L4
modal run examples/cloud/modal_train.py --gpu H100 --epochs 40 --episodes 4096
modal run --detach examples/cloud/modal_train.py --gpu A100-80GB          # keeps running after you disconnect
modal volume get torch-world-runs lewm-tworooms ./lewm-tworooms
```

```python
from torch_world import hub

model = hub.from_pretrained("./lewm-tworooms")
```

The script ships this checkout's `torch_world` into the image with `add_local_python_source`, so a local change runs on the GPU without a release. To train another model, change `spec`: it is the same [`hub` spec](../api/hub.md) that rebuilds the model when it is loaded. Datasets that should not be regenerated on every run belong in a second Volume, mounted read-only next to `/runs`.

## Any machine over SSH {#any-machine-over-ssh}

RunPod, Lambda, Vast and lab servers give you a shell on a GPU machine. Copy the code there, install it with [uv](https://docs.astral.sh/uv/), and run the script under `nohup` so it survives a dropped connection:

```bash
rsync -az --exclude .venv --exclude node_modules ./ gpu-box:pytorch-world/
ssh gpu-box 'cd pytorch-world && uv sync --extra hub && nohup uv run python train.py > train.log 2>&1 &'
ssh gpu-box 'tail -f pytorch-world/train.log'
rsync -az gpu-box:pytorch-world/runs/ ./runs/
```

On Linux, the PyTorch wheel `uv sync` installs from PyPI already includes CUDA. Write checkpoints with [`hub.save_pretrained`](../api/hub.md) under a folder you copy back, or push them with `hub.push_to_hub` before the machine is released.

### Slurm {#slurm}

On a cluster, submit the same command with `sbatch`:

```bash
#!/bin/bash
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --output=runs/%j.log
cd "$SLURM_SUBMIT_DIR"
uv run --extra hub python train.py
```

## Using the GPU well {#using-the-gpu-well}

| check | why |
|---|---|
| `precision="bf16"` | often close to twice the throughput of fp32 on tensor-core GPUs |
| `torch.backends.cuda.matmul.allow_tf32 = True` | faster fp32 matmuls for the parts autocast leaves in fp32 |
| `num_workers`, `pin_memory=True`, `persistent_workers=True` | batches load while the GPU computes, and copy to it asynchronously |
| the largest `batch_size` that fits | a small model on a large GPU is starved by small batches; raise `lr` with it |
| `model = torch.compile(model)` before `fit` | fuses kernels for long runs; the first steps pay for compilation |
| collect episodes once and save them | simulators run on the CPU; reuse the dataset across runs instead of regenerating it |
| the cheapest GPU that fits | a small LeWM saturates an L4; pay for H100s when the model or batch needs the memory |

For more than one GPU, wrap the model in `DistributedDataParallel` or FSDP2 as [Training](training.md#multiple-gpus) shows; on Modal, ask for several with `gpu="H100:4"` and launch the workers with `torchrun`.
