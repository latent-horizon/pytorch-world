"""Train a world model on a Modal GPU and keep the checkpoint in a Modal Volume.

    pip install modal && modal setup
    modal run examples/cloud/modal_train.py
    modal run examples/cloud/modal_train.py --gpu H100 --epochs 40 --episodes 4096
    modal volume get torch-world-runs lewm-tworooms ./lewm-tworooms

The image installs PyTorch and ships this checkout's ``torch_world``, so local edits run without a release. Load the
checkpoint with ``torch_world.hub.from_pretrained("./lewm-tworooms")``.
"""

import modal

app = modal.App("torch-world-train")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.1", "numpy", "safetensors>=0.4", "huggingface_hub>=0.23")
    .add_local_python_source("torch_world")
)
runs = modal.Volume.from_name("torch-world-runs", create_if_missing=True)


class Stdout:
    def __init__(self, every: int = 50):
        self.every = every

    def scalar(self, step, name, value):
        if step % self.every == 0:
            print(f"step={step} {name}={value:.4f}", flush=True)

    def video(self, step, name, tensor):
        pass

    def close(self):
        pass


@app.function(image=image, gpu="L4", volumes={"/runs": runs}, timeout=4 * 60 * 60)
def train(
    name: str = "lewm-tworooms",
    episodes: int = 1024,
    steps: int = 32,
    epochs: int = 10,
    batch_size: int = 256,
    img_size: int = 64,
    precision: str = "bf16",
    workers: int = 4,
) -> dict:
    import torch
    from torch.utils.data import DataLoader

    from torch_world import hub
    from torch_world.datasets import TrajectoryDataset
    from torch_world.envs import TwoRooms
    from torch_world.utils import fit

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = TwoRooms(batch_size=episodes, size=img_size).collect(steps, generator=torch.Generator().manual_seed(0))
    loader = DataLoader(
        TrajectoryDataset(data, window=4),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    spec = {
        "class": "LeWM",
        "kwargs": {
            "encoder": {"class": "CLSEncoder", "kwargs": {"img_size": img_size, "patch_size": 8, "embed_dim": 192}},
            "action_dim": TwoRooms.action_dim,
        },
    }
    model = hub.build(spec)
    log = fit(model, loader, epochs=epochs, clip=1.0, device="cuda", precision=precision, monitor=Stdout())
    hub.save_pretrained(
        model.cpu(), f"/runs/{name}", spec, gpu=torch.cuda.get_device_name(), final_loss=log["loss"][-1]
    )
    runs.commit()
    return {k: v[-1] for k, v in log.items()}


@app.local_entrypoint()
def main(gpu: str = "L4", name: str = "lewm-tworooms", epochs: int = 10, episodes: int = 1024):
    final = train.with_options(gpu=gpu).remote(name=name, epochs=epochs, episodes=episodes)
    print(f"final {final}")
    print(f"checkpoint: modal volume get torch-world-runs {name} ./{name}")
