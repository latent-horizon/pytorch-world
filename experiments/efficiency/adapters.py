import importlib.util
import sys
import tempfile
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

REPOS = Path(__file__).parent / "repos"
IMG, PATCH, DIM, DEPTH, HEADS = 224, 14, 192, 12, 3
HISTORY, FRAMES, ACTION_DIM, ENV_ACTION_DIM, FRAMESKIP = 3, 4, 10, 2, 5
PRED_DEPTH, PRED_HEADS, PRED_HEAD_DIM, HIDDEN, DROPOUT = 6, 16, 64, 2048, 0.1
LAMBDA, LR, WEIGHT_DECAY, CLIP = 0.09, 5e-5, 1e-3, 1.0
HORIZON, SAMPLES, ELITES, ITERATIONS = 5, 300, 30, 30


def load_script(path):
    spec = importlib.util.spec_from_file_location(f"script_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Adapter(nn.Module):
    batched_planning = True

    def compile_predict(self):
        self.model.predict = torch.compile(self.model.predict)


class TorchWorld(Adapter):
    def __init__(self):
        super().__init__()
        from torch_world.models import LeWM
        from torch_world.nn import CLSEncoder

        encoder = CLSEncoder(IMG, PATCH, embed_dim=DIM, depth=DEPTH, num_heads=HEADS)
        self.model = LeWM(encoder, ACTION_DIM, embed_dim=DIM, history=HISTORY, lamb=LAMBDA)

    def loss(self, pixels, actions):
        return self.model(pixels, actions)["loss"]

    def planner(self, batch):
        from torch_world.planning import CEM

        cem = CEM(HORIZON, ACTION_DIM, num_samples=SAMPLES, num_elites=ELITES, iterations=ITERATIONS)

        @torch.no_grad()
        def plan(pixels, goal):
            return cem(self.model, self.model.encode(pixels), self.model.encode(goal)[:, 0])

        return plan

    def fit(self, loader):
        from torch_world.utils import fit

        fit(self.model, loader, 1, LR, WEIGHT_DECAY, clip=CLIP, device="cuda", precision="bf16")


class StableWorldModel(Adapter):
    solver_batch = None

    def __init__(self):
        super().__init__()
        from stable_worldmodel.wm.lewm import LeWM, module
        from stable_worldmodel.wm.loss import SIGReg

        self.model = LeWM(**reference_parts(module, module.Predictor))
        self.sigreg = SIGReg(knots=17, num_proj=1024)

    def loss(self, pixels, actions):
        out = self.model.encode({"pixels": pixels, "action": actions})
        emb, act_emb = out["emb"], out["act_emb"]
        pred = self.model.predict(emb[:, :HISTORY], act_emb[:, :HISTORY])
        return (pred - emb[:, 1:]).pow(2).mean() + LAMBDA * self.sigreg(emb.transpose(0, 1))

    def cost(self):
        from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator

        return ShootingCostEvaluator(self.model, GoalMSE())

    def planner(self, batch):
        import numpy as np
        from gymnasium.spaces import Box
        from stable_worldmodel.planning.solver import CEMSolver

        solver = CEMSolver(
            self.cost(),
            batch_size=self.solver_batch or batch,
            num_samples=SAMPLES,
            topk=ELITES,
            n_steps=ITERATIONS,
            device="cuda",
        )

        def plan(pixels, goal):
            envs = len(pixels)
            solver.configure(
                action_space=Box(-np.inf, np.inf, (envs, ENV_ACTION_DIM)),
                n_envs=envs,
                config=SimpleNamespace(horizon=HORIZON, action_block=FRAMESKIP),
            )
            action = pixels.new_zeros(envs, 1, ACTION_DIM)
            return solver.solve({"pixels": pixels, "goal": goal, "action": action})["actions"]

        return plan

    def training_script(self):
        return load_script(REPOS / "stable-worldmodel/scripts/train/lewm.py")

    def fit(self, loader):
        import lightning as pl
        import stable_pretraining as spt

        cfg = SimpleNamespace(
            history_size=HISTORY,
            num_preds=1,
            wm=SimpleNamespace(history_size=HISTORY, num_preds=1),
            loss=SimpleNamespace(sigreg=SimpleNamespace(weight=LAMBDA)),
        )
        optimizer = {
            "modules": "model",
            "optimizer": {"type": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY},
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR", "warmup_steps": 1, "max_steps": len(loader)},
            "interval": "epoch",
        }
        module = spt.Module(
            model=self.model,
            sigreg=self.sigreg,
            forward=partial(self.training_script().lejepa_forward, cfg=cfg),
            optim={"model_opt": optimizer},
        )
        trainer = pl.Trainer(
            max_epochs=1,
            devices=1,
            accelerator="gpu",
            precision="bf16-mixed",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
        )
        trainer.gradient_clip_val_, trainer.gradient_clip_algorithm_ = CLIP, "norm"
        trainer.fit(module, train_dataloaders=loader)


class OfficialLeWM(StableWorldModel):
    solver_batch = 1

    def __init__(self):
        Adapter.__init__(self)
        sys.path.insert(0, str(REPOS / "le-wm"))
        import module
        from jepa import JEPA

        self.model = JEPA(**reference_parts(module, module.ARPredictor))
        self.sigreg = module.SIGReg(knots=17, num_proj=1024)

    def cost(self):
        return self.model

    def training_script(self):
        return load_script(REPOS / "le-wm/train.py")


class Lightly(Adapter):
    def __init__(self):
        super().__init__()
        from lightly.loss import LeWMLoss
        from lightly.models.modules import ActionEncoder, LatentDynamicsPredictor, LeWMProjectionHead
        from timm.models.vision_transformer import VisionTransformer

        self.backbone = VisionTransformer(IMG, PATCH, embed_dim=DIM, depth=DEPTH, num_heads=HEADS, num_classes=0)
        self.projection_head = LeWMProjectionHead(DIM, HIDDEN, DIM)
        self.action_encoder = ActionEncoder(action_dim=ACTION_DIM, output_dim=DIM)
        self.predictor = LatentDynamicsPredictor(
            num_frames=HISTORY,
            input_dim=DIM,
            hidden_dim=DIM,
            depth=PRED_DEPTH,
            num_heads=PRED_HEADS,
            mlp_ratio=HIDDEN / DIM,
            dropout=DROPOUT,
        )
        self.criterion = LeWMLoss(lambda_param=LAMBDA)

    def encode(self, pixels):
        return self.projection_head(self.backbone(pixels.flatten(0, 1))).unflatten(0, pixels.shape[:2])

    def loss(self, pixels, actions):
        emb = self.encode(pixels)
        pred = self.predictor(emb[:, :-1], action_emb=self.action_encoder(actions[:, :-1]))
        return self.criterion(predicted=pred, target=emb[:, 1:], embeddings=emb)

    def planner(self, batch):
        @torch.no_grad()
        def plan(pixels, goal):
            context, target = self.encode(pixels), self.encode(goal)
            envs = len(context)
            mean = context.new_zeros(envs, HORIZON, ACTION_DIM)
            std = torch.ones_like(mean)
            context = context.repeat_interleave(SAMPLES, dim=0)
            for _ in range(ITERATIONS):
                noise = torch.randn(envs, SAMPLES, HORIZON, ACTION_DIM, device=mean.device)
                candidates = mean[:, None] + std[:, None] * noise
                action_emb = self.action_encoder(candidates.flatten(0, 1))
                predicted = self.predictor.rollout(context, action_emb=action_emb, steps=HORIZON)
                cost = (predicted[:, -1].view(envs, SAMPLES, DIM) - target).square().mean(-1)
                elites = cost.topk(ELITES, dim=1, largest=False).indices
                elites = torch.take_along_dim(candidates, elites[:, :, None, None], dim=1)
                mean, std = elites.mean(1), elites.std(1)
            return mean

        return plan

    def compile_predict(self):
        self.predictor.forward = torch.compile(self.predictor.forward)

    fit = None


class CleanJepa(Adapter):
    def __init__(self):
        super().__init__()
        from cleanjepa import JEPAWorldModel, SIGReg
        from cleanjepa.models.vit import ViTEncoder

        encoder = ViTEncoder(IMG, PATCH, embed_dim=DIM, depth=DEPTH, heads=HEADS)
        self.model = JEPAWorldModel(encoder, ACTION_DIM, embed_dim=DIM, history_size=HISTORY)
        self.sigreg = SIGReg()
        self.compiled = False

    def loss(self, pixels, actions):
        emb = self.model.encode_pixels(pixels)
        pred = self.model.predict(emb[:, :HISTORY], self.model.encode_actions(actions)[:, :HISTORY])
        return (pred.float() - emb[:, 1:].float()).pow(2).mean() + LAMBDA * self.sigreg(emb)

    def planner(self, batch):
        from cleanjepa.planners.cem import CEMSolver

        solver = CEMSolver(self.model, HORIZON, SAMPLES, ELITES, ITERATIONS, compile_rollout=self.compiled)
        return partial(solver.plan, action_dim=ACTION_DIM)

    def compile_predict(self):
        self.compiled = True

    def fit(self, loader):
        from cleanjepa import enable_fast_math, make_adamw

        enable_fast_math()
        params = list(self.model.parameters())
        optimizer = make_adamw(params, lr=LR, weight_decay=WEIGHT_DECAY)
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = self.loss(batch["pixels"], batch["action"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, CLIP)
            optimizer.step()


class PyJepa(Adapter):
    batched_planning = False

    def __init__(self):
        super().__init__()
        from pyjepa.losses.sigreg import SIGReg
        from pyjepa.models.action_encoder import ActionEmbedder, MLPProjector
        from pyjepa.models.lewm import ARPredictor, LeWM
        from pyjepa.models.vit import vit_tiny

        def head():
            return MLPProjector(DIM, HIDDEN, DIM, norm_fn=nn.BatchNorm1d)

        self.model = LeWM(
            vit_tiny(patch_size=PATCH, img_size=IMG),
            ARPredictor(**predictor_kwargs()),
            ActionEmbedder(ACTION_DIM, emb_dim=DIM),
            projector=head(),
            pred_proj=head(),
            history_size=HISTORY,
        )
        self.sigreg = SIGReg()

    loss = StableWorldModel.loss

    def planner(self, batch):
        from pyjepa.planning.cem import CEMConfig, CEMPlanner

        cem = CEMPlanner(
            CEMConfig(
                horizon=HORIZON,
                num_samples=SAMPLES,
                num_elites=ELITES,
                num_iters=ITERATIONS,
                action_dim=ACTION_DIM,
                action_min=-float("inf"),
                action_max=float("inf"),
            )
        )
        return lambda pixels, goal: cem(self.model, {"pixels": pixels, "goal": goal})

    def fit(self, loader):
        from pyjepa.training.base import TrainConfig
        from pyjepa.training.lewm import LeWMConfig, LeWMTrainer

        with tempfile.TemporaryDirectory() as out:
            train = TrainConfig(output_dir=out, device="cuda", epochs=1, amp_dtype="bf16", grad_clip=CLIP, resume=False)
            lewm = LeWMConfig(lr=LR, weight_decay=WEIGHT_DECAY, warmup_epochs=0, sigreg_weight=LAMBDA)
            LeWMTrainer(self.model, train, lewm, iterations_per_epoch=len(loader)).fit(loader)


def predictor_kwargs():
    return {
        "num_frames": HISTORY,
        "input_dim": DIM,
        "hidden_dim": DIM,
        "output_dim": DIM,
        "depth": PRED_DEPTH,
        "heads": PRED_HEADS,
        "mlp_dim": HIDDEN,
        "dim_head": PRED_HEAD_DIM,
        "dropout": DROPOUT,
    }


def reference_parts(module, predictor):
    from stable_pretraining.backbone.utils import vit_hf

    def head():
        return module.MLP(DIM, HIDDEN, DIM, norm_fn=nn.BatchNorm1d)

    return {
        "encoder": vit_hf(size="tiny", patch_size=PATCH, image_size=IMG, pretrained=False, use_mask_token=False),
        "predictor": predictor(**predictor_kwargs()),
        "action_encoder": module.Embedder(input_dim=ACTION_DIM, emb_dim=DIM),
        "projector": head(),
        "pred_proj": head(),
    }


LIBRARIES = {
    "torch-world": TorchWorld,
    "le-wm": OfficialLeWM,
    "stable-worldmodel": StableWorldModel,
    "cleanjepa": CleanJepa,
    "lightly": Lightly,
    "pyjepa": PyJepa,
}
