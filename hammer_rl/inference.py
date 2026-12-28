"""从策略 checkpoint 加载模型及观测归一化统计。"""

import json
from pathlib import Path

import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel

from generation.actions import grasp_action_dim


def load_models(checkpoint, device="cuda:0", *, with_critic=False):
    """按旁置 run_config 加载 actor 及归一化统计，离线校准可另取 critic。"""
    checkpoint = Path(checkpoint)
    saved = json.loads((checkpoint.parent / "run_config.json").read_text())
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved["rl"]
    obs_dim = weights["actor_state_dict"]["obs_normalizer._mean"].shape[-1]
    obs = TensorDict({"privileged": torch.zeros(1, obs_dim, device=device)}, batch_size=[1])

    def build(name, output_dim):
        model_cfg = cfg[name]
        kwargs = {key: model_cfg[key] for key in
                  ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")}
        model = MLPModel(obs, cfg["obs_groups"], name, output_dim, **kwargs).to(device)
        model.load_state_dict(weights[f"{name}_state_dict"])
        return model.eval()

    return build("actor", grasp_action_dim(saved["gripper"])), build("critic", 1) if with_critic else None
