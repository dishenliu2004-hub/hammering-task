"""人工奖励使用的评分读取与力度计算。"""

import torch

from .measurements import mean_strike_force, measured_value as score


def force_mean_min(forces, alpha, force_ref_n):
    scaled = torch.log1p(forces / force_ref_n)
    return alpha * scaled.mean(dim=-1) + (1 - alpha) * scaled.amin(dim=-1)
