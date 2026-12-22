"""将锤头、锤柄的目标接触点对回归为支架坐标系下的放置位姿。"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .placement import displacement

CONTACT_FIELDS = ("head_object", "head_support", "handle_object", "handle_support")


def network():
    return nn.Sequential(nn.Linear(12, 32), nn.Tanh(), nn.Linear(32, 9))


def normalization(values):
    # 每个三维点或方向共用一个尺度，保留各轴的相对变化量。
    std, mean = torch.std_mean(values, dim=0, correction=0)
    # VLM 可能对同一点给出恒定坐标，限制最小尺度以免除零。
    return mean, std.view(-1, 3).square().mean(1).sqrt().clamp_min(1e-6).repeat_interleave(3)


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = network()
    model.load_state_dict(saved["model"])
    return model.eval(), saved


def poses(outputs):
    """由位置及锤子局部 X、Z 轴还原右手坐标系。"""
    position, x, z = outputs.split(3, dim=1)
    x = nn.functional.normalize(x)
    y = nn.functional.normalize(torch.linalg.cross(z, x))
    result = torch.eye(4).repeat(len(outputs), 1, 1)
    result[:, :3, :3] = torch.stack((x, y, torch.linalg.cross(x, y)), dim=2)
    result[:, :3, 3] = position
    return result.numpy()


@torch.inference_mode()
def predict(ranker, contacts):
    model, saved = ranker
    x = torch.tensor([[item[key] for key in CONTACT_FIELDS] for item in contacts],
                     dtype=torch.float32).reshape(-1, 12)
    output = model((x - saved["mean"]) / saved["std"])
    return poses(output * saved["target_std"] + saved["target_mean"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    with np.load(args.data_file) as data:
        x = torch.from_numpy(data["X"])
        targets = data["T_SO"]
        y = torch.tensor(np.hstack([targets[:, :3, i] for i in (3, 0, 2)]), dtype=torch.float32)
        val = torch.from_numpy(data["split"]).bool()
        kinds = torch.from_numpy(data["kind"])
    examples = []
    for kind in (1, 2):
        group = x[(kinds == kind) & ~val]
        for row in group[group[:, 4].argsort()[[0, len(group) // 2, -1]]]:
            examples.append(dict(kind=kind, **dict(zip(CONTACT_FIELDS, row.reshape(4, 3).tolist()))))
    mean, std = normalization(x[~val])
    target_mean, target_std = normalization(y[~val])
    x = (x - mean) / std
    y = (y - target_mean) / target_std
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=0.00001)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(3000):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x[~val]), y[~val])
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            output = model(x[val])
            score = float(nn.functional.mse_loss(output, y[val]))
            if score < best:
                best = score
                saved = dict(model=deepcopy(model.state_dict()), mean=mean, std=std, target_mean=target_mean,
                             target_std=target_std, examples=examples, epoch=epoch+1, validation_loss=score)
                predicted = output * target_std + target_mean
    torch.save(saved, args.output)
    errors = [displacement(a, b) for a, b in zip(poses(predicted), targets[val.numpy()])]
    distance, angle = np.mean(errors, axis=0)
    print(dict(epoch=saved["epoch"], validation_loss=best, validation_roots=len(errors),
               position_error_m=float(distance), angle_error_deg=float(np.rad2deg(angle))))


if __name__ == "__main__":
    main()
