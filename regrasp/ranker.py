"""从工具功能特征与场景接触点云预测支架系下的多候选放置位姿。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from .placement import displacement

NUM_POINTS = 128
TOOL_DIM = 22
POINT_DIM = 7
NUM_CANDIDATES = 4
GRASP_CLEARANCE_M = 0.025


def pack_tool_features(tool_info, max_aperture_m, enter_depth_m=0.10) -> np.ndarray:
    fields = ("grasp_center", "grasp_axis", "grasp_size", "strike_center",
              "strike_half_extents", "strike_axis", "com")
    feat = np.concatenate([*(tool_info[key] for key in fields), [max_aperture_m, enter_depth_m]],
                          dtype=np.float32)
    for axis in (feat[3:6], feat[14:17]):
        axis /= np.linalg.norm(axis)
    return feat


def extract_contact_cloud(depth, intrinsics, camera_pos, camera_quat, support_pose, regions,
                          n_points=NUM_POINTS) -> np.ndarray:
    """在支架系内筛选可见接触面，按最远点采样保留位置、朝向相机的法向和支撑权重。"""
    fx, fy, cx, cy = intrinsics
    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1])
    camera_rot = Rotation.from_quat(camera_quat, scalar_first=True).as_matrix()
    inverse = np.linalg.inv(support_pose)
    origin = inverse[:3, :3] @ camera_pos + inverse[:3, 3]
    rotation = inverse[:3, :3] @ camera_rot

    def project(u, v):
        z = depth[v, u]
        camera = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
        return camera @ rotation.T + origin

    xyz = project(u, v)
    weights = np.zeros(len(xyz))
    for region in regions:
        inside = (np.abs(xyz - region["center_m"]) <= region["half_extents_m"]).all(axis=1)
        weights[inside] = np.maximum(weights[inside], region["role_weight"])
    keep = weights > 0
    xyz, u, v = xyz[keep], u[keep], v[keep]
    normals = np.cross(project(u + 1, v) - xyz, project(u, v + 1) - xyz)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals[((origin - xyz) * normals).sum(axis=1) < 0] *= -1

    indices = np.empty(n_points, dtype=int)
    nearest = np.full(len(xyz), np.inf)
    index = 0
    for i in range(n_points):
        indices[i] = index
        delta = xyz - xyz[index]
        nearest = np.minimum(nearest, np.einsum("ij,ij->i", delta, delta))
        index = nearest.argmax()
    return np.column_stack((xyz[indices], normals[indices], weights[keep][indices])).astype(np.float32)


def tool_keypoints(tool_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    center = tool_feat[:, :3]
    offset = 0.5 * tool_feat[:, 6:7] * tool_feat[:, 3:6]
    grasp_pts = torch.stack((center, center - offset, center + offset), dim=1)
    # 七个支撑点为重心与功能区包围盒的六个面中心。
    strike = tool_feat[:, None, 8:11]
    axes = torch.diag_embed(tool_feat[:, 11:14])
    support_pts = torch.cat((tool_feat[:, None, 17:20], strike - axes, strike + axes), dim=1)
    return grasp_pts, support_pts


def encoder(input_dim):
    return nn.Sequential(
        nn.Linear(input_dim, 64), nn.LayerNorm(64), nn.GELU(),
        nn.Linear(64, 128), nn.LayerNorm(128), nn.GELU(),
        nn.Linear(128, 256), nn.LayerNorm(256), nn.GELU())


class CrossAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.attention = nn.MultiheadAttention(256, 4, dropout=0.1, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(),
                                 nn.Dropout(0.1), nn.Linear(512, 256))

    def forward(self, q, points):
        q = q + self.attention(self.norm(q), points, points, need_weights=False)[0]
        return q + self.ffn(q)


class PlacementNet(nn.Module):
    def __init__(self, num_candidates=NUM_CANDIDATES):
        super().__init__()
        self.point_encoder = encoder(POINT_DIM)
        self.tool_encoder = encoder(TOOL_DIM)
        self.pose_queries = nn.Parameter(torch.randn(1, num_candidates, 256) * 0.02)
        self.blocks = nn.ModuleList([CrossAttentionBlock() for _ in range(2)])
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 10))

    def forward(self, tool_feat, points):
        point_emb = self.point_encoder(points)
        q = self.pose_queries + self.tool_encoder(tool_feat)[:, None, :]
        for block in self.blocks:
            q = block(q, point_emb)
        return self.head(q)


def decode_poses(outputs, centroid):
    x = F.normalize(outputs[..., 3:6], dim=-1)
    y = F.normalize(torch.linalg.cross(outputs[..., 6:9], x, dim=-1), dim=-1)
    z = torch.linalg.cross(x, y, dim=-1)
    rot = torch.stack((x, y, z), dim=-1)
    pos = outputs[..., :3] + centroid[:, None, :]
    return rot, pos, outputs[..., 9]


def forward_poses(model, tool_feat, points, mean, std):
    centroid = points[:, :, :3].mean(dim=1)
    centered = points.clone()
    centered[:, :, :3] -= centroid[:, None, :]
    return decode_poses(model((tool_feat - mean) / std, centered), centroid)


def compute_loss(rot, pos, logits, target_T, tool_feat, points):
    all_pts = torch.cat(tool_keypoints(tool_feat), dim=1)
    pred_pts = torch.einsum("bkij,bmj->bkmi", rot, all_pts) + pos[:, :, None, :]
    gt_pts = torch.einsum("bij,bmj->bmi", target_T[:, :3, :3], all_pts) + target_T[:, None, :3, 3]
    add_k = F.smooth_l1_loss(pred_pts, gt_pts[:, None].expand_as(pred_pts),
                             beta=0.01, reduction="none").mean(dim=(-1, -2))
    best_add, best_k = add_k.min(dim=1)
    loss_pose = 0.95 * best_add.mean() + 0.05 * add_k.mean()

    batch = torch.arange(len(points), device=points.device)
    best_pts = pred_pts[batch, best_k]
    nn_dist, nn_idx = torch.cdist(best_pts, points[:, :, :3]).min(dim=-1)
    nearest = points[batch[:, None], nn_idx]
    signed_d = ((best_pts - nearest[..., :3]) * nearest[..., 3:6]).sum(dim=-1)
    loss_pen = F.relu(-signed_d).square().mean()
    loss_contact = nn_dist[:, 3:].topk(2, dim=-1, largest=False).values.mean()
    loss_clear = F.relu(GRASP_CLEARANCE_M - nn_dist[:, :3]).square().mean()

    label = (add_k.detach() < 0.025).float()
    label[batch, best_k] = 1
    loss_conf = F.binary_cross_entropy_with_logits(logits, label)
    loss = loss_pose + 0.5 * loss_pen + 0.2 * loss_contact + 0.5 * loss_clear + 0.2 * loss_conf
    return loss, loss_pose, best_k


def augment(tool_feat, points, target_T):
    angle = (torch.rand(len(points), device=points.device) * 2 - 1) * torch.pi
    c, s = angle.cos(), angle.sin()
    rotation = torch.eye(3, device=points.device).repeat(len(points), 1, 1)
    rotation[:, 0, 0], rotation[:, 0, 1] = c, -s
    rotation[:, 1, 0], rotation[:, 1, 1] = s, c
    rotated = points.clone()
    rotated[:, :, :3] = points[:, :, :3] @ rotation.mT + 0.003 * torch.randn_like(points[:, :, :3])
    rotated[:, :, 3:6] = points[:, :, 3:6] @ rotation.mT
    target = target_T.clone()
    target[:, :3] = rotation @ target_T[:, :3]
    return tool_feat + 0.003 * torch.randn_like(tool_feat), rotated, target


def matrices(rot, pos):
    result = torch.eye(4, device=rot.device, dtype=rot.dtype).expand(*rot.shape[:-2], 4, 4).clone()
    result[..., :3, :3] = rot
    result[..., :3, 3] = pos
    return result.cpu().numpy()


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = PlacementNet(saved["num_candidates"])
    model.load_state_dict(saved["model"])
    return model.eval(), saved


@torch.inference_mode()
def predict(ranker, tool_feat, contact_points):
    model, saved = ranker
    tool = torch.as_tensor(tool_feat, dtype=torch.float32)[None]
    points = torch.as_tensor(contact_points, dtype=torch.float32)[None]
    rot, pos, logits = forward_poses(model, tool, points, saved["tool_mean"], saved["tool_std"])
    scores, order = logits[0].sigmoid().sort(descending=True)
    return matrices(rot[0, order], pos[0, order]), scores.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    with np.load(args.data_file) as data:
        tool = torch.from_numpy(data["tool_feat"])
        points = torch.from_numpy(data["contact_points"])
        targets = torch.from_numpy(data["T_SO"]).float()
        val = torch.from_numpy(data["split"]).bool()
    train = torch.where(~val)[0]
    std, mean = torch.std_mean(tool[train], dim=0, correction=0)
    # 恒定的工具特征也会加噪，标准化尺度至少为噪声标准差。
    std = std.clamp_min(0.003)
    model = PlacementNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train[torch.randperm(len(train))].split(args.batch_size):
            features, cloud, target = augment(tool[batch], points[batch], targets[batch])
            prediction = forward_poses(model, features, cloud, mean, std)
            loss, _, _ = compute_loss(*prediction, target, features, cloud)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            rot, pos, logits = forward_poses(model, tool[val], points[val], mean, std)
            _, loss_pose, best_k = compute_loss(rot, pos, logits, targets[val], tool[val], points[val])
            if loss_pose.item() < best:
                best = loss_pose.item()
                best_epoch = epoch
                torch.save(dict(model=model.state_dict(), tool_mean=mean, tool_std=std,
                                num_points=points.shape[1], num_candidates=model.pose_queries.shape[1],
                                epoch=epoch, validation_loss=best), args.output)
                batch = torch.arange(len(best_k))
                predicted = matrices(rot[batch, best_k], pos[batch, best_k])
    errors = [displacement(a, b) for a, b in zip(predicted, targets[val].numpy())]
    distance, angle = np.mean(errors, axis=0)
    print(dict(epoch=best_epoch, validation_loss=best, validation_roots=len(errors),
               position_error_m=float(distance), angle_error_deg=float(np.rad2deg(angle))))


if __name__ == "__main__":
    main()
