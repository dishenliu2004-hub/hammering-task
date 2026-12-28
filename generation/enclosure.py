"""ICRA-BUILD 的严格真包络与指节角度评分，适配批量 Torch 状态。"""

from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from generation.hammer_geometry import HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY, geom_ids, mesh_vertices


ENC_THETA_MAX_N_DEG = 66.129901697435
ENC_THETA_MAX_W_DEG = 65.615340743932
ENCLOSURE_BALANCE = 0.20
ENCLOSURE_SHAPE_EXPONENT = 0.70
ENCLOSURE_EPSILON = 1e-8
# 由深到浅四档接触槽权重：(loop, proximal, distal, tip)。
OP3_ZONE_WEIGHTS = (1.00, 0.85, 0.55, 0.15)


def build_seating_geometry(model):
    """两种夹爪共用的基座前端接触参考。"""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = model.body("gripper_base_link").id
    palm = model.geom("gripper_base_collision_part1").id
    mesh = model.geom_dataid[palm]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    palm_local = ((vertices @ data.geom_xmat[palm].reshape(3, 3).T + data.geom_xpos[palm])
                  - data.xpos[base]) @ data.xmat[base].reshape(3, 3)
    return SimpleNamespace(base=base, support_height=float(palm_local[:, 2].max()))


def split_handle_zone_forces(forces):
    """将 handle_contact 压缩法向力整理为 (N, 2, 4) 的分区最大力与分区合力，顺序为 (loop, proximal, distal, tip)。"""
    if forces.shape[-1] == 16:
        grouped = forces.view(-1, 2, 4, 2)
        return grouped.amax(-1), grouped.sum(-1)
    grouped = forces.view(-1, 2, 3, 2)
    zeros = grouped.new_zeros(grouped.shape[0], 2, 1)
    return torch.cat((zeros, grouped.amax(-1)), dim=-1), torch.cat((zeros, grouped.sum(-1)), dim=-1)


def op3_slot_depth_score(forces):
    """按深度分档（loop=1.00, proximal=0.85, distal=0.55, tip=0.15）对双侧接触力加权并取较弱侧得分。"""
    _, zone_sum = split_handle_zone_forces(forces)
    w0, w1, w2, w3 = OP3_ZONE_WEIGHTS
    total = zone_sum.sum(-1)
    weighted = (w0 * zone_sum[:, :, 0] + w1 * zone_sum[:, :, 1]
                + w2 * zone_sum[:, :, 2] + w3 * zone_sum[:, :, 3]) / total.clamp_min(1e-6)
    side_score = torch.where(total > 0, weighted, 0.0)
    return torch.minimum(side_score[:, 0], side_score[:, 1])


op3_pad_grip = op3_slot_depth_score


def compute_palm_depth_metrics(data, base_id, hammer_id, narrow_site, wide_site, support_height, handle_size):
    """计算抓持截面柄表距掌面顶面的净距 palm_gap（贴掌为 0）及与深度解耦的闭合轴偏心距 center_offset_y。"""
    base_pos = data.xpos[:, base_id]
    base_quat = data.xquat[:, base_id]
    base_z = data.xmat[:, base_id].reshape(-1, 3, 3)[:, :, 2]
    palm_world = base_pos + support_height * base_z
    hammer_pos = data.xpos[:, hammer_id]
    hammer_quat = data.xquat[:, hammer_id]
    mid_world = 0.5 * (data.site_xpos[:, narrow_site] + data.site_xpos[:, wide_site])
    mid_h = quat_apply_inverse(hammer_quat, mid_world - hammer_pos)
    handle_radius = handle_size[:, 0]
    handle_half_length = handle_size[:, 1]
    axis_pt_h = torch.zeros_like(mid_h)
    axis_pt_h[:, 0] = mid_h[:, 0].clamp(-handle_half_length, handle_half_length)
    handle_world = hammer_pos + quat_apply(hammer_quat, axis_pt_h)
    rel_g = quat_apply_inverse(base_quat, handle_world - palm_world)
    palm_gap = torch.where(rel_g[:, 2] >= 0.0, (rel_g[:, 2] - handle_radius).clamp_min(0.0), -rel_g[:, 2])
    center_offset_y = rel_g[:, 1].abs()
    return palm_gap, center_offset_y


def build_enclosure_geometry(model, device):
    """缓存关节/site 索引、外切线局部方向及膨胀 1 mm 的目标碰撞凸包。"""
    seating = build_seating_geometry(model)
    hammer = model.body("hammer_Object").id
    parts = []
    for name in (HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY):
        for geom_id in geom_ids(model, name):
            equations = ConvexHull(mesh_vertices(model, geom_id)).equations
            equations[:, 3] -= 0.001 * np.linalg.norm(equations[:, :3], axis=1)
            parts.append(torch.tensor(equations, dtype=torch.float32, device=device))

    sides = ("narrow", "wide")
    origins = np.array([model.site(f"gripper_hand_{side}_outer_tip").pos for side in sides])
    # 原 ominipicker_*_outer_tangent_direction 的局部坐标。
    points = np.array(((0.055776885, -0.026843479, 0.001318760),
                       (0.055588539, 0.026719227, -0.002056346)))
    directions = points - origins
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return SimpleNamespace(
        hammer=hammer, convex_parts=tuple(parts), **vars(seating),
        second_joints=torch.tensor([model.joint(f"gripper_hand_{side}2_joint").id for side in sides], device=device),
        distal_joints=torch.tensor([model.joint(f"gripper_hand_{side}3_joint").id for side in sides], device=device),
        distal_bodies=torch.tensor([model.body(f"gripper_hand_{side}3_Link").id for side in sides], device=device),
        tips=torch.tensor([model.site(f"gripper_hand_{side}_contact_tip").id for side in sides], device=device),
        origins=torch.tensor([model.site(f"gripper_hand_{side}_outer_tip").id for side in sides], device=device),
        directions=torch.tensor(directions, dtype=torch.float32, device=device),
        theta_max=torch.tensor((ENC_THETA_MAX_N_DEG, ENC_THETA_MAX_W_DEG),
                               dtype=torch.float32, device=device))


def _palm_top_mask(contact, data, geometry):
    """基座前端支撑面（±2 mm 高度容差、法向偏角 ≤ 30°）上的有效接触掩码。"""
    axis = data.xmat[:, geometry.base].reshape(-1, 3, 3)[:, :, 2]
    height = ((contact.pos - data.xpos[:, geometry.base, None]) * axis[:, None]).sum(-1)
    alignment = (contact.normal * axis[:, None]).sum(-1)
    return ((contact.found > 0)
            & ((height - geometry.support_height).abs() <= 0.002)
            & (alignment >= 3**0.5 / 2))


def compute_handle_seating(contact, data, geometry):
    """锤柄在基座前端面承受至少 0.1 N，位置容差 2 mm，法向偏角不超过 30°。"""
    return (_palm_top_mask(contact, data, geometry) & (contact.force[:, :, 0].abs() >= 0.1)).any(-1)


def compute_palm_force(contact, data, geometry):
    """锤柄在基座前端支撑面上的有效顶靠法向力之和（N）。"""
    return torch.where(_palm_top_mask(contact, data, geometry), contact.force[:, :, 0].clamp_min(0), 0.0).sum(-1)


def _segment_union_inside_length(origin, direction, length_m, convex_parts):
    """direct_rollout 同名函数的批量半空间裁剪及区间并集。"""
    starts, stops = [], []
    for equations in convex_parts:
        values = (origin[:, :, None, :] * equations[:, None, :, :3]).sum(-1) + equations[:, None, :, 3]
        slopes = (direction[:, :, None, :] * equations[:, None, :, :3]).sum(-1)
        parallel = slopes.abs() <= 1e-12
        boundary = -values / torch.where(parallel, 1.0, slopes)
        lower = torch.where(~parallel & (slopes < 0), boundary, 0.0).amax(-1)
        upper = torch.where(~parallel & (slopes > 0), boundary, length_m[..., None]).amin(-1)
        valid = ~(parallel & (values > 0)).any(-1) & (upper > lower)
        starts.append(torch.where(valid, lower, 0.0))
        stops.append(torch.where(valid, upper, 0.0))
    starts, order = torch.stack(starts, -1).sort(-1)
    stops = torch.stack(stops, -1).gather(-1, order)
    previous = torch.cat((torch.zeros_like(stops[..., :1]), stops.cummax(-1).values[..., :-1]), -1)
    return (stops - torch.maximum(starts, previous)).clamp_min(0).sum(-1)


def _outer_tangent_segments(origins, directions, tool_rotation):
    """沿用 direct_rollout 的 TCP YZ 投影求交与前向线段判据。"""
    directions_tool = directions @ tool_rotation
    delta = ((origins[:, 1] - origins[:, 0])[:, None] @ tool_rotation)[:, 0]
    left, right = directions_tool[:, 0], directions_tool[:, 1]
    determinant = right[:, 1] * left[:, 2] - left[:, 1] * right[:, 2]
    nonparallel = determinant.abs() > 1e-6
    denominator = torch.where(nonparallel, determinant, 1.0)
    distances = torch.stack((right[:, 1] * delta[:, 2] - delta[:, 1] * right[:, 2],
                             left[:, 1] * delta[:, 2] - delta[:, 1] * left[:, 2]), -1) / denominator[:, None]
    valid = (nonparallel & torch.isfinite(distances).all(-1)
             & (distances > 0).all(-1) & (distances <= 0.15).all(-1))
    return torch.where(valid[:, None], distances, 0.0), valid


def _distal_enclosure_geometry(v23, v_tip, v_inward, plane_normal):
    """driver_calibration 同名函数的投影锐角与镜像外弯判据。"""
    normal = plane_normal / plane_normal.norm(dim=-1, keepdim=True)
    projected = []
    for vector in (v23, v_tip, v_inward):
        vector = vector - normal * (vector * normal).sum(-1, keepdim=True)
        projected.append(vector / vector.norm(dim=-1, keepdim=True))
    base, tip, inward = projected
    cross = torch.cross(base, tip, dim=-1)
    theta_deg = torch.rad2deg(torch.atan2(cross.norm(dim=-1), (base * tip).sum(-1).abs()))
    side_tip = (normal * cross).sum(-1)
    side_inward = (normal * torch.cross(base, inward, dim=-1)).sum(-1)
    return theta_deg, (side_tip.abs() > 1e-10) & (side_tip * side_inward < 0)


def enclosure_score(left, right, outer_any):
    """network.scoring.enclosure_score 的 Torch 公式及原有常数。"""
    upper = torch.maximum(left, right)
    total = left + right
    harmonic = 2 * left * right / total.clamp_min(ENCLOSURE_EPSILON)
    harmonic = torch.where(total <= ENCLOSURE_EPSILON, 0.0, harmonic)
    negative = -((1 - ENCLOSURE_BALANCE) * harmonic + ENCLOSURE_BALANCE * upper)
    positive = ((1 - ENCLOSURE_BALANCE) * harmonic.pow(ENCLOSURE_SHAPE_EXPONENT)
                + ENCLOSURE_BALANCE * upper.pow(ENCLOSURE_SHAPE_EXPONENT))
    return torch.where(upper <= ENCLOSURE_EPSILON, 0.0, torch.where(outer_any, negative, positive))


def compute_enclosure_score(data, geometry, palm_contact):
    """返回闭合末帧的 y_true_enc * S_enc(angle)，每个环境一个得分。"""
    base_rotation = data.xmat[:, geometry.base].reshape(-1, 3, 3)
    origins = data.site_xpos[:, geometry.origins]
    distal_rotation = data.xmat[:, geometry.distal_bodies].reshape(-1, 2, 3, 3)
    directions = (distal_rotation @ geometry.directions[None, :, :, None])[..., 0]
    lengths, valid = _outer_tangent_segments(origins, directions, base_rotation)
    target_rotation = data.xmat[:, geometry.hammer].reshape(-1, 3, 3)
    origins_local = (origins - data.xpos[:, geometry.hammer, None]) @ target_rotation
    directions_local = directions @ target_rotation
    convex_parts = [part.unsqueeze(0).expand(origins.shape[0], -1, -1) for part in geometry.convex_parts]
    penetration = _segment_union_inside_length(origins_local, directions_local, lengths, convex_parts)
    true_enclosure = palm_contact & valid & (penetration <= 0.003).all(-1)

    # 原 v4 TCP 与 base 同向，局部位置为 (0, 0, 0.14825)。
    tcp = data.xpos[:, geometry.base] + 0.14825 * base_rotation[:, :, 2]
    second = data.xanchor[:, geometry.second_joints]
    distal = data.xanchor[:, geometry.distal_joints]
    angles, outer = _distal_enclosure_geometry(distal - second,
        data.site_xpos[:, geometry.tips] - distal, tcp[:, None] - 0.5 * (second + distal),
        data.xaxis[:, geometry.distal_joints])
    # direct_rollout._enclosure_sides：外弯侧为 0.1，内弯侧从 5° 起归一化。
    sides = torch.where(outer, 0.1, ((angles - 5.0) / (geometry.theta_max - 5.0)).clamp(0, 1))
    score = enclosure_score(sides[:, 0], sides[:, 1], outer.any(-1))
    return torch.where(true_enclosure, score, 0.0)
