"""米单位深度转换成带尺度元数据的伪彩图；不修改原始深度。"""

import base64
from io import BytesIO
from pathlib import Path

from matplotlib import colormaps
import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation

DEPTH_RANGE_M = (0.1, 2.0)
PC_FEATURE_FIELDS = (
    "pc_nearest_dist_m",
    "pc_jaw_pts",
    "pc_jaw_span_m",
    "pc_jaw_center_offset_m",
    "pc_finger_rail_pts",
    "pc_palm_sweep_pts",
    "pc_beyond_clearance_m",
    "pc_side_clearance_m",
    "pc_height_above_support_m",
)


def depth_pointcloud(depth, intrinsics, camera_pos, camera_quat, depth_range_m=DEPTH_RANGE_M):
    """有效深度反投影至世界系点云及朝向相机的单位表面法向。"""
    fx, fy, cx, cy = intrinsics
    near, far = depth_range_m
    valid = (depth > near) & (depth < far)
    v, u = np.nonzero(valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1])
    origin = np.asarray(camera_pos, dtype=float)
    rot = Rotation.from_quat(camera_quat, scalar_first=True).as_matrix()

    def project(uu, vv):
        z = depth[vv, uu]
        return np.column_stack(((uu - cx) * z / fx, (vv - cy) * z / fy, z)) @ rot.T + origin

    xyz = project(u, v)
    normals = np.cross(project(u + 1, v) - xyz, project(u, v + 1) - xyz)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals[((origin - xyz) * normals).sum(axis=1) < 0] *= -1
    return xyz, normals


def scene_pointcloud_summary(xyz, normals, centers, radius_m=0.30):
    """基于候选邻域可见点云提取场景 3D 包围盒、高度分层与水平/竖直面摘要。"""
    roi_center = np.mean(centers, axis=0)
    roi = np.linalg.norm(xyz - roi_center, axis=1) <= radius_m
    pts, nrm = xyz[roi], normals[roi]
    horiz = np.abs(nrm[:, 2]) >= 0.85
    vert = np.abs(nrm[:, 2]) <= 0.30
    v_nrm = nrm[vert].mean(axis=0)
    return dict(
        roi_center_world_m=roi_center.tolist(),
        roi_radius_m=radius_m,
        point_count=int(len(pts)),
        bbox_min_world_m=pts.min(axis=0).tolist(),
        bbox_max_world_m=pts.max(axis=0).tolist(),
        z_quantiles_world_m=np.quantile(pts[:, 2], (0.05, 0.25, 0.5, 0.75, 0.95)).tolist(),
        horizontal_z_quantiles_world_m=np.quantile(pts[horiz, 2], (0.1, 0.5, 0.9)).tolist(),
        vertical_bbox_world_m=[pts[vert].min(axis=0).tolist(), pts[vert].max(axis=0).tolist()],
        vertical_normal_world=(v_nrm / np.linalg.norm(v_nrm)).tolist(),
    )


def grasp_pointcloud_summary(xyz, normals, center, rotation, width):
    """在抓姿系 (列0接近, 列1闭合, 列2叉积) 提取夹持区、指轨、基座扫掠与净空摘要。"""
    center = np.asarray(center, dtype=float)
    rel = (xyz - center) @ np.asarray(rotation, dtype=float)
    hw = 0.5 * float(width)
    in_jaw = (rel[:, 0] >= -0.055) & (rel[:, 0] <= 0.020) & (np.abs(rel[:, 1]) <= hw) & (np.abs(rel[:, 2]) <= 0.025)
    rails = ((rel[:, 0] >= -0.120) & (rel[:, 0] <= 0.020)
             & (np.abs(rel[:, 1]) > hw) & (np.abs(rel[:, 1]) <= hw + 0.025) & (np.abs(rel[:, 2]) <= 0.020))
    palm = ((rel[:, 0] >= -0.165) & (rel[:, 0] < -0.065)
            & (np.abs(rel[:, 1]) <= max(hw + 0.025, 0.045)) & (np.abs(rel[:, 2]) <= 0.030))
    beyond = (rel[:, 0] > 0.020) & (rel[:, 0] <= 0.120) & (np.abs(rel[:, 1]) <= hw + 0.012) & (np.abs(rel[:, 2]) <= 0.018)
    side = (rel[:, 0] >= -0.040) & (rel[:, 0] <= 0.020) & (np.abs(rel[:, 2]) <= 0.020)
    neg = side & (rel[:, 1] < -hw) & (rel[:, 1] >= -(hw + 0.080))
    pos = side & (rel[:, 1] > hw) & (rel[:, 1] <= hw + 0.080)
    col = np.hypot(xyz[:, 0] - center[0], xyz[:, 1] - center[1]) <= 0.050
    horiz = col & (np.abs(normals[:, 2]) >= 0.85) & (xyz[:, 2] < center[2])
    floor_z = float(np.quantile(xyz[horiz, 2], 0.1)) if horiz.any() else (float(xyz[col, 2].min()) if col.any() else None)
    return dict(
        pc_nearest_dist_m=float(np.linalg.norm(rel, axis=1).min()),
        pc_jaw_pts=int(in_jaw.sum()),
        pc_jaw_span_m=float(np.ptp(rel[in_jaw, 1])) if in_jaw.any() else None,
        pc_jaw_center_offset_m=float(rel[in_jaw, 1].mean()) if in_jaw.any() else None,
        pc_finger_rail_pts=int(rails.sum()),
        pc_palm_sweep_pts=int(palm.sum()),
        pc_beyond_clearance_m=float(rel[beyond, 0].min() - 0.020) if beyond.any() else 0.10,
        pc_side_clearance_m=[
            float(-hw - rel[neg, 1].max()) if neg.any() else 0.08,
            float(rel[pos, 1].min() - hw) if pos.any() else 0.08,
        ],
        pc_height_above_support_m=float(center[2] - floor_z) if floor_z is not None else None,
    )


def image_input(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return dict(type="input_image", detail="high",
                image_url="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())


def hand_image_inputs(path):
    path = Path(path)
    paths = sorted(path.iterdir()) if path.is_dir() else [path]
    images = []
    for image_path in paths:
        with Image.open(image_path) as photo:
            images.append(image_input(ImageOps.exif_transpose(photo).convert("RGB")))
    return images


def reward_reference_inputs(hand_image, contactpose=(), gripper_image="gripper_picture/omnipicker3.png"):
    data = Path(__file__).resolve().parents[1] / "data"
    hand = hand_image_inputs(hand_image)
    contactpose = list(contactpose)
    gripper = hand_image_inputs(data / gripper_image)
    hit_process = hand_image_inputs(data / "hit_process")
    counts = dict(hand=len(hand), contactpose=len(contactpose),
                  gripper=len(gripper), hit_process=len(hit_process))
    return counts, hand + contactpose + gripper + hit_process


def rgbd_inputs(scene, directory, depth_range_m):
    return rgbd_inputs_from_depth(scene, directory, depth_range_m, np.load(directory / scene["depth"]))


def rgbd_inputs_from_depth(scene, directory, depth_range_m, depth):
    measured = depth > 0
    near, far = depth_range_m
    color = (colormaps["viridis"]((depth - near) / (far - near))[..., :3] * 255).astype(np.uint8)
    color[~measured] = 0
    metadata = dict(scene, depth_visualization=dict(colormap="viridis", min_m=near,
                                                   max_m=far, invalid="black", outside_range="clipped"))
    return metadata, [image_input(Image.open(directory / scene["rgb"])), image_input(Image.fromarray(color))]
