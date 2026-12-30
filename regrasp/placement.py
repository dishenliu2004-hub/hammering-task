"""支架目标、抓放路径、连续夹爪控制与重拍。"""

from contextlib import contextmanager
from itertools import repeat
import os
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from generation.actions import DT, interpolate_quat, sampled_progress
from generation.hammer_generate import PLACEMENT_GAP
from generation.hammer_geometry import HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY, geom_ids, hammer_vertices
from generation.observations import sync_data
from generation.prepare import bank_arrays, capture_observation, capture_scene_state, prepare_candidates
from generation.grasp_hammer import generate_grasps as generate_sdk_grasps
from generation.resets import FINGER_GEOMS
from visualization.camera_rgb_pointcloud import CameraRGBPointCloud


def transform(pos, quat):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(quat, scalar_first=True).as_matrix()
    matrix[:3, 3] = pos
    return matrix


def quaternion(matrix):
    return Rotation.from_matrix(matrix[:3, :3]).as_quat(scalar_first=True)


def shifted(matrix, delta):
    result = matrix.copy()
    result[:3, 3] += delta
    return result


def displacement(a, b):
    return (np.linalg.norm(b[:3, 3] - a[:3, 3]),
            Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())


def approach_path(start, pregrasp):
    height = max(0.6, pregrasp[2, 3])
    return [start, shifted(start, [0, 0, height - start[2, 3]]),
            shifted(pregrasp, [0, 0, height - pregrasp[2, 3]]), pregrasp]


def drive(env, path, grip, *, speed=0.4, duration=None):
    """只推进物理子步，不启动正式动作项的时序与计分。"""
    term = env.action_manager.get_term("grasp")
    data = env.sim.data
    for target in path:
        pos = data.mocap_pos[:, term.mocap].clone()
        quat = data.mocap_quat[:, term.mocap].clone()
        start = transform(pos[0].cpu().numpy(), quat[0].cpu().numpy())
        distance, angle = displacement(start, target)
        seconds = duration or max(0.1, distance / speed, angle / 2)
        steps = round(seconds / DT) * term.substeps
        ticks = torch.arange(1, steps + 1, device=env.device)[:, None]
        progress = sampled_progress(ticks, seconds, term.substeps, quintic=True)
        positions = pos + progress * (pos.new_tensor(target[:3, 3]) - pos)
        quats = interpolate_quat(quat, quat.new_tensor(quaternion(target)[None]), progress)
        for p, q in zip(positions, quats):
            term._write(p, q, grip)
            env.scene.write_data_to_sim()
            env.sim.step()
            env.scene.update(dt=env.physics_dt)
    env.sim.forward()
    env.sim.sense()


def body_pose(data, name):
    body = data.body(name)
    return transform(body.xpos, body.xquat)


class AnyGraspSegfault(RuntimeError):
    """AnyGrasp failed to process the current frame after all retries."""


@contextmanager
def sdk_threads(retry):
    """Limit native thread pools for the retry subprocess only."""
    if not retry:
        yield
        return
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update(dict.fromkeys(keys, "1"))
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def observe(env, source, *, anygrasp_retries=0):
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    sync_data(env, data)
    sample = capture_scene_state(model, data)
    captured, frame = capture_observation(data, CameraRGBPointCloud(model))
    sample.update(captured, source_type=source["source_type"][0], hammer_model_id=source["hammer_model_id"][0])
    gripper = env.cfg.gripper
    # Only repeat SDK inference. The image and post-move state must stay fixed.
    for attempt in range(anygrasp_retries + 1):
        try:
            with sdk_threads(attempt):
                grasps, _ = generate_sdk_grasps(model, data, frame, convert_first=False, apply_nms=False,
                                                allow_empty=True, gripper=gripper)
            break
        except RuntimeError as exc:
            if not str(exc).startswith("AnyGrasp 推理失败（退出码 -11，"):
                raise
            if attempt == anygrasp_retries:
                raise AnyGraspSegfault(str(exc)) from exc
            print(f"[regrasp] AnyGrasp exit=-11 retry={attempt + 1}/{anygrasp_retries} same_frame", flush=True)
    if not len(grasps["scores"]):
        return None
    candidates = prepare_candidates(grasps, sample, 30, gripper=gripper)
    return dict(bank_arrays([sample], candidates, [0, len(candidates)]),
                split=source["split"], hammer_head_extra_mass=source["hammer_head_extra_mass"])


def geometry(env):
    """仅用独立 MjData 的几何缓存估算路径净空。"""
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    sync_data(env, data)
    support = body_pose(data, "support_L_support")
    hammer = body_pose(data, "hammer_Object")
    handle = list(geom_ids(model, HANDLE_COLLISION_BODY))
    head = list(geom_ids(model, HEAD_COLLISION_BODY))
    hand = [i for i in range(model.ngeom) if model.geom(i).name.startswith("gripper_")
            and model.geom_contype[i]]
    obstacles = [i for i in range(model.ngeom) if model.geom_contype[i] and i not in hand + handle + head]
    # 闭合时指面和闭环连杆可与柄部接触。
    contact = (*FINGER_GEOMS, "gripper_hand_narrow_loop_collision", "gripper_hand_wide_loop_collision")
    palm = [i for i in hand if model.geom(i).name not in contact]
    wall = model.geom("support_L_support_long_leg")
    home = model.body("gripper_mount")
    meshes = hammer_vertices(model)
    return SimpleNamespace(model=model, data=data, hand=hand, palm=palm, head=head, handle=handle,
        obstacles=obstacles, support=support, hammer=hammer, start=transform(data.mocap_pos[0], data.mocap_quat[0]),
        home=transform(home.pos, home.quat), top=support[2, 3] + wall.pos[2] + wall.size[2],
        meshes=meshes, vertices=np.concatenate(meshes), fingers=env.hammer.finger_qadr.cpu().numpy())


def sample_path(path):
    yield path[0]
    for start, end in zip(path, path[1:]):
        length, angle = displacement(start, end)
        count = int(np.ceil(max(length / 0.02, angle / 0.12, 1)))
        delta = Rotation.from_matrix(start[:3, :3].T @ end[:3, :3]).as_rotvec()
        for u in np.arange(1, count + 1) / count:
            pose = start + u * (end - start)
            pose[:3, :3] = start[:3, :3] @ Rotation.from_rotvec(delta * u).as_matrix()
            yield pose


def clearance(g, path, ctrl, *, carried=None, stationary=None):
    """沿标定开度和闭合关键帧采样，允许指面触柄及工具落座。"""
    m, d = g.model, g.data
    opened = m.key("gripper_home").qpos[g.fingers]
    closed = m.key("gripper_closed").qpos[g.fingers]
    base = d.joint("gripper_base_free").qpos
    tool = g.handle + g.head
    minimum = 0.025
    groups = [(g.hand, g.obstacles), (g.hand, g.head), (g.palm, g.handle)]
    if carried is not None:
        groups.append((tool, g.obstacles))
    a, b = np.array([(i, j) for moving, fixed in groups for i in moving for j in fixed]).T
    radii = m.geom_rbound[a] + m.geom_rbound[b]
    support = set(geom_ids(m, "support_L_support"))
    local_rot = Rotation.from_quat(m.geom_quat[tool], scalar_first=True).as_matrix()
    for pose, grip in zip(sample_path(path), ctrl if np.ndim(ctrl) else repeat(ctrl)):
        base[:3], base[3:] = pose[:3, 3], quaternion(pose)
        d.qpos[g.fingers] = opened + grip * (closed - opened)
        mujoco.mj_fwdPosition(m, d)
        obj = pose @ carried if carried is not None else stationary
        d.geom_xpos[tool] = m.geom_pos[tool] @ obj[:3, :3].T + obj[:3, 3]
        d.geom_xmat[tool] = (obj[:3, :3] @ local_rot).reshape(-1, 9)
        near = np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b], axis=1) < radii + minimum
        for i, j in zip(a[near], b[near]):
            gap = mujoco.mj_geomDistance(m, d, i, j, 0.025, None)
            if gap < -0.001:
                return gap
            if i in tool and j in support and gap < 0.001:
                continue
            minimum = min(minimum, gap)
    return minimum


def grasp_path(g, mount):
    pose = transform(mount["mount_pos"], mount["mount_quat"])
    ctrl = mount["gripper_open_ctrl"]
    pre = shifted(pose, -0.1 * pose[:3, 2])
    path = approach_path(g.start, pre) + [pose]
    closure = clearance(g, [pose] * 4, np.linspace(ctrl, 1, 4), stationary=g.hammer)
    if closure < -0.001:
        return None
    feed = clearance(g, path, ctrl, stationary=g.hammer)
    if feed < -0.001:
        return None
    relative = np.linalg.solve(pose, g.hammer)
    lift = [pose, shifted(pose, [0, 0, 0.025])]
    gap = clearance(g, lift, 1., carried=relative)
    if gap >= -0.001:
        return dict(path=path, ctrl=ctrl, relative=relative, lift=lift, feed=min(feed, closure), gap=gap)


def release_pose(g, relative, release):
    return g.support @ release @ np.linalg.inv(relative)


def transfer_path(g, start, relative, release):
    """旧版外绕轨迹，包含从闭合点试提和释放前减速的路点。"""
    target = release_pose(g, relative, release)
    # 先整体越过挡板，再在支架开放侧旋转，最后竖直落座。
    tool = g.vertices @ relative[:3, :3].T + relative[:3, 3]
    reach = max(0.20, np.linalg.norm(tool, axis=1).max())
    height = g.top + reach + 0.025
    above = shifted(start, [0, 0, height - start[2, 3]])
    outside = shifted(above, g.support[:3, 0] * (0.45 + reach -
                      np.linalg.solve(g.support, above)[0, 3]))
    rotated = shifted(target, outside[:3, 3] - target[:3, 3])
    return [start, shifted(start, [0, 0, 0.025]), above, outside, rotated,
            shifted(target, [0, 0, height - target[2, 3]]), shifted(target, [0, 0, 0.025]), target]


def retreat_path(g, pose):
    return [pose] + approach_path(g.home, shifted(pose, -0.10 * pose[:3, 2]))[::-1]


def accessibility(g, local):
    """沿柄取 21 个截面，估算双指从各方向进入的比例。"""
    handle, head = g.meshes
    x = np.linspace(head[:, 0].max(), handle[:, 0].max(), 21)
    radius = np.ptp(handle[:, 1:], axis=0) / 2
    centers = local[:3, 3] + x[:, None] * local[:3, 0]
    angles = np.arange(12) * np.pi / 6
    axes = np.column_stack((np.cos(angles), np.sin(angles))) @ local[:3, 1:3].T
    across = np.cross(axes, local[:3, 0])
    # 截面 × 进给方向 × 两侧指面 × 进给采样点。
    sides = across[:, None, :] * np.array([-1, 1])[:, None] * (radius.max() + 0.012)
    stroke = axes[:, None, :] * np.linspace(-0.01, 0.10, 7)[:, None]
    fingers = centers[:, None, None, None] + sides[:, :, None] + stroke[:, None]
    free = np.ones(fingers.shape[:-1], dtype=bool)
    for i in geom_ids(g.model, "support_L_support"):
        part = g.model.geom(i)
        free &= (np.abs(fingers - part.pos) > part.size + 0.012).any(-1)
    free &= (fingers[..., 2] > 0.012)
    return free.all(axis=(2, 3)).any(axis=1).mean()


def same_grip(a, b):
    return abs(a["x"] - b["x"]) < 0.025 and a["axis"] @ b["axis"] > np.cos(np.deg2rad(20))


def grasps(g, bank, candidates, temporary_ids):
    viable = []
    for item in sorted(candidates, key=lambda c: (c["candidate_id"] not in temporary_ids, -c["scores"])):
        i = item["candidate_id"]
        s = item["grasp_region_s_unclipped"]
        if not 0 <= s <= 1:
            continue
        mount = dict(mount_pos=bank["mount_pos"][i], mount_quat=bank["mount_quat"][i],
                     gripper_open_ctrl=item["gripper_open_ctrl"])
        plan = grasp_path(g, mount)
        if plan is None:
            continue
        center = np.array(item["planned_grasp_center_tool_m"])
        approach = np.array(item["approach_axis_tool"])
        grip = dict(x=center[0], axis=approach)
        if any(same_grip(grip, old) for old in viable):
            continue
        point = np.array([center[0], 0, 0])
        body = g.model.body("hammer_Object")
        lever = g.hammer[:3, :3] @ (body.ipos - point)
        torque = body.mass[0] * np.linalg.norm(np.cross(lever, g.model.opt.gravity))
        viable.append(dict(**grip, **plan, candidate_id=i, torque=torque))
        if len(viable) == 5:
            break
    return viable


def transfer_clearance(g, path, relative, release, retreat):
    """搬运、松爪和撤离共用同一条规划路径。"""
    carry = clearance(g, path, 1., carried=relative)
    if carry < -0.001:
        return carry
    stationary = g.support @ release
    opening = clearance(g, [path[-1]] * 4, np.linspace(1, 0, 4), stationary=stationary)
    if opening < -0.001:
        return opening
    return min(carry, opening, clearance(g, retreat, 0., stationary=stationary))


def moves(g, grips, poses, scores, tried):
    pairs = []
    for i, rest in enumerate(poses):
        accessible = accessibility(g, rest)
        release = shifted(rest, [0, 0, PLACEMENT_GAP])
        # 各轮的推荐编号独立，按实际目标位姿识别已尝试的组合。
        previous = []
        for old in tried:
            distance, angle = displacement(old["rest"], rest)
            if distance < 0.015 and angle < np.deg2rad(5):
                previous.append(old["grip"])
        for grip in grips:
            if any(same_grip(grip, old) for old in previous):
                continue
            path = transfer_path(g, grip["path"][-1], grip["relative"], release)
            retreat = retreat_path(g, path[-1])
            gap = transfer_clearance(g, path, grip["relative"], release, retreat)
            if gap < -0.001:
                continue
            route = grip["path"] + path[1:] + retreat[1:]
            length = sum(np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(route, route[1:]))
            minimum = min(grip["feed"], grip["gap"], gap)
            pairs.append(dict(grip=grip, goal_id=i, release=release, rest=rest, path=path,
                              rank=(-float(scores[i]), -accessible, -minimum, grip["torque"], length)))
    return sorted(pairs, key=lambda pair: pair["rank"])


def vlm_grip(g, decision):
    """按本轮 VLM 抓姿生成搬放抓取路径，不做候选净空筛选。"""
    mount = decision["execution_pose"]
    pose = transform(mount["mount_pos"], mount["mount_quat"])
    pregrasp = transform(mount["pregrasp_pos"], mount["mount_quat"])
    return dict(candidate_id=decision["candidate_id"], path=approach_path(g.start, pregrasp) + [pose],
                ctrl=mount["gripper_open_ctrl"], relative=np.linalg.solve(pose, g.hammer))


def local_poses(current, com):
    """保持承重面，在支架系平移并绕工具质心偏航。"""
    center = current[:3, :3] @ com + current[:3, 3]
    for yaw in range(-20, 21, 5):
        pose = current.copy()
        pose[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ current[:3, :3]
        pose[:3, 3] = center - pose[:3, :3] @ com
        if yaw:
            yield pose
        for axis in np.eye(3)[:2]:
            for cm in range(1, 7):
                yield shifted(pose, axis * (cm / 100))
                yield shifted(pose, -axis * (cm / 100))


def targets(g, grip, poses, scores, tried):
    """依次选贴面微调、局部短提、网络原目标和微调后的网络目标。"""
    start, relative = grip["path"][-1], grip["relative"]
    current = np.linalg.solve(g.support, g.hammer)
    baseline = accessibility(g, current)
    com = g.model.body("hammer_Object").ipos
    radius = np.linalg.norm(g.vertices - com, axis=1).max()
    points = np.stack((com, g.model.site("hammer_head_center").pos))
    points = points @ relative[:3, :3].T + relative[:3, 3]
    lifts = (0.025, 0.05, 0.08, 0.12)

    def choose(options, heights):
        routes = []
        for i, rest, release in options:
            access = accessibility(g, rest)
            if i == -1 and access <= baseline:
                continue
            repeated = any(d < 0.015 and a < np.deg2rad(5)
                           for d, a in (displacement(old["rest"], rest) for old in tried))
            end = release_pose(g, relative, release)
            samples = np.stack(list(sample_path([start, end])))
            tracks = points @ samples[:, :3, :3].transpose(0, 2, 1) + samples[:, None, :3, 3]
            cost = np.linalg.norm(np.diff(tracks, axis=0), axis=2).sum() + radius * displacement(start, end)[1]
            for height in heights:
                # 抬升和下放各让质心、锤头多走一次 height，中间段仅整体平移。
                rank = (int(height > 0), int(repeated), float(cost + 4 * height), -float(access),
                        -float(scores[i]) if i >= 0 else 0.)
                delta = height * g.support[:3, 2]
                path = [start, shifted(start, delta), shifted(end, delta), end] if height else [start, end]
                routes.append(dict(grip=grip, goal_id=i, rest=rest, release=release, path=path, rank=rank))
        for pair in sorted(routes, key=lambda p: p["rank"]):
            path = pair["path"]
            if transfer_clearance(g, path, relative, pair["release"], retreat_path(g, path[-1])) >= -0.001:
                return pair

    local = ((-1, pose, pose) for pose in local_poses(current, com))
    plan = choose(local, (0., *lifts))
    if plan:
        return plan
    network = [(i, p, shifted(p, [0, 0, PLACEMENT_GAP])) for i, p in enumerate(poses)]
    adjusted = ((i, rest, shifted(release, axis * (mm / 1000))) for i, rest, release in network
                for axis in np.eye(3)[[0, 2]] for mm in range(2, 11, 2))
    return choose(network, lifts) or choose(adjusted, lifts)


def move(env, g, pair, trace):
    """按选定路点贴面微调或短提搬放，再松开撤离。"""
    grip = pair["grip"]
    path = pair["path"]
    release = path[-1]
    trace.update(candidate_id=grip["candidate_id"], goal_id=pair["goal_id"], rule_rank=pair["rank"],
                 T_SO_release=pair["release"].tolist(), T_SO_rest=pair["rest"].tolist(),
                 T_GO=grip["relative"].tolist(), T_WG_release=release.tolist(), T_WG_path=np.asarray(path).tolist())
    drive(env, grip["path"][1:], grip["ctrl"])
    drive(env, [grip["path"][-1]], 1., duration=0.5)
    if len(path) == 2:
        distance, angle = displacement(*path)
        drive(env, [release], 1., duration=max(0.4, distance / 0.06, angle))
    else:
        height, _ = displacement(path[0], path[1])
        drive(env, [path[1]], 1., duration=max(0.2, height / 0.25))
        drive(env, path[2:-1], 1., speed=0.25)
        drive(env, [release], 1., speed=0.06)
    drive(env, [release], 0., duration=0.6)
    drive(env, retreat_path(g, release)[1:], 0.)
    drive(env, [g.home], 0., duration=2.)

    sync_data(env, g.data)
    actual = np.linalg.solve(body_pose(g.data, "support_L_support"), body_pose(g.data, "hammer_Object"))
    distance, angle = displacement(actual, pair["rest"])
    trace.update(T_SO_actual=actual.tolist(), position_error_m=distance, angle_error_rad=angle)
