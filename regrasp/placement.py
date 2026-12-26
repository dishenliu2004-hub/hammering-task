"""支架目标、抓放路径、连续夹爪控制与重拍。"""

from itertools import repeat
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from generation.actions import DT, interpolate_quat, sampled_progress
from generation.hammer_generate import PLACEMENT_GAP, support_contacts
from generation.hammer_geometry import HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY, geom_ids, hammer_vertices
from generation.observations import sync_data
from generation.prepare import (_stable_window, bank_arrays, capture_observation, capture_scene_state,
                                prepare_candidates)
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


def support_relation(sim):
    """有效接触矩阵，行依次是头、柄，列依次是底板、挡板。"""
    model, contacts = sim.mj_model, sim.wp_data.contact
    n = int(sim.wp_data.nacon.numpy()[0])
    active = (contacts.efc_address.numpy()[:n] >= 0).any(axis=1)
    geoms = contacts.geom.numpy()[:n][active]
    bodies = model.geom_bodyid[geoms]
    return np.array([[np.any((bodies == model.body(body).id) &
                             (geoms[:, ::-1] == model.geom(f"support_L_support_{leg}_leg").id))
                      for leg in ("short", "long")]
                     for body in (HEAD_COLLISION_BODY, HANDLE_COLLISION_BODY)])


def observe(env, source):
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    sync_data(env, data)
    sample = capture_scene_state(model, data)
    captured, frame = capture_observation(data, CameraRGBPointCloud(model))
    sample.update(captured, source_type=source["source_type"][0], hammer_model_id=source["hammer_model_id"][0])
    gripper = env.cfg.gripper
    grasps, _ = generate_sdk_grasps(model, data, frame, convert_first=False, apply_nms=False, allow_empty=True,
                                    gripper=gripper)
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
    return SimpleNamespace(model=model, data=data, hand=hand, palm=palm, head=head, handle=handle,
        obstacles=obstacles, support=support, hammer=hammer, start=transform(data.mocap_pos[0], data.mocap_quat[0]),
        home=transform(home.pos, home.quat), top=support[2, 3] + wall.pos[2] + wall.size[2],
        vertices=np.concatenate(hammer_vertices(model)), fingers=env.hammer.finger_qadr.cpu().numpy())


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
    target = release_pose(g, relative, release)
    # 先整体越过挡板，再在支架开放侧旋转，最后竖直落座。
    tool = g.vertices @ relative[:3, :3].T + relative[:3, 3]
    reach = max(0.20, np.linalg.norm(tool, axis=1).max())
    height = g.top + reach + 0.025
    above = shifted(start, [0, 0, height - start[2, 3]])
    outside = shifted(above, g.support[:3, 0] * (0.45 + reach -
                      np.linalg.solve(g.support, above)[0, 3]))
    rotated = shifted(target, outside[:3, 3] - target[:3, 3])
    return [start, above, outside, rotated, shifted(target, [0, 0, height - target[2, 3]]), target]


def retreat_path(g, pose):
    return [pose] + approach_path(g.home, shifted(pose, -0.10 * pose[:3, 2]))[::-1]


def accessibility(g, local):
    """沿柄取 21 个截面，估算双指从各方向进入的比例。"""
    handle, head = hammer_vertices(g.model)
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
            path = transfer_path(g, grip["lift"][-1], grip["relative"], release)
            retreat = retreat_path(g, path[-1])
            opening = clearance(g, [path[-1]] * 4, np.linspace(1, 0, 4), stationary=g.support @ release)
            if opening < -0.001:
                continue
            exit_gap = min(opening, clearance(g, retreat, 0., stationary=g.support @ release))
            if exit_gap < -0.001:
                continue
            carry = clearance(g, path, 1., carried=grip["relative"])
            if carry < -0.001:
                continue
            route = grip["path"] + path + retreat[1:]
            length = sum(np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(route, route[1:]))
            minimum = min(grip["feed"], grip["gap"], carry, exit_gap)
            pairs.append(dict(grip=grip, goal_id=i, release=release, rest=rest,
                              rank=(-float(scores[i]), -accessible, -minimum, grip["torque"], length)))
    return sorted(pairs, key=lambda pair: pair["rank"])


def vlm_grip(g, decision):
    """按本轮 VLM 抓姿生成搬放抓取路径，不做候选净空筛选。"""
    mount = decision["execution_pose"]
    pose = transform(mount["mount_pos"], mount["mount_quat"])
    pregrasp = transform(mount["pregrasp_pos"], mount["mount_quat"])
    return dict(candidate_id=decision["candidate_id"], path=approach_path(g.start, pregrasp) + [pose],
                ctrl=mount["gripper_open_ctrl"], relative=np.linalg.solve(pose, g.hammer),
                lift=[pose, shifted(pose, [0, 0, 0.025])])


def targets(g, grip, poses, scores, tried):
    """抓姿固定时，按未尝试优先、网络置信度和柄部可达性对目标排序，不因净空跳过。"""
    pairs = []
    for i, rest in enumerate(poses):
        repeated = any(d < 0.015 and a < np.deg2rad(5)
                       for d, a in (displacement(old["rest"], rest) for old in tried))
        pairs.append(dict(grip=grip, goal_id=i, rest=rest, release=shifted(rest, [0, 0, PLACEMENT_GAP]),
                          rank=(int(repeated), -float(scores[i]), -float(accessibility(g, rest)))))
    return sorted(pairs, key=lambda pair: pair["rank"])


def measured_relative(term):
    return transform(*(v[0].cpu().numpy() for v in term._relative_pose()))


def _transfer(env, g, pair, trace):
    """只通过 mocap 和夹爪执行器搬放，返回实际落点的稳定状态。"""
    term = env.action_manager.get_term("grasp")
    grip = pair["grip"]
    trace.update(candidate_id=grip["candidate_id"], goal_id=pair["goal_id"], rule_rank=pair["rank"],
                 T_SO_release=pair["release"].tolist(), T_SO_rest=pair["rest"].tolist())
    drive(env, grip["path"][1:], grip["ctrl"])
    pose = grip["path"][-1]
    drive(env, [pose], 1., duration=0.5)
    z = float(env.sim.data.xpos[0, term.hammer, 2])
    pose = grip["lift"][-1]
    drive(env, [pose], 1., duration=0.2)
    term._handle_contact(0)
    rise = float(env.sim.data.xpos[0, term.hammer, 2]) - z
    lifted = bool(term.bilateral[0]) and rise > 0.0125
    trace.update(trial_rise=rise, bilateral=bool(term.bilateral[0]))
    status = "trial_failed"
    if lifted:
        relative = measured_relative(term)
        path = transfer_path(g, pose, relative, pair["release"])
        trace["T_GO_trial"] = relative.tolist()
        for pose in [*path[1:-1], shifted(path[-1], [0, 0, 0.025])]:
            drive(env, [pose], 1., speed=0.25)
            term._handle_contact(0)
            if not term.bilateral[0] and not support_contacts(env.sim)[0]:
                return "dropped"
        # 携物旋转后重新测量指间滑移，以此时的相对位姿下放。
        relative = measured_relative(term)
        release = release_pose(g, relative, pair["release"])
        trace.update(T_GO=relative.tolist(), T_WG_release=release.tolist())
        pose = shifted(release, [0, 0, 0.005])
        drive(env, [pose], 1., speed=0.06)
        # 以 0.5 mm 间距经过释放位，支架开始承重即停止下探。
        for step in range(1, 51):
            if support_contacts(env.sim)[0]:
                break
            pose = shifted(release, [0, 0, 0.005 - step * 0.0005])
            drive(env, [pose], 1., duration=DT)
        if not support_contacts(env.sim)[0]:
            return "unsupported"
        status = "placed"
    drive(env, [pose], 0., duration=0.6)
    drive(env, retreat_path(g, pose)[1:], 0.)
    drive(env, [g.home], 0., duration=2.)
    sync_data(env, g.data)
    hammer = g.data.body("hammer_Object")
    stable = _stable_window(env.sim, hammer.xpos.copy(), hammer.xquat.copy())
    if not support_contacts(env.sim)[0]:
        return "dropped"
    return status if stable else "unstable"


def move(env, g, pair, trace):
    status = _transfer(env, g, pair, trace)
    sync_data(env, g.data)
    actual = np.linalg.solve(body_pose(g.data, "support_L_support"), body_pose(g.data, "hammer_Object"))
    distance, angle = displacement(actual, pair["rest"])
    trace.update(T_SO_actual=actual.tolist(), position_error_m=distance, angle_error_rad=angle,
                 contacts=support_relation(env.sim).tolist())
    return status
