"""原场景抓取起点的 reset 和冻结观测。"""

from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul

from .grasp_hammer import op3_steady_table
from .grippers import GRIPPERS, OMNIPICKER, OP3, PREGRASP_DISTANCE

STATE_FIELDS = ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "eq_active",
                "qfrc_applied", "xfrc_applied", "qacc_warmstart")
FINGER_GEOMS = tuple(f"gripper_hand_{side}_fingertip_{part}"
                     for side in ("narrow", "wide") for part in ("proximal", "distal", "tip"))
OP3_HANDLE_GEOMS = tuple(
    f"gripper_hand_{side}_{part}"
    for side in ("narrow", "wide")
    for part in ("loop_collision", "fingertip_proximal", "fingertip_distal", "fingertip_tip")
)


def initialize_task(env):
    """仅在环境构造时加载一次；reset 事件与动作项共享持久 seed buffer。"""
    with np.load(env.cfg.data_file) as source:
        offsets, scores = source["offsets"], source["scores"]
        best_candidate = torch.tensor([start + scores[start:end].argmax()
            for start, end in zip(offsets[:-1], offsets[1:])], device=env.device)
        bank = {key: torch.as_tensor(value, device=env.device,
                  dtype=torch.float32 if value.dtype.kind == "f" else None)
                for key, value in source.items()}
    model = env.sim.mj_model
    ids = torch.arange(env.num_envs, device=env.device)
    scene_mask = (bank["split"] == (env.cfg.split == "eval")) | (env.cfg.split == "all")
    scene_mask &= bank["hammer_model_id"] == env.cfg.hammer_model_id
    task = SimpleNamespace(bank=bank, best_candidate=best_candidate, scene_id=ids * 0, candidate_id=ids * 0,
        env_ids=ids, place_gripper=torch.ones_like(ids, dtype=torch.bool),
        seed_pos=torch.zeros((env.num_envs, 3), device=env.device),
        seed_quat=torch.zeros((env.num_envs, 4), device=env.device),
        open_ctrl=torch.zeros(env.num_envs, device=env.device),
        sampling_weights=scene_mask.float(),
        selection=None, hammer_id=model.body("hammer_Object").id,
        head_center=model.site("hammer_head_center").pos.copy(),
        mocap_id=int(model.body_mocapid[model.body("gripper_mount").id]),
        base_qadr=int(model.joint("gripper_base_free").qposadr[0]),
        base_vadr=int(model.joint("gripper_base_free").dofadr[0]),
        finger_ids=torch.tensor([model.geom(name).id for name in FINGER_GEOMS], device=env.device),
        nominal_mass=torch.as_tensor(model.body_mass.copy(), dtype=torch.float32, device=env.device),
        nominal_inertia=torch.as_tensor(model.body_inertia.copy(), dtype=torch.float32, device=env.device),
        nominal_friction=torch.as_tensor(model.geom_friction.copy(), dtype=torch.float32, device=env.device))
    if env.cfg.gripper == OMNIPICKER:
        task.spring_joint_ids = torch.tensor([model.joint(f"gripper_hand_{side}2_joint").id
                                              for side in ("narrow", "wide")], device=env.device)
        task.nominal_stiffness = torch.as_tensor(model.jnt_stiffness.copy(), dtype=torch.float32, device=env.device)
    else:
        actuator = model.actuator("gripper_gripper_actuator").id
        task.actuator_id = actuator
        task.actuator_actadr = int(model.actuator_actadr[actuator])
        task.op3_widths, task.op3_states = (
            torch.as_tensor(a, dtype=torch.float32, device=env.device) for a in op3_steady_table())
        # 旧缓存的控制量来自进给末帧标定，按原始候选开度换算为当前稳态控制量。
        bank["open_ctrl"] = op3_opening(task, bank["widths"])[0]
    joints = [model.joint(f"gripper_{name}") for name in GRIPPERS[env.cfg.gripper].joints]
    task.finger_qadr = torch.tensor([int(j.qposadr[0]) for j in joints], device=env.device)
    task.finger_vadr = torch.tensor([int(j.dofadr[0]) for j in joints], device=env.device)
    env.hammer = task
    # 构造 observation manager 时只需确定维度；第一次 reset 才写真实初始观测。
    # 34 个公共字段和 37 个特权字段，另加每个手指关节的位置、速度。
    task.privileged = torch.zeros((env.num_envs, 34 + 2 * len(joints) + 37), device=env.device)


@requires_model_fields("geom_friction", "body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_physics(env, env_ids):
    task, model = env.hammer, env.sim.model
    if env_ids is None:  # startup 事件作用于全部世界。
        env_ids = torch.arange(env.num_envs, device=env.device)
    count, body = len(env_ids), task.hammer_id
    scale = torch.empty((count, 1), device=env.device).uniform_(*env.cfg.mass_range)
    model.body_mass[env_ids, body] = task.nominal_mass[body] * scale[:, 0]
    model.body_inertia[env_ids, body] = task.nominal_inertia[body] * scale
    friction = torch.empty((count, 1, 1), device=env.device).uniform_(*env.cfg.friction_range)
    model.geom_friction[env_ids[:, None], task.finger_ids] = task.nominal_friction[task.finger_ids] * friction
    return env_ids


@requires_model_fields("geom_friction", "body_mass", "body_inertia", "jnt_stiffness", recompute=RecomputeLevel.set_const)
def randomize_omnipicker_physics(env, env_ids):
    env_ids = randomize_physics(env, env_ids)
    task, model = env.hammer, env.sim.model
    spring_scale = torch.empty((len(env_ids), 1), device=env.device).uniform_(*env.cfg.spring_stiffness_range)
    model.jnt_stiffness[env_ids[:, None], task.spring_joint_ids] = (
        task.nominal_stiffness[task.spring_joint_ids] * spring_scale)


def pregrasp_position(position, quaternion):
    approach = torch.zeros_like(position)
    approach[:, 2] = 1
    return position - PREGRASP_DISTANCE * quat_apply(quaternion, approach)


def public_observation(seed_pos, seed_quat, widths, open_ctrl, *, finger_pos, finger_vel,
                       camera_pos, camera_quat, intrinsics, target_pos, target_quat):
    """构造特权观测中的公开字段。"""
    pregrasp = pregrasp_position(seed_pos, seed_quat)
    return torch.cat((seed_pos, seed_quat, widths[:, None], open_ctrl[:, None],
        pregrasp, seed_quat, finger_pos, finger_vel, camera_pos, camera_quat, intrinsics,
        target_pos, target_quat), dim=-1)


def op3_opening(task, width):
    widths, states = task.op3_widths, task.op3_states
    upper = torch.searchsorted(widths, width)
    lower = upper - 1
    weight = (width - widths[lower]) / (widths[upper] - widths[lower])
    state = torch.lerp(states[lower], states[upper], weight[:, None])
    return state[:, 0], state[:, 1:4], state[:, 4:]


def candidate_observations(env, env_ids, candidate):
    """env_ids 可重复，用同一决策前场景批量计算不同候选，不绑定状态。"""
    task = env.hammer
    bank = task.bank
    scene = task.scene_id[env_ids]
    # 使用同条缓存的实际世界初态，避免在 forward 之前读取旧 xpos。
    object_pos, object_quat = bank["hammer_pos"][scene], bank["hammer_quat"][scene]
    seed_pos = object_pos + quat_apply(object_quat, bank["local_pos"][candidate])
    seed_quat = quat_mul(object_quat, bank["local_quat"][candidate])
    if env.cfg.gripper == OP3:
        _, _, finger_pos = op3_opening(task, bank["widths"][candidate])
        finger_vel = torch.zeros_like(finger_pos)
    else:
        finger_pos = bank["qpos"][scene[:, None], task.finger_qadr]
        finger_vel = bank["qvel"][scene[:, None], task.finger_vadr]
    return _initial_observations(env, env_ids, candidate, seed_pos, seed_quat,
        object_pos, object_quat, finger_pos, finger_vel)


def _initial_observations(env, env_ids, candidate, seed_pos, seed_quat,
                          object_pos, object_quat, finger_pos, finger_vel):
    task, model = env.hammer, env.sim.model
    bank, count = task.bank, len(env_ids)
    scene = task.scene_id[env_ids]
    public = public_observation(seed_pos, seed_quat, bank["widths"][candidate],
        bank["open_ctrl"][candidate],
        finger_pos=finger_pos, finger_vel=finger_vel,
        **{key: bank[key][scene] for key in
           ("camera_pos", "camera_quat", "intrinsics", "target_pos", "target_quat")})
    # 所有量冻结于本次决策前；不包含执行后的评分。
    head_offset = object_pos.new_tensor(task.head_center).expand_as(object_pos)
    support_size = torch.tensor([0.42, 0.20, 0.37], device=env.device).expand(count, -1)
    mass = (model.body_mass[env_ids, task.hammer_id] if env.cfg.randomize_physics else
            task.nominal_mass[task.hammer_id].expand(count))
    inertia = (model.body_inertia[env_ids, task.hammer_id] if env.cfg.randomize_physics else
               task.nominal_inertia[task.hammer_id].expand(count, -1))
    friction = (model.geom_friction[env_ids[:, None], task.finger_ids, 0] if env.cfg.randomize_physics else
                task.nominal_friction[task.finger_ids, 0].expand(count, -1))
    privileged = torch.cat((public, object_pos, object_quat,
        quat_apply_inverse(seed_quat, object_pos - seed_pos),
        quat_mul(quat_conjugate(seed_quat), object_quat),
        object_pos + quat_apply(object_quat, head_offset),
        bank["support_pos"][scene], bank["support_quat"][scene], support_size,
        mass[:, None], inertia, friction), dim=-1)
    return TensorDict({"privileged": privileged}, batch_size=[count])


def place_pregrasp(env, env_ids, pregrasp, quat, fingers):
    task, data = env.hammer, env.sim.data
    data.mocap_pos[env_ids, task.mocap_id] = pregrasp
    data.mocap_quat[env_ids, task.mocap_id] = quat
    qadr, vadr = task.base_qadr, task.base_vadr
    data.qpos[env_ids, qadr:qadr + 3] = pregrasp
    data.qpos[env_ids, qadr + 3:qadr + 7] = quat
    data.qvel[env_ids, vadr:vadr + 6] = 0
    data.qpos[env_ids[:, None], task.finger_qadr] = fingers
    if env.cfg.gripper == OP3:
        data.qvel[env_ids[:, None], task.finger_vadr] = 0
        data.act[env_ids, task.actuator_actadr] = task.open_ctrl[env_ids]
        data.ctrl[env_ids, task.actuator_id] = task.open_ctrl[env_ids]
    else:
        scene = task.scene_id[env_ids]
        data.qvel[env_ids[:, None], task.finger_vadr] = task.bank["qvel"][scene[:, None], task.finger_vadr]


def bind_candidates(env, env_ids, candidate, *, place_gripper=True):
    """绑定决策前候选及完整夹爪初态，沿用场景和物理随机化参数。"""
    task = env.hammer
    obs = candidate_observations(env, env_ids, candidate)
    initial = obs["privileged"]
    seed_pos, seed_quat, pregrasp = initial[:, :3], initial[:, 3:7], initial[:, 9:12]
    task.candidate_id[env_ids] = candidate
    task.seed_pos[env_ids], task.seed_quat[env_ids] = seed_pos, seed_quat
    task.open_ctrl[env_ids] = initial[:, 8]
    task.privileged[env_ids] = initial
    task.place_gripper[env_ids] = place_gripper
    if place_gripper:
        place_pregrasp(env, env_ids, pregrasp, seed_quat, initial[:, 16:16 + len(task.finger_qadr)])
    return obs


def restore_scene_state(data, env_ids, bank, scene_ids):
    for name in STATE_FIELDS:
        target = getattr(data, name)
        target[env_ids] = torch.as_tensor(bank[name][scene_ids], dtype=target.dtype, device=target.device)
    data.time[env_ids] = 0


def reset_scene(env, env_ids):
    task = env.hammer
    bank, count = task.bank, len(env_ids)
    if task.selection is None:
        scene = torch.multinomial(task.sampling_weights, count, replacement=True)
        candidate = task.best_candidate[scene]
    else:
        scene, candidate = task.selection
        scene, candidate = scene[env_ids], candidate[env_ids]
    task.scene_id[env_ids] = scene
    restore_start(env, env_ids, candidate)


def restore_start(env, env_ids, candidate):
    """从已选场景恢复物理初态，沿用该次 reset 的候选和随机化参数。"""
    task = env.hammer
    restore_scene_state(env.sim.data, env_ids, task.bank, task.scene_id[env_ids])
    bind_candidates(env, env_ids, candidate)
