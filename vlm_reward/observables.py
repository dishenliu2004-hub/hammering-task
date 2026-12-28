"""VLM 自定义可观测量：白名单逐子步原语、事件窗口与时间聚合。

原语只描述通用仿真状态（位姿、速度、接触力、时间），不含任何人工评价。VLM 用原语写逐子步
表达式，选择事件窗口与聚合方式，合成新的回合级符号供 metrics 和 reward 使用。
"""

from functools import cached_property, partial

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from generation.enclosure import (compute_palm_depth_metrics, compute_palm_force,
                                  op3_slot_depth_score, split_handle_zone_forces)

MAX_OBSERVABLES = 15
MAX_EXPRESSION_NODES = 80
PHYSICS_DT = 0.002  # 仅用于给 VLM 的事件时刻说明和配方试算；运行时以环境实际步长为准。
AXES = "xyz"
HAMMER_FRAME = "锤子局部系（原点为锤柄中点，+X 指向柄自由端，+Z 朝平敲击面）"

# 三维原语族：名字 -> (取值类型, 量级上限, 单位, 说明)。分量名为 <族>_x/y/z。
VECTORS = {
    "hammer_pos": ("signed", 1.0, "m", "锤子坐标原点的世界坐标"),
    "hammer_linvel": ("signed", 10.0, "m/s", "锤子坐标原点的世界系线速度"),
    "hammer_angvel": ("signed", 50.0, "rad/s", f"锤子角速度，在{HAMMER_FRAME}中表示"),
    "hammer_axis": ("unit", 1.0, "1", "锤柄 +X 方向在世界系中的单位向量"),
    "hammer_face_normal": ("unit", 1.0, "1", "锤子 +Z（平敲击面朝向）在世界系中的单位向量"),
    "face_pos": ("signed", 1.0, "m", "平敲击面中心的世界坐标"),
    "face_vel": ("signed", 20.0, "m/s", "平敲击面中心的世界系线速度"),
    "head_pos": ("signed", 1.0, "m", "锤头中心的世界坐标"),
    "head_vel": ("signed", 20.0, "m/s", "锤头中心的世界系线速度"),
    "base_pos": ("signed", 1.0, "m", "夹爪基座的世界坐标"),
    "gripper_linvel": ("signed", 10.0, "m/s", "夹爪浮动基座的世界系线速度"),
    "narrow_h": ("signed", 0.5, "m", f"narrow 指尖接触点在{HAMMER_FRAME}中的坐标"),
    "wide_h": ("signed", 0.5, "m", f"wide 指尖接触点在{HAMMER_FRAME}中的坐标"),
    "grip_center_h": ("signed", 0.5, "m", f"两指尖接触点中点在{HAMMER_FRAME}中的坐标"),
    "target_pos": ("signed", 1.0, "m", "目标圆柱测力端面中心的世界坐标"),
    "target_normal": ("unit", 1.0, "1", "目标端面外法向在世界系中的单位向量"),
}
# 标量原语：名字 -> (取值类型, 量级上限, 单位, 说明)。
SCALARS = {
    "t": ("nonneg", 8.0, "s", "距本次尝试开始的时间"),
    "t_window": ("nonneg", 8.0, "s", "距所在窗口起点的时间"),
    "narrow_force": ("nonneg", 2000.0, "N", "narrow 指侧与锤柄全部接触槽（OP3 含内连杆）中的最大压缩法向力"),
    "wide_force": ("nonneg", 2000.0, "N", "wide 指侧与锤柄全部接触槽（OP3 含内连杆）中的最大压缩法向力"),
    "narrow_force_sum": ("nonneg", 5000.0, "N", "narrow 指侧与锤柄全部接触槽的压缩法向力之和"),
    "wide_force_sum": ("nonneg", 5000.0, "N", "wide 指侧与锤柄全部接触槽的压缩法向力之和"),
    "narrow_contacts": ("int", 8, "个", "narrow 指侧与锤柄的有效接触槽数（0–8，OP3 含内连杆）"),
    "wide_contacts": ("int", 8, "个", "wide 指侧与锤柄的有效接触槽数（0–8，OP3 含内连杆）"),
    "narrow_loop_force": ("nonneg", 2000.0, "N", "narrow 侧内连杆（link27，深腔贴掌区）与锤柄的最大压缩法向力"),
    "wide_loop_force": ("nonneg", 2000.0, "N", "wide 侧内连杆（link17，深腔贴掌区）与锤柄的最大压缩法向力"),
    "narrow_proximal_force": ("nonneg", 2000.0, "N", "narrow 侧 proximal 近端指垫与锤柄的最大压缩法向力"),
    "wide_proximal_force": ("nonneg", 2000.0, "N", "wide 侧 proximal 近端指垫与锤柄的最大压缩法向力"),
    "narrow_distal_force": ("nonneg", 2000.0, "N", "narrow 侧 distal 中远端指垫与锤柄的最大压缩法向力"),
    "wide_distal_force": ("nonneg", 2000.0, "N", "wide 侧 distal 中远端指垫与锤柄的最大压缩法向力"),
    "narrow_tip_force": ("nonneg", 2000.0, "N", "narrow 侧 tip 指尖最外端与锤柄的最大压缩法向力"),
    "wide_tip_force": ("nonneg", 2000.0, "N", "wide 侧 tip 指尖最外端与锤柄的最大压缩法向力"),
    "palm_gap": ("nonneg", 0.5, "m", "抓持截面柄表距夹爪掌面顶面的净距，贴靠掌面底座为 0，越浅越大"),
    "center_offset_y": ("nonneg", 0.5, "m", "抓持截面柄心相对两指对称中平面的沿闭合轴偏心距，与抓取深度解耦"),
    "palm_force": ("nonneg", 2000.0, "N", "夹爪掌面顶面（左右外壳）与锤柄的有效顶靠法向力之和"),
    "slot_depth_score": ("nonneg", 1.0, "1", "接触槽按深度分档（loop=1.00、proximal=0.85、distal=0.55、tip=0.15）力加权后的弱侧深度分"),
    "bilateral": ("flag", 1, "0/1", "两侧手指同时与锤柄有效接触"),
    "head_force": ("nonneg", 5000.0, "N", "锤头压向目标端面的法向压缩力（沿端面外法向反向投影）"),
    "head_touching": ("flag", 1, "0/1", "锤头与目标端盖存在接触"),
    "endface_touch": ("nonneg", 5000.0, "N", "目标端面触觉传感器读数"),
    "driver_q": ("signed", 2.0, "rad 或 m", "夹爪主动关节位置，随开合单调变化"),
    "grip_actuator_force": ("signed", 500.0, "N 或 N·m", "夹爪执行器当前输出力"),
    "alive": ("flag", 1, "0/1", "尚未越过训练早停点：抬升结束前恒为 1，之后要求有效抬升且未脱手"),
    "dropped": ("flag", 1, "0/1", "已锁存脱手"),
    "returning": ("flag", 1, "0/1", "第三击卸载完成后进入撤离阶段"),
}
PRIMITIVES = {
    **{f"{name}_{axis}": f"{desc}的 {axis} 分量，{unit}"
       for name, (_, _, unit, desc) in VECTORS.items() for axis in AXES},
    **{name: f"{desc}，{unit}" for name, (_, _, unit, desc) in SCALARS.items()},
}
PRIMITIVE_RANGES = {
    **{f"{name}_{axis}": (kind, name if kind == "unit" else hi)
       for name, (kind, hi, _, _) in VECTORS.items() for axis in AXES},
    **{name: (kind, hi) for name, (kind, hi, _, _) in SCALARS.items()},
}
EVENT_MEANINGS = {
    "attempt_start": "尝试开始",
    "closure_start": "进给到抓姿、开始闭合",
    "closure_end": "闭合结束",
    "lift_end": "抬升结束（判定有效抬升）",
    "transport_end": "搬运并旋转到挥击起点",
    "pre_swing_end": "挥击前保持结束",
    "strike1_start": "第 1 击挥击开始（同 pre_swing_end）",
    "strike1_end": "第 1 击挥击轨迹结束，随后恢复",
    "strike2_start": "第 2 击挥击开始（第 1 次恢复结束）",
    "strike2_end": "第 2 击挥击轨迹结束，随后恢复",
    "strike3_start": "第 3 击挥击开始（第 2 次恢复结束）",
    "strike3_end": "第 3 击挥击轨迹结束，随后卸载",
    "unload_end": "卸载判定时窗结束",
}
REDUCES = {
    "last": "窗口内最后一个有效子步的值",
    "first": "窗口内第一个有效子步的值",
    "max": "有效子步最大值",
    "min": "有效子步最小值",
    "mean": "有效子步均值",
    "sum": "有效子步求和",
    "integral": "∑ 值 × 物理步长，单位为表达式单位 × s",
    "range": "有效子步最大值 − 最小值",
    "time_of_max": "取得最大值的时刻，距窗口起点 s",
    "first_true_time": "表达式首次非零的时刻，距窗口起点 s；从未非零时取 default",
    "true_duration": "表达式非零的累计时长，s",
}
TIME_REDUCES = ("time_of_max", "first_true_time", "true_duration")


def _event_ticks(closure_start, closure_end, lift_end, transport_end, swing_start, swing_len, cycle, unload_end):
    ticks = dict(attempt_start=0, closure_start=closure_start, closure_end=closure_end, lift_end=lift_end,
                 transport_end=transport_end, pre_swing_end=swing_start)
    for i in range(3):
        start = swing_start + i * cycle
        ticks[f"strike{i + 1}_start"] = start
        ticks[f"strike{i + 1}_end"] = start + swing_len
    ticks["unload_end"] = unload_end
    return {name: int(ticks[name]) for name in EVENT_MEANINGS}


def event_ticks(physics_dt=PHYSICS_DT, unload_time=0.5, recover_time=0.5):
    """按动作项的固定时序计算各事件所在的物理子步，供说明与试算使用。"""
    from generation.actions import PRE_SWING_MOVE_DURATIONS, _attempt_timing, swing_schedule

    ends = np.cumsum([round(duration / physics_dt) for duration in PRE_SWING_MOVE_DURATIONS])
    *_, steps, substeps = swing_schedule(physics_dt)
    swing_len = steps * substeps
    swing_start, recovery_steps, _, unload_end, _ = _attempt_timing(physics_dt, swing_len, unload_time, recover_time)
    return _event_ticks(ends[1], ends[2], ends[3], ends[4], swing_start, swing_len,
                        swing_len + recovery_steps, unload_end)


def runtime_event_ticks(grasp):
    from generation.actions import PRE_SWING_HOLD_DURATION

    transport_end = grasp.swing_start - round(PRE_SWING_HOLD_DURATION / grasp._env.physics_dt)
    return _event_ticks(grasp.closure_start, grasp.closure_end, grasp.lift_end, transport_end,
                        grasp.swing_start, grasp.swing_len, grasp.cycle_steps, grasp.unload_end)


EVENT_TICKS = event_ticks()
EVENTS = {name: f"{meaning}，约 {EVENT_TICKS[name] * PHYSICS_DT:.3f} s" for name, meaning in EVENT_MEANINGS.items()}


def observable_context():
    """随奖励设计和反思请求发给 VLM 的可观测量目录。"""
    return dict(primitives=PRIMITIVES, events=EVENTS, reduces=REDUCES,
                observable_limits=dict(max_observables=MAX_OBSERVABLES,
                                       max_expression_nodes=MAX_EXPRESSION_NODES,
                                       physics_dt_s=PHYSICS_DT))


class _State:
    """单个物理子步的原语读数；同一子步内共享中间量，只计算被引用的原语。"""

    def __init__(self, tracker, k, start):
        self.tracker, self.grasp = tracker, tracker.grasp
        self.data = self.grasp._env.sim.data
        self.ticks = k if torch.is_tensor(k) else torch.tensor(k, device=self.grasp.device)
        self.start = start

    def get(self, name):
        if name in SCALARS:
            value = getattr(self, name)
        else:
            family, axis = name.rsplit("_", 1)
            value = self.vector(family)[:, AXES.index(axis)]
        return value.float().expand(self.grasp.num_envs)

    def vector(self, family):
        cache = vars(self).setdefault("_vectors", {})
        if family not in cache:
            cache[family] = getattr(self, f"_{family}")
        return cache[family]

    # 刚体与 site 读数。
    @cached_property
    def quat(self):
        return self.data.xquat[:, self.grasp.hammer]

    @cached_property
    def _hammer_pos(self):
        return self.data.xpos[:, self.grasp.hammer]

    @cached_property
    def _hammer_qvel(self):
        adr = self.tracker.hammer_vadr
        return self.data.qvel[:, adr:adr + 6]

    @cached_property
    def _hammer_linvel(self):
        return self._hammer_qvel[:, :3]

    @cached_property
    def _hammer_angvel(self):
        return self._hammer_qvel[:, 3:]

    def _axis(self, index):
        unit = torch.zeros_like(self._hammer_pos)
        unit[:, index] = 1
        return quat_apply(self.quat, unit)

    @cached_property
    def _hammer_axis(self):
        return self._axis(0)

    @cached_property
    def _hammer_face_normal(self):
        return self._axis(2)

    def _site(self, site):
        return self.data.site_xpos[:, site]

    def _point_velocity(self, point):
        omega = quat_apply(self.quat, self._hammer_angvel)
        return self._hammer_linvel + torch.cross(omega, point - self._hammer_pos, dim=-1)

    @cached_property
    def _face_pos(self):
        return self._site(self.tracker.face)

    @cached_property
    def _face_vel(self):
        return self._point_velocity(self._face_pos)

    @cached_property
    def _head_pos(self):
        return self._site(self.tracker.head)

    @cached_property
    def _head_vel(self):
        return self._point_velocity(self._head_pos)

    @cached_property
    def _base_pos(self):
        return self.data.xpos[:, self.grasp.base]

    @cached_property
    def _gripper_linvel(self):
        adr = self.grasp.task.base_vadr
        return self.data.qvel[:, adr:adr + 3]

    def _hammer_frame(self, site):
        return quat_apply_inverse(self.quat, self._site(site) - self._hammer_pos)

    @cached_property
    def _narrow_h(self):
        return self._hammer_frame(self.grasp.narrow)

    @cached_property
    def _wide_h(self):
        return self._hammer_frame(self.grasp.wide)

    @cached_property
    def _grip_center_h(self):
        return (self._narrow_h + self._wide_h) / 2

    @cached_property
    def _target_pos(self):
        return self._site(self.grasp.target)

    @cached_property
    def _target_normal(self):
        return self.data.site_xmat[:, self.grasp.target].reshape(-1, 3, 3)[:, :, 2]

    # 时间与状态。
    @property
    def t(self):
        return self.ticks * self.tracker.dt

    @property
    def t_window(self):
        return (self.ticks - self.start) * self.tracker.dt

    @property
    def alive(self):
        grasp = self.grasp
        return (self.ticks <= grasp.lift_end) | ((grasp.values["lift_success"] > 0) & ~grasp.dropped)

    @property
    def dropped(self):
        return self.grasp.dropped

    @property
    def returning(self):
        return self.grasp.returning

    @property
    def driver_q(self):
        return self.data.qpos[:, self.tracker.driver]

    @property
    def grip_actuator_force(self):
        return self.data.actuator_force[:, self.grasp.actuator]

    # 接触。handle_contact 前半槽属于 narrow 侧，后半槽属于 wide 侧（旧夹爪 6+6，OP3 含内连杆 8+8）。
    def _sensor(self, name):
        # mjlab 传感器的 .data 是 Python 层的逐步缓存。训练图把各采样录入不同的 capture_if 分支，
        # 缓存只在首个访问分支里重算；该分支未执行时本分支会读到过期数据。这里直接从当前 sensordata 提取。
        return self.grasp._env.scene.sensors[name]._compute_data()

    @cached_property
    def _handle(self):
        contact = self._sensor("handle_contact")
        force = torch.where(contact.found > 0, contact.force[:, :, 0].clamp_min(0), 0.0)
        return force, (contact.found > 0) & (contact.force[:, :, 0] > 0), force.shape[-1] // 2

    @cached_property
    def _handle_zones(self):
        return split_handle_zone_forces(self._handle[0])[0]

    @cached_property
    def _palm_depth(self):
        grasp = self.grasp
        size = grasp.task.bank["handle_size"][grasp.task.scene_id]
        return compute_palm_depth_metrics(
            self.data, grasp.base, grasp.hammer, grasp.narrow, grasp.wide,
            grasp.enclosure_geometry.support_height, size)

    @property
    def narrow_force(self):
        force, _, half = self._handle
        return force[:, :half].amax(-1)

    @property
    def wide_force(self):
        force, _, half = self._handle
        return force[:, half:].amax(-1)

    @property
    def narrow_force_sum(self):
        force, _, half = self._handle
        return force[:, :half].sum(-1)

    @property
    def wide_force_sum(self):
        force, _, half = self._handle
        return force[:, half:].sum(-1)

    @property
    def narrow_contacts(self):
        _, valid, half = self._handle
        return valid[:, :half].sum(-1)

    @property
    def wide_contacts(self):
        _, valid, half = self._handle
        return valid[:, half:].sum(-1)

    @property
    def narrow_loop_force(self):
        return self._handle_zones[:, 0, 0]

    @property
    def wide_loop_force(self):
        return self._handle_zones[:, 1, 0]

    @property
    def narrow_proximal_force(self):
        return self._handle_zones[:, 0, 1]

    @property
    def wide_proximal_force(self):
        return self._handle_zones[:, 1, 1]

    @property
    def narrow_distal_force(self):
        return self._handle_zones[:, 0, 2]

    @property
    def wide_distal_force(self):
        return self._handle_zones[:, 1, 2]

    @property
    def narrow_tip_force(self):
        return self._handle_zones[:, 0, 3]

    @property
    def wide_tip_force(self):
        return self._handle_zones[:, 1, 3]

    @property
    def palm_gap(self):
        return self._palm_depth[0]

    @property
    def center_offset_y(self):
        return self._palm_depth[1]

    @property
    def palm_force(self):
        return compute_palm_force(self._sensor("handle_seat_contact"), self.data, self.grasp.enclosure_geometry)

    @property
    def slot_depth_score(self):
        return op3_slot_depth_score(self._handle[0])

    @property
    def bilateral(self):
        _, valid, half = self._handle
        return valid[:, :half].any(-1) & valid[:, half:].any(-1)

    @cached_property
    def _head_contact(self):
        return self._sensor("head_contact")

    @property
    def head_force(self):
        contact = self._head_contact
        force = (-(contact.force[:, 0] * self._target_normal).sum(-1)).clamp_min(0)
        return torch.where(contact.found[:, 0] > 0, force, 0.0)

    @property
    def head_touching(self):
        return self._head_contact.found[:, 0] > 0

    @property
    def endface_touch(self):
        return self.data.sensordata[:, self.grasp.touch_address]


def reduce_step(reduce, value, aux, count, v, t_window, dt):
    """单个有效子步的聚合更新，返回新的 (value, aux)。全部为逐元素张量运算，可录入 CUDA Graph。"""
    first = count == 0
    true = (v != 0).float()
    if reduce == "last":
        return v, aux
    if reduce == "first":
        return torch.where(first, v, value), aux
    if reduce == "max":
        return torch.where(first, v, torch.maximum(value, v)), aux
    if reduce == "min":
        return torch.where(first, v, torch.minimum(value, v)), aux
    if reduce == "mean":
        total = aux + v
        return total / (count + 1), total
    if reduce == "sum":
        return value + v, aux
    if reduce == "integral":
        return value + v * dt, aux
    if reduce == "range":
        return torch.where(first, v, torch.maximum(value, v)), torch.where(first, v, torch.minimum(aux, v))
    if reduce == "time_of_max":
        better = first | (v > aux)
        return torch.where(better, t_window, value), torch.where(better, v, aux)
    if reduce == "first_true_time":
        return torch.where((true > 0) & (aux == 0), t_window, value), torch.maximum(aux, true)
    if reduce == "true_duration":
        return value + true * dt, aux
    raise ValueError(f"未知聚合 {reduce}")


def finalize(reduce, value, aux, count, default):
    """把累加器转换为回合级读数，以及表示窗口内是否采到有效子步的 observed。"""
    observed = count > 0
    valid = observed & (aux > 0) if reduce == "first_true_time" else observed
    result = value - aux if reduce == "range" else value
    return torch.where(valid, result, torch.full_like(result, default)), observed.float()


class ObservableTracker:
    """在动作项的子步调度中累计 VLM 自定义可观测量。累加器在图捕获前分配，写入遵守训练图的世界掩码。"""

    def __init__(self, grasp, program):
        from mujoco import mjtJoint

        from generation.grippers import GRIPPERS

        env, model = grasp._env, grasp._env.sim.mj_model
        self.grasp, self.program = grasp, program
        self.dt = env.physics_dt
        self.value = torch.zeros((grasp.num_envs, len(program.specs)), device=grasp.device)
        self.aux = torch.zeros_like(self.value)
        self.count = torch.zeros_like(self.value)
        joint = int(model.body_jntadr[grasp.hammer])
        if joint < 0 or model.jnt_type[joint] != mjtJoint.mjJNT_FREE:
            raise ValueError("锤子刚体必须由自由关节驱动")
        self.hammer_vadr = int(model.jnt_dofadr[joint])
        self.face = model.site("hammer_strike_face_center").id
        self.head = model.site("hammer_head_center").id
        self.driver = int(model.joint(f"gripper_{GRIPPERS[env.cfg.gripper].driver}").qposadr[0])
        self.ticks = runtime_event_ticks(grasp)

    def add_samples(self):
        grasp = self.grasp
        if not self.program.groups:
            return
        steps = np.arange(grasp._env.cfg.decimation + 1)
        for group in self.program.groups:
            start, end = self.ticks[group.start], self.ticks[group.end]
            grasp.samples.append(((start < steps) & (steps <= end), partial(self._sample, group=group, start=start)))

    def _sample(self, k, *, group, start):
        grasp = self.grasp
        state = _State(self, k, start)
        values = group.module({name: state.get(name) for name in group.inputs})
        alive = state.alive.expand(grasp.num_envs)
        t_window = state.t_window.float().expand(grasp.num_envs)
        for index, reduce, v in zip(group.indices, group.reduces, values, strict=True):
            v = torch.nan_to_num(v.float().expand(grasp.num_envs), nan=0.0, posinf=1e6, neginf=-1e6)
            value, aux, count = self.value[:, index], self.aux[:, index], self.count[:, index]
            new_value, new_aux = reduce_step(reduce, value, aux, count, v, t_window, self.dt)
            grasp._store(value, torch.where(alive, new_value, value))
            grasp._store(aux, torch.where(alive, new_aux, aux))
            grasp._store(count, count + alive.float())

    def reset(self, env_ids):
        for buffer in (self.value, self.aux, self.count):
            buffer[env_ids] = 0

    def read(self):
        signals = {}
        for index, spec in enumerate(self.program.specs):
            name = spec["name"]
            signals[name], signals[f"{name}_observed"] = finalize(
                spec["reduce"], self.value[:, index], self.aux[:, index], self.count[:, index], float(spec["default"]))
        return signals
