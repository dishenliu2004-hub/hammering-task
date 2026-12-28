"""奖励程序的物理输入。每列对应一个世界，不含人工奖励分数。"""

from functools import partial

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from generation.enclosure import (compute_palm_depth_metrics, compute_palm_force,
                                  op3_slot_depth_score, split_handle_zone_forces)

STAGES = ("closure", "lift", "pre_swing", "strike1", "recovery1", "strike2", "recovery2", "strike3")
SNAPSHOT_FIELDS = {
    "observed": "此阶段已到达且未越过训练早停点，0/1；未到达时该阶段各列为零",
    **{f"{side}_{axis}": f"{side} 指尖 site（distal/tip 交界）在锤子局部坐标系的 {axis} 坐标，m"
       for side in ("narrow", "wide") for axis in "xyz"},
    **{f"{side}_force": f"{side} 指侧与锤柄全部接触槽（OP3 含内连杆）的最大压缩法向力，N，无接触为零"
       for side in ("narrow", "wide")},
    "palm_gap": "抓持截面柄表距夹爪掌面顶面的净距，m（贴靠掌面底座为 0，越浅越大）",
    "center_offset_y": "抓持截面柄心相对两指对称中平面的沿闭合轴偏心距，m（与抓取深度解耦）",
    "palm_force": "夹爪掌面顶面（左右外壳）与锤柄的有效顶靠法向力之和，N",
    "slot_depth_score": "接触槽按深度分档（loop=1.00、proximal=0.85、distal=0.55、tip=0.15）力加权后的弱侧深度分，0–1",
    "deep_force": "双侧深腔区（loop 与 proximal）中较弱侧的最大法向夹持力，N",
    "tip_force": "两侧指尖最外端（tip）的最大法向力，N",
}
OUTCOMES = {
    "lift_height": "抬升末端相对初态的锤子高度增量，m",
    "lift_success": "抬升至少 0.12 m、末端双侧接触且抓抬最大障碍物穿透不超过 0.005 m，0/1",
    "max_penetration": "从预抓到抬升结束，夹爪与支架或桌面的最大穿透深度，m",
    "executed_width_m": "本次执行的闭合前目标开度，m",
    "seat_closure": "闭合末端基座与锤柄持续顶靠，0/1",
    "seat_lift": "抬升末端基座与锤柄持续顶靠，0/1",
    "hit_count": "本次尝试中有效命中的次数",
    "peak_force": "有效命中的最大法向接触力，N",
    "task_success": "三击均有效命中并持有至卸载的任务结果，0/1",
}
SIGNALS = {
    **OUTCOMES,
    "drop": "有效抬升后持续失去双侧接触的事件，0/1",
    "hold_time": "有效抬升后至挥击前保持双侧接触且未掉落的累计秒数",
    "handle_radius": "锤柄可抓区的最大横向半宽，m", "handle_half_length": "锤柄可抓区的轴向半长，m",
    "prior_u": "本轮参考抓持中心的沿柄坐标，以目标柄半长为单位（可选参考量）",
    "prior_sigma": "本轮参考抓持区域宽度，与 prior_u 同单位（可选参考量）",
    **{f"prior_axis_{axis}": f"本轮参考闭合轴在锤子局部系的 {axis} 分量（可选参考量）" for axis in "xyz"},
    **{f"{stage}_{name}": f"{stage} 阶段末端：{meaning}"
       for stage in STAGES for name, meaning in SNAPSHOT_FIELDS.items()},
    **{f"{name}_{i}": f"第 {i} 击：{meaning}" for i in (1, 2, 3) for name, meaning in (
        ("hit", "有效命中标志，0/1"), ("impulse", "有效窗口的法向冲量，N·s"),
        ("strike_force", "有效窗口的平均法向力，N"), ("hit_time", "首次有效命中距尝试开始的秒数，未命中为零"))},
}


class EpisodeSignals:
    def __init__(self, grasp, recipe):
        from .observables import ObservableTracker
        from .program import RewardProgram

        self.program = RewardProgram(recipe, grasp.device)
        self.observables = ObservableTracker(grasp, self.program.observables)
        self.total = torch.zeros_like(grasp.values["task_success"])
        self.diagnostics = {}
        self.snapshots = self.total.new_zeros(grasp.num_envs, len(STAGES), len(SNAPSHOT_FIELDS))
        self.columns = {f"{stage}_{field}": self.snapshots[:, i, j] for i, stage in enumerate(STAGES)
                        for j, field in enumerate(SNAPSHOT_FIELDS)}
        prior = recipe["mapping_prior"]
        constants = dict(prior_u=prior["u_mean_RL"], prior_sigma=prior["u_sigma_RL"],
                         **{f"prior_axis_{axis}": v for axis, v in zip("xyz", prior["closing_axis_O"], strict=True)})
        self.prior = {name: self.total.new_full((), value).expand_as(self.total) for name, value in constants.items()}

    def add_samples(self, grasp):
        strike1 = grasp.swing_start + grasp.swing_len
        recovery1 = grasp.swing_start + grasp.cycle_steps
        ticks = (grasp.closure_end, grasp.lift_end, grasp.swing_start, strike1, recovery1,
                 strike1 + grasp.cycle_steps, recovery1 + grasp.cycle_steps, grasp.swing_end)
        used = set(self.program.input_names)
        steps = np.arange(grasp._env.cfg.decimation + 1)
        for i, (stage, tick) in enumerate(zip(STAGES, ticks, strict=True)):
            if any(f"{stage}_{field}" in used for field in SNAPSHOT_FIELDS):
                grasp.samples.append((steps == tick, partial(self._snapshot, grasp=grasp, index=i)))
        # 自定义可观测量排在动作项自身采样之后，同一子步可读取刚更新的抬升与脱手状态。
        self.observables.add_samples()

    def reset(self, env_ids):
        self.snapshots[env_ids] = 0
        self.observables.reset(env_ids)

    def _snapshot(self, k, *, grasp, index):
        data = grasp._env.sim.data
        origin, quat = data.xpos[:, grasp.hammer], data.xquat[:, grasp.hammer]
        narrow = quat_apply_inverse(quat, data.site_xpos[:, grasp.narrow] - origin)
        wide = quat_apply_inverse(quat, data.site_xpos[:, grasp.wide] - origin)
        contact = grasp._env.scene.sensors["handle_contact"]._compute_data()
        forces = torch.where(contact.found > 0, contact.force[:, :, 0].clamp_min(0), 0.0)
        half = forces.shape[-1] // 2
        zone_max, _ = split_handle_zone_forces(forces)
        slot_depth = op3_slot_depth_score(forces)
        deep_force = zone_max[:, :, :2].amax(-1).amin(-1)
        tip_force = zone_max[:, :, 3].amax(-1)
        seat = grasp._env.scene.sensors["handle_seat_contact"]._compute_data()
        palm_force = compute_palm_force(seat, data, grasp.enclosure_geometry)
        size = grasp.task.bank["handle_size"][grasp.task.scene_id]
        palm_gap, center_offset_y = compute_palm_depth_metrics(
            data, grasp.base, grasp.hammer, grasp.narrow, grasp.wide,
            grasp.enclosure_geometry.support_height, size)
        # 评估回放会越过训练的提前终止点。之后的物理帧不计入奖励观测。
        observed = (torch.ones_like(grasp.dropped) if index < 2 else
                    (grasp.values["lift_success"] > 0) & ~grasp.dropped)
        values = torch.cat((
            observed[:, None], narrow, wide,
            forces[:, :half].amax(-1, keepdim=True), forces[:, half:].amax(-1, keepdim=True),
            palm_gap[:, None], center_offset_y[:, None], palm_force[:, None],
            slot_depth[:, None], deep_force[:, None], tip_force[:, None],
        ), dim=-1)
        grasp._store(self.snapshots[:, index], torch.where(observed[:, None], values, 0.0))

    def read(self, grasp):
        values = grasp.values
        size = grasp.task.bank["handle_size"][grasp.task.scene_id]
        signals = {name: values[name] for name in OUTCOMES}
        signals.update(self.columns)
        signals.update(self.prior)
        signals.update(drop=grasp.dropped.float(), handle_radius=size[:, 0], handle_half_length=size[:, 1],
                       hold_time=grasp.hold_steps * grasp._env.physics_dt * values["lift_success"])
        for i in (1, 2, 3):
            signals[f"hit_{i}"] = grasp.strike_hits[:, i - 1].float()
            signals[f"impulse_{i}"] = grasp.strike_impulse[:, i - 1]
            signals[f"hit_time_{i}"] = grasp.strike_first_hit_step[:, i - 1] * grasp._env.physics_dt
            signals[f"strike_force_{i}"] = values[f"strike_force_{i}"]
        signals.update(self.observables.read())
        return signals
