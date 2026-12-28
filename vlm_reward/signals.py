"""奖励程序的物理输入。每列对应一个世界，不含人工奖励分数。"""

from functools import partial

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

STAGES = ("closure", "lift", "pre_swing", "strike1", "recovery1", "strike2", "recovery2", "strike3")
SNAPSHOT_FIELDS = {
    "observed": "此阶段已到达且未越过训练早停点，0/1；未到达时该阶段各列为零",
    **{f"{side}_{axis}": f"{side} 指尖 site 在锤子局部坐标系的 {axis} 坐标，m"
       for side in ("narrow", "wide") for axis in "xyz"},
    **{f"{side}_force": f"{side} 指侧与锤柄接触槽的最大压缩法向力，N，无接触为零"
       for side in ("narrow", "wide")},
}
OUTCOMES = {
    "lift_height": "抬升末端相对初态的锤子高度增量，m",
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
        contact = grasp._env.scene.sensors["handle_contact"].data
        forces = torch.where(contact.found > 0, contact.force[:, :, 0].clamp_min(0), 0.0)
        # 评估回放会越过训练的提前终止点。之后的物理帧不计入奖励观测。
        observed = (torch.ones_like(grasp.dropped) if index < 2 else
                    (grasp.values["lift_success"] > 0) & ~grasp.dropped)
        values = torch.cat((observed[:, None], narrow, wide,
                            forces[:, :6].amax(-1, keepdim=True), forces[:, 6:].amax(-1, keepdim=True)), dim=-1)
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
