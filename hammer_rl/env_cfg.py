"""原场景、一次尝试的 MDP，以及集中配置的初始实现约定。"""

from dataclasses import dataclass
from functools import partial
import json
import math
from pathlib import Path

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactSensorCfg, ContactMatch
from mjlab.sim import MujocoCfg, SimulationCfg

from generation.grippers import GRIPPERS, OMNIPICKER, OP3
from generation.hammer_generate import SCENE, hammer_scene_spec
from generation.hammer_geometry import HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY
from generation.measurements import measured_value
from generation.actions import SHAPING_SCORES, GraspResidualActionCfg, attempt_substeps, collect_attempt
from generation import observations, rewards, resets, terminations, curriculum


@dataclass(kw_only=True)
class HammerEnvCfg(ManagerBasedRlEnvCfg):
    data_file: str = "weight/hammer_rl/reset_bank_ab_256.npz"
    gripper: str = OMNIPICKER
    hammer_model_id: int = 1
    split: str = "train"
    reward_recipe: dict | None = None
    record_shaping_scores: bool = True

    randomize_physics: bool = False
    # 质量/惯量、指面摩擦与扭簧刚度相对名义值的随机倍率。
    mass_range: tuple = (0.9, 1.1)
    friction_range: tuple = (0.8, 1.2)
    spring_stiffness_range: tuple = (0.8, 1.2)

    lift_threshold: float = 0.12  # 有效抬升高度，m
    penetration_threshold: float = 0.005  # 抓取至抬升结束允许的最大障碍物穿透，m
    distance_ref: float = 0.315  # 距离归一化尺度，m
    stability_position_scale: float = 0.015  # 相对平移尺度，m
    stability_rotation_scale: float = math.pi / 36  # 相对旋转尺度，5°
    impact_window_s: float = 0.04  # 首次有效命中后的冲量积分窗口，s
    force_ref_n: float = 10.0  # 三次力度奖励的参考力，N


def hammer_mujoco_cfg(opt):
    return MujocoCfg(
        timestep=opt.timestep,
        integrator=mujoco.mjtIntegrator(opt.integrator).name.removeprefix("mjINT_").lower(),
        cone="elliptic",
        jacobian=mujoco.mjtJacobian(opt.jacobian).name.removeprefix("mjJAC_").lower(),
        solver=mujoco.mjtSolver(opt.solver).name.removeprefix("mjSOL_").lower(),
        impratio=opt.impratio, iterations=opt.iterations, tolerance=opt.tolerance,
        ls_iterations=opt.ls_iterations, ls_tolerance=opt.ls_tolerance,
        ccd_iterations=opt.ccd_iterations, gravity=tuple(opt.gravity), disableflags=("multiccd",))


def _attach_scene(spec: mujoco.MjSpec, scene, hammer_head_extra_mass, hammer_model_id) -> None:
    source = hammer_scene_spec(scene, hammer_head_extra_mass, hammer_model_id)
    source.compile()
    spec.modelname = source.modelname
    spec.option = source.option
    spec.visual = source.visual
    spec.stat = source.stat
    spec.attach(source, prefix="", frame=spec.worldbody.add_frame())


def make_env_cfg(hammer_head_extra_mass=0.0, *, data_file="weight/hammer_rl/reset_bank_ab_256.npz",
                 gripper=OMNIPICKER, hammer_model_id=1, num_envs=128, split="train", seed=42,
                 training=True, reward_recipe=None, record_shaping_scores=False) -> HammerEnvCfg:
    # 使用所选夹爪和锤子场景的物理步长。
    scene = GRIPPERS[gripper].scene
    model = hammer_scene_spec(scene, hammer_head_extra_mass, hammer_model_id).compile()
    opt = model.opt
    action = GraspResidualActionCfg(entity_name="gripper_mount")
    if gripper == OP3:
        action.rotation_scale = 2 * math.pi / 3
    # 一个环境 step 完成一次抓取和敲击尝试。
    decimation = attempt_substeps(
        opt.timestep, action.unload_time, action.recover_time)

    # 只有旧版回勾包络需要逐点采样掌面与锤子的法向力。
    palm = ()
    if gripper == OMNIPICKER:
        palm = (ContactSensorCfg(name="palm_contact",
            primary=ContactMatch(mode="geom", pattern=("gripper_base_collision_part1", "gripper_base_collision_part2")),
            secondary=ContactMatch(mode="subtree", pattern="hammer_Object"),
            fields=("found", "force"), reduce="none", num_slots=128),)
    sensors = (
        # 指面与锤柄接触：抓持判定。OP3 纳入双侧内闭环连杆（loop_collision）以支持贴掌深腔包夹。
        ContactSensorCfg(name="handle_contact",
            primary=ContactMatch(mode="geom",
                pattern=resets.OP3_HANDLE_GEOMS if gripper == OP3 else resets.FINGER_GEOMS),
            secondary=ContactMatch(mode="body", pattern=HANDLE_COLLISION_BODY),
            fields=("found", "force"), reduce="maxforce", num_slots=2),
        *palm,
        # 锤柄在基座前端支撑面的有效顶靠（左右外壳对称覆盖，总槽数保持 128）。
        ContactSensorCfg(name="handle_seat_contact",
            primary=ContactMatch(mode="geom", pattern=("gripper_base_collision_part1", "gripper_base_collision_part2")),
            secondary=ContactMatch(mode="body", pattern=HANDLE_COLLISION_BODY),
            fields=("found", "force", "pos", "normal"), reduce="none", num_slots=64),
        # 锤头与端盖合力：有效敲击评分。
        ContactSensorCfg(name="head_contact",
            primary=ContactMatch(mode="body", pattern=HEAD_COLLISION_BODY),
            secondary=ContactMatch(mode="geom", pattern="cylinder_cylinder_endface_collision"),
            fields=("found", "force"), reduce="netforce"),
        ContactSensorCfg(name="obstacle_contact",
            primary=ContactMatch(mode="body", pattern=("support_L_support", "table")),
            secondary=ContactMatch(mode="subtree", pattern="gripper_dynamic_base"),
            fields=("dist",), reduce="mindist", num_slots=1),
    )

    physics = resets.randomize_omnipicker_physics if gripper == OMNIPICKER else resets.randomize_physics
    events = {
        "physics": EventTermCfg(func=physics, mode="startup" if training else "reset"),
        "scene": EventTermCfg(func=resets.reset_scene, mode="reset"),
    }

    loaded_recipe = json.loads(Path(reward_recipe).read_text()) if reward_recipe is not None else None
    if loaded_recipe is not None:
        from vlm_reward.program import last_reward, program_reward

        reward_terms = {"vlm": RewardTermCfg(func=program_reward, weight=1.0)}
    else:
        reward_terms = {name: RewardTermCfg(func=rewards.score, weight=weight, params={"name": name})
                        for name, weight in zip(("capture", "lift_progress", "lift_success", "grasp_before_swing",
                            "wrap", "orientation", "distance", "stability", "force",
                            "hit_progress", "recovery_hold", "task_success", "drop"),
                            (2, 3, 10, 5, 3, 2, 5, 30, 20, 30, 20, 100, -30))}

    cfg = HammerEnvCfg(data_file=str(data_file), split=split, seed=seed, randomize_physics=True,
        gripper=gripper, hammer_model_id=hammer_model_id,
        reward_recipe=loaded_recipe, record_shaping_scores=loaded_recipe is None or record_shaping_scores,
        scene=SceneCfg(num_envs=num_envs, sensors=sensors,
            spec_fn=partial(_attach_scene, scene=scene, hammer_head_extra_mass=hammer_head_extra_mass,
                            hammer_model_id=hammer_model_id)),
        sim=SimulationCfg(nconmax=128, njmax=1024, contact_sensor_maxmatch=128,
                          mujoco=hammer_mujoco_cfg(opt)),
        decimation=decimation, episode_length_s=decimation * opt.timestep,
        # 单次尝试结束即 terminal，奖励不乘 dt。
        auto_reset=True, is_finite_horizon=True, scale_rewards_by_dt=False,
        actions={"grasp": action}, events=events,
        observations={
            "privileged": ObservationGroupCfg(terms={"initial": ObservationTermCfg(func=observations.privileged)}),
        },
        rewards=reward_terms,
        terminations={"attempt_complete": TerminationTermCfg(func=terminations.attempt_complete)},
        # 子步收集快照和平均力，回合末记录最终指标。
        metrics={"collect": MetricsTermCfg(func=collect_attempt, per_substep=True),
                 **{name: MetricsTermCfg(func=measured_value, params={"name": name}, reduce="last")
                    for name in ("capture", "lift_progress", "lift_success", "wrap", "orientation", "distance", "stability", "force",
                        "impact_impulse", "task_success", "drop", "max_penetration", "executed_width_m",
                        "translation_drift", "rotation_drift", "mean_force", "valid_strike",
                        "lift_height", "grasp_before_swing", "hold_fraction",
                        "seat_closure", "seat_lift", "seat_before_swing", "peak_force",
                        "hit_progress", "recovery_hold", "hit_count",
                        "strike_force_1", "strike_force_2", "strike_force_3")}},
        # 仅训练启用逐场景 SGS。
        curriculum={"scene_sgs": CurriculumTermCfg(func=curriculum.SceneSgsCurriculum,
                                                   params=curriculum.SGS_PARAMS.copy())}
                   if training else {},
    )
    if loaded_recipe is not None:
        if not cfg.record_shaping_scores:
            for name in SHAPING_SCORES:
                del cfg.metrics[name]
        cfg.metrics["vlm"] = MetricsTermCfg(func=last_reward, reduce="last")
    return cfg
