"""在独立悬空锤子上回放策略的局部抓姿残差，拍摄闭合末帧。"""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import combine_frame_transforms
from PIL import Image

from generation.actions import (DT, PRE_SWING_MOVE_DURATIONS, apply_local_residual,
                                interpolate_quat, sampled_progress)
from generation.resets import pregrasp_position
from hammer_rl.env_cfg import SCENE, hammer_scene_spec

SUSPENDED_SCENE = Path(__file__).resolve().parents[1] / "assets/suspended_grasp.xml"


def close_gripper(model, data, local_pos, local_quat, residual, open_ctrl):
    hammer = data.body("hammer_Object")
    seed_pos, seed_quat = combine_frame_transforms(
        torch.from_numpy(hammer.xpos[None]), torch.from_numpy(hammer.xquat[None]),
        torch.as_tensor(local_pos[None], dtype=torch.float64),
        torch.as_tensor(local_quat[None], dtype=torch.float64))
    start = pregrasp_position(seed_pos, seed_quat)
    final, final_quat, pregrasp = apply_local_residual(
        seed_pos, seed_quat, torch.as_tensor(residual[None], dtype=torch.float64))

    mocap = model.body("gripper_mount").mocapid[0]
    base = data.joint("gripper_base_free")
    base.qpos[:3] = data.mocap_pos[mocap] = start[0].numpy()
    base.qpos[3:] = data.mocap_quat[mocap] = seed_quat[0].numpy()
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    actuator = model.actuator("gripper_gripper_actuator").id
    segments = ((start, pregrasp, seed_quat, open_ctrl),
                (pregrasp, final, final_quat, open_ctrl),
                (final, final, final_quat, 1.0))
    for duration, (p0, p1, q0, grip) in zip(PRE_SWING_MOVE_DURATIONS, segments):
        ticks = np.arange(1, round(duration / dt) + 1)
        s = torch.from_numpy(sampled_progress(ticks, duration, round(DT / dt)))[:, None]
        positions = (p0 + s * (p1 - p0)).numpy()
        quats = interpolate_quat(q0, final_quat, s).numpy()
        data.ctrl[actuator] = grip
        for pos, quat in zip(positions, quats):
            data.mocap_pos[mocap] = pos
            data.mocap_quat[mocap] = quat
            mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)


def render_grasps(bank, metrics, directory):
    scenes, candidates, residuals = (metrics[key] for key in ("scene_id", "candidate_id", "residual"))
    rows = np.linspace(0, len(scenes) - 1, min(10, len(scenes))).round().astype(int)
    spec = hammer_scene_spec(SUSPENDED_SCENE, float(bank["hammer_head_extra_mass"]))
    source = mujoco.MjModel.from_xml_path(str(SCENE))
    fingers = [source.joint(i) for i in range(source.njnt) if source.joint(i).name.startswith("gripper_hand_")]
    directory.mkdir(parents=True, exist_ok=True)
    index = []
    for row in rows:
        scene, candidate = int(scenes[row]), int(candidates[row])
        spec.geom("hammer_handle").size[:2] = bank["handle_size"][scene]
        model = spec.compile()
        data = mujoco.MjData(model)
        qpos, qvel = bank["qpos"][scene], bank["qvel"][scene]
        for joint in fingers:
            finger = data.joint(joint.name)
            finger.qpos[:] = qpos[joint.qposadr]
            finger.qvel[:] = qvel[joint.dofadr]
        data.act[:] = bank["act"][scene]
        mujoco.mj_forward(model, data)
        close_gripper(model, data, bank["local_pos"][candidate], bank["local_quat"][candidate],
                      residuals[row], bank["open_ctrl"][candidate])
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            for camera in range(model.ncam):
                view = model.camera(camera).name
                filename = f"scene_{scene:04d}_{view}.png"
                renderer.update_scene(data, camera=view)
                Image.fromarray(renderer.render()).save(directory / filename)
                index.append(dict(episode=int(row), scene_id=scene, candidate_id=candidate,
                                  stage="closure_end", view=view, file=filename))
    (directory / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index
