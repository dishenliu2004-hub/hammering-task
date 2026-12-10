"""离线按锤子碰撞网格采样稳定位姿，缓存场景初态、视觉观测及 AnyGrasp 候选。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from mjlab.sim import Simulation, SimulationCfg
from scipy.spatial.transform import Rotation

from generation.grasp_hammer import generate_grasps, candidate_to_mount
from generation.hammer_generate import (hammer_scene_spec, settle_placement, sync_data,
    support_contacts, SCENE, STABILITY_DURATION, STABILITY_INTERVAL, STABILITY_POSITION,
    STABILITY_ROTATION_DEG, FLAT_STRIKE_FACE_DOWN)
from generation.hammer_geometry import HANDLE_VISUAL, handle_size
from hammer_rl.env_cfg import hammer_mujoco_cfg
from generation.resets import STATE_FIELDS, restore_scene_state

def restore_bank(sim, bank, indices):
    """恢复与 reset_scene 相同的完整缓存状态。"""
    sim.reset()
    restore_scene_state(sim.data, slice(None), bank, indices)
    sim.forward()


def bank_simulation(bank, indices, device="cuda:0"):
    spec = hammer_scene_spec(SCENE, float(bank["hammer_head_extra_mass"]))
    model = spec.compile()
    # 与 generation.hammer_generate.create_simulation 使用相同的物理设置。
    cfg = SimulationCfg(nconmax=128, njmax=1024, mujoco=hammer_mujoco_cfg(model.opt))
    sim = Simulation(len(indices), cfg, model=model, device=device)
    restore_bank(sim, bank, indices)
    return sim


def _stable_window(simulation, position, quaternion):
    """整个观察窗口相对同一初态检查位姿和 GPU 有效支架接触。"""
    hammer = simulation.mj_model.body("hammer_Object").id
    rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
    stride = round(STABILITY_INTERVAL / simulation.mj_model.opt.timestep)
    for sample_index in range(round(STABILITY_DURATION / STABILITY_INTERVAL) + 1):
        if sample_index:
            for _ in range(stride):
                simulation.step()
        simulation.forward()
        current_pos = simulation.data.xpos[0, hammer].cpu().numpy()
        current_quat = simulation.data.xquat[0, hammer].cpu().numpy()
        displacement = np.linalg.norm(current_pos - position)
        current_rotation = Rotation.from_quat(current_quat[[1, 2, 3, 0]])
        angle = (rotation.inv() * current_rotation).magnitude()
        if (displacement > STABILITY_POSITION or angle > np.deg2rad(STABILITY_ROTATION_DEG)
                or not support_contacts(simulation)[0]):
            return False
    return True


def create_scene(rng, hammer_head_extra_mass=0.0, placement=4):
    model = hammer_scene_spec(SCENE, hammer_head_extra_mass).compile()
    data = mujoco.MjData(model)
    while True:
        simulation = settle_placement(model, data, rng, placement)
        if _stable_window(simulation, data.body("hammer_Object").xpos.copy(),
                          data.body("hammer_Object").xquat.copy()):
            simulation.data.time[:] = 0
            sync_data(simulation, data)
            return model, data, simulation
        del simulation


def prepare_scene(rng, test_set, hammer_head_extra_mass=0.0, placement=4):
    from visualization.camera_rgb_pointcloud import CameraRGBPointCloud

    while True:
        model, data, simulation = create_scene(rng, hammer_head_extra_mass, placement)
        # S 是最终准备保存的完整状态；复核只推进重建后的单环境仿真。
        bank = {name: getattr(data, name).copy()[None] for name in STATE_FIELDS}
        bank.update(hammer_pos=data.body("hammer_Object").xpos.copy()[None],
                    hammer_quat=data.body("hammer_Object").xquat.copy()[None],
                    hammer_head_extra_mass=np.asarray(hammer_head_extra_mass))
        device = simulation.device
        del simulation
        indices = np.array([0])
        simulation = bank_simulation(bank, indices, device=device)
        if not _stable_window(simulation, bank["hammer_pos"][0], bank["hammer_quat"][0]):
            del simulation
            continue
        # 回到同一个 S 后才采图；不保存复核推进后的末态。
        restore_bank(simulation, bank, indices)
        sync_data(simulation, data)
        camera = CameraRGBPointCloud(model)
        camera.renderer.update_scene(data, camera=camera.camera)
        camera.renderer.enable_segmentation_rendering()
        segmentation = camera.renderer.render()[::4, ::4]
        camera.renderer.disable_segmentation_rendering()
        # 与相机点云同分辨率：仅接纳锤柄存在可见像素的场景。
        if np.any((segmentation[..., 0] == model.geom(HANDLE_VISUAL).id)
                  & (segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)):
            break
        camera.close()
        del simulation
    sample = capture_scene_state(model, data)
    sample["source_type"] = np.int64(0 if placement == FLAT_STRIKE_FACE_DOWN else placement)
    captured, frame = capture_observation(data, camera)
    sample.update(captured)
    del simulation
    grasps, _ = generate_grasps(model, data, frame, convert_first=False, apply_nms=not test_set)
    return sample, prepare_candidates(grasps, sample, 30 if test_set else 1)


def capture_scene_state(model, data):
    """实时入口与离线准备共用的场景参数和完整物理初态。"""
    sample = {name: getattr(data, name).copy() for name in STATE_FIELDS}
    sample.update(handle_size=handle_size(model),
                  hammer_pos=data.body("hammer_Object").xpos.copy(),
                  hammer_quat=data.body("hammer_Object").xquat.copy(),
                  target_pos=data.site("cylinder_endface_force_frame").xpos.copy(),
                  target_quat=data.body("cylinder_sensing_endcap").xquat.copy(),
                  support_pos=data.body("support_L_support").xpos.copy(),
                  support_quat=data.body("support_L_support").xquat.copy())
    return sample


def capture_observation(data, camera, *, rgb_path=None, close_camera=True):
    """沿用原相机的采集顺序、深度分辨率及相机参数。"""
    frame = camera.capture(data)
    if rgb_path is not None:
        from PIL import Image
        Image.fromarray(frame["rgb"]).save(rgb_path)
    depth = camera.renderer.render()[::8, ::8].copy()
    depth[(depth <= 0) | (depth >= camera.far)] = 0
    captured = dict(depth=depth[None].astype(np.float32),
                    camera_pos=frame["camera_pos"],
                    camera_quat=Rotation.from_matrix(frame["camera_rot"]).as_quat()[[3, 0, 1, 2]],
                    intrinsics=np.array([camera.focal / 8, camera.focal / 8,
                                         (camera.width - 1) / 16, (camera.height - 1) / 16]))
    if close_camera:
        camera.close()
    return captured, frame


def prepare_candidates(grasps, sample, candidates_per_scene):
    object_rot = Rotation.from_quat(sample["hammer_quat"][[1, 2, 3, 0]])
    candidates = []
    for i in range(min(candidates_per_scene, len(grasps["scores"]))):
        pose = candidate_to_mount(grasps, i, extra_depth=0.03)
        rotation = Rotation.from_quat(pose["mount_quat"][[1, 2, 3, 0]])
        candidates.append(dict(
            local_pos=object_rot.inv().apply(pose["mount_pos"] - sample["hammer_pos"]),
            local_quat=(object_rot.inv() * rotation).as_quat()[[3, 0, 1, 2]],
            open_ctrl=pose["gripper_open_ctrl"],
            mount_pos=pose["mount_pos"], mount_quat=pose["mount_quat"],
            **{name: grasps[name][i] for name in grasps}))
    return candidates


def export_scene_context(data_file, scene_index, output):
    """从既有 bank 恢复一个初态，导出原分辨率 RGB、现有深度和物理摘要。"""
    from visualization.camera_rgb_pointcloud import CameraRGBPointCloud

    with np.load(data_file) as bank:
        model = hammer_scene_spec(SCENE, float(bank["hammer_head_extra_mass"])).compile()
        data = mujoco.MjData(model)
        for name in STATE_FIELDS:
            getattr(data, name)[:] = bank[name][scene_index]
    mujoco.mj_forward(model, data)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rgb_path = output.with_suffix(".rgb.png")
    depth_path = output.with_suffix(".depth.npy")
    camera = CameraRGBPointCloud(model)
    observation, _ = capture_observation(data, camera, rgb_path=rgb_path)
    depth = observation.pop("depth")[0]
    np.save(depth_path, depth)
    context = dict(task_id="hammer", profile_id="default", scene_id=scene_index,
        data_file=str(Path(data_file).resolve()), rgb=rgb_path.name, depth=depth_path.name,
        depth_unit="m", depth_invalid=0, width=depth.shape[1], height=depth.shape[0],
        rgb_width=camera.width, rgb_height=camera.height,
        rgb_intrinsics=(observation["intrinsics"] * 8).tolist(),
        camera_frame="optical: x right, y down, z forward",
        **{key: value.tolist() for key, value in observation.items()},
        physics=dict(handle_size=handle_size(model).tolist(),
            tool_mass_kg=float(model.body("hammer_Object").mass[0]),
            tool_inertia_kg_m2=model.body("hammer_Object").inertia.tolist(),
            handle_friction=model.geom("hammer_handle001").friction.tolist(),
            tool_pos=data.body("hammer_Object").xpos.tolist(),
            tool_quat_wxyz=data.body("hammer_Object").xquat.tolist(),
            target_pos=data.site("cylinder_endface_force_frame").xpos.tolist(),
            trajectory="single 6D grasp, lift, fixed three-strike trajectory, unload"))
    output.write_text(json.dumps(context, indent=2) + "\n")
    print(f"scene context: {output.resolve()}")


def _prepare_scene_task(index, seed, test_set, hammer_head_extra_mass, placements):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    try:
        placement = int(placements[index])
        if placement == 0 and index % 2:
            placement = FLAT_STRIKE_FACE_DOWN
        return prepare_scene(rng, test_set, hammer_head_extra_mass, placement)
    except Exception as error:
        raise RuntimeError(f"准备场景失败：scene={index}, seed={seed}\n{error}") from error


def stratified_split(sources, seed):
    rng = np.random.default_rng(seed)
    split = np.zeros(len(sources), dtype=np.int64)
    for source in np.unique(sources):
        indices = rng.permutation(np.flatnonzero(sources == source))
        split[indices[:round(len(indices) / 6)]] = 1
    return split


def bank_arrays(scenes, candidates, offsets):
    arrays = {key: np.stack([sample[key] for sample in scenes]) for key in scenes[0]}
    arrays.update({key: np.stack([sample[key] for sample in candidates]) for key in candidates[0]})
    arrays["offsets"] = np.asarray(offsets, dtype=np.int64)
    return arrays


def _save_bank(output, sample, candidates, previous, split, hammer_head_extra_mass):
    arrays = bank_arrays([sample], candidates, [0, len(candidates)])
    if previous is not None:
        offsets = arrays.pop("offsets")
        arrays = {key: np.concatenate((previous[key], values)) for key, values in arrays.items()}
        saved_offsets = previous["offsets"]
        arrays["offsets"] = np.concatenate((saved_offsets, saved_offsets[-1] + offsets[1:]))
        split = np.concatenate((previous["split"], split[len(saved_offsets) - 1:]))
    num_scenes = len(arrays["offsets"]) - 1
    arrays.update(split=split[:num_scenes], hammer_head_extra_mass=np.array(hammer_head_extra_mass))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / output.name
        np.savez_compressed(pending, **arrays)
        pending.replace(output)
    print(f"saved {output.resolve()}: {num_scenes} scenes, {arrays['offsets'][-1]} candidates")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="输出路径，默认按普通/测试模式选择")
    parser.add_argument("--resume", action="store_true", help="从输出数据集的下一场景继续生成")
    parser.add_argument("--test-set", action="store_true",
                        help="独立生成 150 个测试场景，忽略三个场景数量参数，不再划分，"
                             "每场景最多保留 30 个最高分抓姿")
    parser.add_argument("--num-scenes", type=int, default=300)
    parser.add_argument("--legacy-per-placement", type=int, default=60)
    parser.add_argument("--random-scenes", type=int, default=60)
    parser.add_argument("--seed", type=int, help="随机种子，普通模式默认 42，测试模式默认 43")
    parser.add_argument("--workers", type=int, default=1, help="场景生成进程数（默认串行）")
    parser.add_argument("--hammer-head-extra-mass", type=float, default=0.0)
    parser.add_argument("--scene-context", type=Path, help="仅从既有 bank 导出离线场景上下文")
    parser.add_argument("--data-file", type=Path)
    parser.add_argument("--scene-index", type=int, default=0)
    args = parser.parse_args()
    if args.scene_context is not None:
        export_scene_context(args.data_file, args.scene_index, args.scene_context)
        return
    if args.seed is None:
        args.seed = 43 if args.test_set else 42
    if args.output is None:
        args.output = ("weight/hammer_rl/test_bank_ab_128.npz" if args.test_set
                       else "weight/hammer_rl/reset_bank_ab_256.npz")
    output = Path(args.output)
    if not output.name.endswith(".npz"):
        output = output.with_name(output.name + ".npz")
    if args.test_set:
        args.num_scenes = 150
        placements = np.repeat(np.arange(5), 30)
    else:
        placements = np.repeat(np.arange(5), [args.legacy_per_placement] * 4 + [args.random_scenes])
    previous, start = None, 0
    if args.resume:
        with np.load(output) as bank:
            previous = dict(bank)
        start = len(previous["offsets"]) - 1
    if start >= args.num_scenes:
        return
    split = (np.ones(args.num_scenes, dtype=np.int64) if args.test_set
             else stratified_split(placements, args.seed))
    task = partial(_prepare_scene_task, seed=args.seed, test_set=args.test_set,
                   hammer_head_extra_mass=args.hammer_head_extra_mass, placements=placements)
    indices = range(start, args.num_scenes)
    with (ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"))
          if args.workers > 1 else nullcontext()) as executor:
        results = executor.map(task, indices) if executor is not None else map(task, indices)
        for index, (sample, candidates) in enumerate(results, start):
            previous = _save_bank(output, sample, candidates, previous, split, args.hammer_head_extra_mass)
            print(f"scene {index}: candidates={len(candidates)}", flush=True)


if __name__ == "__main__":
    main()
