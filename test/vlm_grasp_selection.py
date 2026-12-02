"""独立测试 VLM / VLM + 检索先验的深度图抓姿调整，并从本地结果回放。

cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer

export MUJOCO_GL=osmesa
export MPLBACKEND=Agg

read -r -p '请输入 VLM API 基地址：' OPENAI_BASE_URL

read -r -s -p '请输入 VLM API Key：' OPENAI_API_KEY

printf '\n'

export OPENAI_BASE_URL OPENAI_API_KEY

python test/vlm_grasp_selection.py run \
  --mode both \
  --data-file weight/hammer_rl/test_bank_v1_128.npz \
  --knowledge data/prior_dataset/test_001/prior_knowledge.jsonl \
  --config vlm_reward/configs/vlm.yaml \
  --episodes 0 \
  --top-k 3 \
  --num-envs 16 \
  --device cuda:0 \
  --seed 42 \
  --output-dir "weight/hammer_rl/vlm_grasp_test/depth_refine_$(date +%Y%m%d_%H%M%S)"

"""

import argparse
from contextlib import ExitStack
import csv
import json
from os.path import commonprefix
from pathlib import Path
import shutil
import sys
import time

import mujoco
import numpy as np
import torch
import yaml
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.recorder_manager import RecorderTermCfg
from mjlab.rl import RslRlVecEnvWrapper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generation.actions import DT
from generation.grasp_hammer import candidate_to_mount
from generation.observations import sync_data
from hammer_rl.collection import HammerCollectionEnv, candidate_batches
from hammer_rl.env_cfg import hammer_scene_spec, make_env_cfg, SCENE
from hammer_rl.evaluate import _TerminalMetrics
from hammer_rl.prepare import export_scene_context
from mapping.omnipicker_adapter import home_gripper_reference, load_gripper_home
from vlm_prior_dataset.adapters.hammer import _model_geometry, _rotation, _tool_frame
from vlm_prior_dataset.extract import _round_numbers
from vlm_prior_dataset.features import NORMALIZED_GEOMETRY, extract_features, pose, relative_pose
from vlm_prior_dataset.retrieve import retrieve_priors
from vlm_prior_dataset.schema import NUMBER, VECTOR, array_schema, object_schema
from vlm_reward.api_client import design
from vlm_reward.rgbd_context import rgbd_inputs


MODES = ("vlm", "vlm_prior")
SUMMARY_METRICS = (("lift_success", "lift_success_percent", 100.0),
                   ("grasp_before_swing", "grasp_before_swing_percent", 100.0),
                   ("valid_strike", "valid_strike_percent", 100.0),
                   ("task_success", "task_success_percent", 100.0),
                   ("mean_force", "mean_force_N", 1.0))
PROMPT = """你是本项目 OmniPicker 夹爪的锤子抓姿调整器。
根据唯一一张初始深度伪彩图、depth_camera 相机标定和 anygrasp_candidates 中的全部候选，
选择一个来源 candidate_id，并调整其位置、旋转、宽度或深度，得到适合抓住锤柄、
稳定抬升并完成固定三次敲击轨迹的完整抓姿。场景判断依据相机视野内的深度信息。
anygrasp_candidates 的 fields 是共用表头，rows 每行按 fields 顺序提供一个候选的全部字段值。
candidate_id 使用该列中的全局编号，不是 rows 行号；输入浮点数采用六位有效数字。
所有位置、宽度和深度单位为米。深度色标、无效值和分辨率见 depth_camera。
相机光学坐标为 x 向右、y 向下、z 向前；intrinsics 为 [fx, fy, cx, cy]。
像素 (u,v) 的米制深度 z 对应 p_camera=[(u-cx)*z/fx,(v-cy)*z/fy,z]，
p_world=R_camera*p_camera+camera_pos；R_camera 来自 wxyz 顺序的 camera_quat，
已经是光学相机到世界的旋转，不再翻转坐标轴。
输入与输出的 AnyGrasp translations、rotations 均沿用同一个世界坐标系。
translations 是 AnyGrasp 原始平移参考点，rotations 是右手正交旋转矩阵，
列 0 是接近方向，列 1 是开口方向，列 2 是两者的叉积。
候选 mount_pose_world 是世界坐标下的夹爪基座目标位姿，局部 +Z 为接近轴；
mount_pose_tool、planned_grasp_center_tool_m、approach_axis_tool、closing_axis_tool
仍是工具局部坐标下的辅助信息，位姿四元数采用 xyzw，不得将局部坐标直接当作世界坐标输出。
planned_grasp_center_tool_m 是计划中心而非实测接触点；grasp_region_s 从功能端到自由端。
候选的局部残差字段描述原候选，不限制本次调整。
候选 mount 位姿和计划中心已包含 depths 及额外 0.03 米深入量；
返回的 depths 仅为调整后的 AnyGrasp 原始深度，不预加这 0.03 米。
执行端会统一完成开度标定、TCP 到基座转换，并且只叠加一次额外深入量。
结合深度图中的锤柄、支架空间、接近及闭合方向、持握稳定性和敲击需求判断。
如果输入含 retrieved_priors，读取完整记录，结合适用条件、局限及验证状态指导调整。
其中 supporting_episode_ids、counterexample_episode_ids 和 generation.analyzed_episode_ids
采用 {prefix, suffixes} 表示，每个原始编号由 prefix 与对应 suffix 拼接还原。
返回来源 candidate_id、最终绝对抓姿 translations、rotations、widths、depths，
以及不超过40字符的中文短句 reason，仅说明主要选择或调整依据，不逐候选比较或展开推导。
返回的浮点数最多保留4位小数，去掉多余尾零；candidate_id 保持整数。
只输出单行紧凑 JSON，不添加说明文字或 Markdown。
"""


def compact_ids(ids):
    """用公共前缀和后缀保留完整历史编号。"""
    prefix = commonprefix(ids)
    return dict(prefix=prefix, suffixes=[item[len(prefix):] for item in ids])


def scene_context(bank, scene_id, model, profile, gripper):
    """用缓存初态和现有几何/特征接口组装决策前信息。"""
    body_rotation = _rotation(bank["hammer_quat"][scene_id])
    tool_rotation = body_rotation * _tool_frame(profile)
    tool_position = (bank["hammer_pos"][scene_id]
                     + body_rotation.apply(profile["tool_frame"]["origin_body_local_m"]))
    tool_world = pose(tool_position, tool_rotation)
    support_world = pose(bank["support_pos"][scene_id], _rotation(bank["support_quat"][scene_id]))
    geometry, frame = _model_geometry(model, bank["handle_size"][scene_id], profile, gripper)
    tool = dict(tool_id=profile["tool_id"], tool_family=profile["tool_family"],
                graspable_part_type=profile["graspable_part"]["type"],
                geometry_features=geometry, tool_frame=frame)
    scene = dict(scene_id=scene_id, tool_pose_world=tool_world, support_pose_world=support_world,
                 tool_pose_in_support_frame=relative_pose(support_world, tool_world),
                 target_pose_world=pose(bank["target_pos"][scene_id], _rotation(bank["target_quat"][scene_id])),
                 support_geometry=dict(normal_local=profile["support_frame"]["normal_local"], parts=[
                     dict(size_m=model.geom(name).size.tolist(),
                          pose_support=pose(model.geom(name).pos, _rotation(model.geom(name).quat)))
                     for name in profile["support_frame"]["model_geoms"]]))
    candidates = []
    start, end = bank["offsets"][scene_id:scene_id + 2]
    for candidate_id in range(int(start), int(end)):
        raw = {key: bank[key][candidate_id].tolist()
               for key in ("translations", "rotations", "depths", "widths", "scores")}
        mount_position = bank["hammer_pos"][scene_id] + body_rotation.apply(bank["local_pos"][candidate_id])
        mount_rotation = body_rotation * _rotation(bank["local_quat"][candidate_id])
        mount_world = pose(mount_position, mount_rotation)
        center = (bank["translations"][candidate_id]
                  + (bank["depths"][candidate_id] + profile["gripper_profile"]["candidate_extra_depth_m"])
                  * bank["rotations"][candidate_id, :, 0])
        grasp = dict(planned_grasp_center_tool_m=tool_rotation.inv().apply(center - tool_position).tolist(),
                     approach_axis_tool=tool_rotation.inv().apply(mount_rotation.apply([0, 0, 1])).tolist(),
                     closing_axis_tool=tool_rotation.inv().apply(mount_rotation.apply(gripper["closing_axis"])).tolist(),
                     delta_translation_local_m=[0.0] * 3, delta_rotation_axis_angle_local_rad=[0.0] * 3)
        features = extract_features(dict(tool=tool, scene=scene, grasp=grasp, outcome={}), profile)
        candidates.append(dict(candidate_id=candidate_id, candidate_index=candidate_id - int(start),
                               **raw, mount_pose_world=mount_world,
                               mount_pose_tool=relative_pose(tool_world, mount_world),
                               gripper_open_ctrl=float(bank["open_ctrl"][candidate_id]),
                               **grasp, **{key: features[key] for key in (
                                   "grasp_region_s", "grasp_region_s_unclipped", "grasp_to_functional_end_distance")}))
    geometry.update({key: features[key] for key in NORMALIZED_GEOMETRY})
    return dict(task_family=profile["task_family"], tool=tool, scene=scene,
                gripper_profile=profile["gripper_profile"]["id"],
                candidate_extra_depth_m=profile["gripper_profile"]["candidate_extra_depth_m"],
                pose_quaternion_order="xyzw", anygrasp_candidates=candidates)


def execution_cfg(saved, data_file, num_envs):
    cfg = make_env_cfg(saved["hammer_head_extra_mass"], data_file=str(data_file), stage="teacher",
                       num_envs=num_envs, split="eval", seed=saved["seed"], training=False)
    cfg.randomize_physics = False
    cfg.events.pop("physics")
    cfg.visual_noise = False
    return cfg


def bind_grasp(env, decisions):
    """将已转换的最终抓姿绑定到现有执行器；后续动作使用零残差。"""
    for field, key in (("seed_pos", "mount_pos"), ("seed_quat", "mount_quat"),
                       ("open_ctrl", "gripper_open_ctrl")):
        buffer = getattr(env.hammer, field)
        buffer[:] = torch.tensor([item["execution_pose"][key] for item in decisions],
                                 dtype=buffer.dtype, device=env.device)


def evaluate(saved, data_file, decisions, device, directory):
    cfg = execution_cfg(saved, data_file, min(saved["num_envs"], len(decisions)))
    cfg.recorders["terminal"] = RecorderTermCfg(func=_TerminalMetrics)
    env = HammerCollectionEnv(cfg, device=device)
    rows = []
    try:
        wrapper = RslRlVecEnvWrapper(env)
        env.seed(saved["seed"])
        pairs = [(item["scene_id"], item["candidate_id"]) for item in decisions]
        for first, _ in candidate_batches(env, pairs, len(pairs)):
            batch = [decisions[i % len(decisions)] for i in range(first, first + env.num_envs)]
            with torch.no_grad():
                bind_grasp(env, batch)
                actions = torch.tensor([item["action"] for item in batch], device=env.device)
                _, reward, _, _ = wrapper.step(actions)
                metrics = env.recorder_manager.get_term("terminal").values
            for i, item in enumerate(batch[:len(decisions) - first]):
                rows.append(dict(scene_id=item["scene_id"], candidate_id=item["candidate_id"],
                                 reward=float(reward[i]),
                                 **{key: float(value[i]) for key, value in metrics.items()}))
            print(f"{directory.name}: evaluated {len(rows)}/{len(decisions)}", flush=True)
    finally:
        env.close()
    np.savez(directory / "metrics.npz", **{key: np.array([row[key] for row in rows]) for key in rows[0]})
    return dict(mode=directory.name, scenes=len(rows), **{
        column: float(np.mean([row[metric] for row in rows])) * scale
        for metric, column, scale in SUMMARY_METRICS})


def run(args):
    import matplotlib
    matplotlib.use("Agg")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_file = output / "test_bank.npz"
    shutil.copy2(args.data_file, data_file)
    with np.load(data_file) as source:
        bank = dict(source)
    scenes = np.flatnonzero(bank["split"] == 1).tolist()
    scenes = scenes[:args.episodes] if args.episodes else scenes
    modes = MODES if args.mode == "both" else (args.mode,)
    config = yaml.safe_load(args.config.read_text())
    config = {key: config[key] for key in ("model", "max_output_tokens")}
    saved = dict(source_data_file=str(args.data_file.resolve()), data_file=data_file.name,
                 knowledge_file=str(args.knowledge.resolve()), model_config=config, prompt=PROMPT,
                 modes=modes, scene_ids=scenes, top_k=args.top_k, num_envs=args.num_envs,
                 seed=args.seed, hammer_head_extra_mass=float(bank["hammer_head_extra_mass"]),
                 randomize_physics=False, visual_noise=False, stage="teacher", split="eval")
    (output / "run_config.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n")
    profile = json.loads((ROOT / "vlm_prior_dataset/profiles/hammer.json").read_text())
    model = hammer_scene_spec(SCENE, saved["hammer_head_extra_mass"]).compile()
    _, home = load_gripper_home(ROOT / profile["gripper_profile"]["model_xml"])
    reference, _ = home_gripper_reference(home)
    tips = np.array([home.site(name).xpos for name in profile["gripper_profile"]["contact_sites"]])
    gripper = dict(closing_axis=reference[:, 0], max_aperture_m=float(np.linalg.norm(tips[1] - tips[0])))
    decisions = {mode: [] for mode in modes}
    with ExitStack() as stack:
        streams = {}
        for mode in modes:
            directory = output / mode
            directory.mkdir(parents=True, exist_ok=True)
            streams[mode] = stack.enter_context((directory / "decisions.jsonl").open("w", encoding="utf-8"))
        for scene_id in scenes:
            scene_file = output / "scenes" / f"scene_{scene_id:04d}.json"
            export_scene_context(data_file, scene_id, scene_file)
            visual = json.loads(scene_file.read_text())
            depth = bank["depth"][scene_id, 0]
            np.save(scene_file.parent / visual["depth"], depth)
            visual.update(**{key: bank[key][scene_id].tolist() for key in
                             ("camera_pos", "camera_quat", "intrinsics")})
            visual["camera_quaternion_order"] = "wxyz"
            visual["rgb_intrinsics"] = (bank["intrinsics"][scene_id] * 8).tolist()
            visual, images = rgbd_inputs(visual, scene_file.parent, (0.1, 2.0))
            images = images[1:]
            scene_file.write_text(json.dumps(visual, ensure_ascii=False, indent=2) + "\n")
            context = scene_context(bank, scene_id, model, profile, gripper)
            candidates = context["anygrasp_candidates"]
            fields = list(candidates[0])
            depth_camera = {key: visual[key] for key in (
                "width", "height", "intrinsics", "camera_pos", "camera_quat",
                "camera_quaternion_order", "camera_frame", "depth_unit", "depth_invalid", "depth_visualization")}
            schema = object_schema(candidate_id=dict(type="integer", enum=[item["candidate_id"] for item in candidates]),
                                   translations=VECTOR, rotations=array_schema(VECTOR, 3), widths=NUMBER, depths=NUMBER,
                                   reason=dict(type="string", maxLength=40))
            for mode in modes:
                request = _round_numbers(dict(anygrasp_candidates=dict(
                    fields=fields, rows=[[item[key] for key in fields] for item in candidates]),
                    depth_camera=depth_camera))
                priors = (retrieve_priors(context, args.knowledge, top_k=args.top_k)["retrieved_priors"]
                          if mode == "vlm_prior" else [])
                if mode == "vlm_prior":
                    request["retrieved_priors"] = _round_numbers(priors)
                    for prior in request["retrieved_priors"]:
                        for key in ("supporting_episode_ids", "counterexample_episode_ids"):
                            prior[key] = compact_ids(prior[key])
                        prior["generation"]["analyzed_episode_ids"] = compact_ids(prior["generation"]["analyzed_episode_ids"])
                (output / mode / scene_file.with_suffix(".input.json").name).write_text(
                    json.dumps(request, ensure_ascii=False, indent=2) + "\n")
                result, response_id = design(config, PROMPT, request, images, schema=schema, name="grasp_selection")
                candidate = candidates[result["candidate_id"] - int(bank["offsets"][scene_id])]
                final_grasp = {key: np.asarray([result[key]]) for key in ("translations", "rotations", "widths", "depths")}
                execution_pose = candidate_to_mount(
                    final_grasp, 0, extra_depth=profile["gripper_profile"]["candidate_extra_depth_m"])
                decision = dict(scene_id=scene_id, **result, candidate_index=candidate["candidate_index"],
                                candidate=candidate, execution_pose={key: np.asarray(value).tolist()
                                                                     for key, value in execution_pose.items()},
                                action=[0.0] * 6, response_id=response_id,
                                retrieved_priors=priors)
                decisions[mode].append(decision)
                streams[mode].write(json.dumps(decision, ensure_ascii=False) + "\n")
                streams[mode].flush()
                print(f"{mode}: scene={scene_id}, candidate={result['candidate_id']}, reason={result['reason']}", flush=True)
    summaries = [evaluate(saved, data_file, decisions[mode], args.device, output / mode) for mode in modes]
    with (output / "metrics_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Results: {output}", flush=True)
    if args.viewer:
        replay(output, args.mode, None, args.device)


def replay(run_dir, mode, scene_id, device):
    """只用本地 bank、已保存决策和现有执行器重放，不调用模型。"""
    import mujoco.viewer

    saved = json.loads((run_dir / "run_config.json").read_text())
    modes = saved["modes"] if mode == "both" else (mode,)
    records = [dict(json.loads(line), mode=name) for name in modes
               for line in (run_dir / name / "decisions.jsonl").read_text().splitlines()]
    records.sort(key=lambda item: (item["scene_id"], modes.index(item["mode"])))
    index = 0 if scene_id is None else next(i for i, item in enumerate(records) if item["scene_id"] == scene_id)
    cfg = execution_cfg(saved, run_dir / saved["data_file"], 1)
    cfg.auto_reset = False
    env = ManagerBasedRlEnv(cfg, device=device)
    pending_step, pending_replay = 0, True

    def key_callback(key):
        nonlocal pending_step, pending_replay
        if key == ord("N"):
            pending_step += 1
        elif key == ord("P"):
            pending_step -= 1
        elif key == ord("R"):
            pending_replay = True

    try:
        model, data = env.sim.mj_model, mujoco.MjData(env.sim.mj_model)
        env.seed(saved["seed"])
        # 第一次同步与后续重播均使用保存的 scene_id / candidate_id。
        item = records[index]
        env.hammer.selection = torch.tensor([[item["scene_id"], item["candidate_id"]]], device=device).unbind(-1)
        env.reset()
        bind_grasp(env, [item])
        sync_data(env, data)
        term = env.action_manager.get_term("grasp")
        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
            with viewer.lock():
                support = data.body("support_L_support")
                viewer.cam.lookat[:] = support.xpos + support.xmat.reshape(3, 3) @ np.array([0.22, 0.0, 0.20])
                viewer.cam.distance = 1.2
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -35.0

            def display(grasp):
                if grasp._substep % grasp.substeps == 0 and viewer.is_running():
                    started = time.monotonic()
                    sync_data(env, data)
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100.value,
                                      mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
                                      "Mode\nScene / Candidate\nMean force\nTask success\nNext / Previous / Replay",
                                      f"{item['mode']}\n{item['scene_id']} / {item['candidate_id']}"
                                      f"\n{float(grasp.values['mean_force'][0]):.3f} N"
                                      f"\n{int(grasp.values['task_success'][0])}\nN / P / R"))
                    viewer.sync()
                    time.sleep(max(0.0, DT - (time.monotonic() - started)))

            term.on_physics_step = display
            while viewer.is_running():
                if pending_step or pending_replay:
                    index = (index + pending_step) % len(records)
                    pending_step, pending_replay = 0, False
                    item = records[index]
                    print(f"Replay {item['mode']}: scene={item['scene_id']}, candidate={item['candidate_id']}\n"
                          f"{item['reason']}", flush=True)
                    env.hammer.selection = torch.tensor([[item["scene_id"], item["candidate_id"]]], device=device).unbind(-1)
                    env.reset()
                    with torch.no_grad():
                        bind_grasp(env, [item])
                        env.step(torch.tensor([item["action"]], device=device))
                    display(term)
                viewer.sync()
                time.sleep(DT)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    testing = commands.add_parser("run", help="VLM 调整候选抓姿并评估")
    testing.add_argument("--mode", choices=(*MODES, "both"), default="both")
    testing.add_argument("--data-file", type=Path, default=ROOT / "weight/hammer_rl/test_bank_v1_128.npz")
    testing.add_argument("--knowledge", type=Path, default=ROOT / "data/prior_dataset/test_001/prior_knowledge.jsonl")
    testing.add_argument("--config", type=Path, default=ROOT / "vlm_reward/configs/vlm.yaml")
    testing.add_argument("--output-dir", type=Path, required=True)
    testing.add_argument("--episodes", type=int, default=0, help="0 为全部测试场景，正值为前 N 个场景")
    testing.add_argument("--top-k", type=int, default=3)
    testing.add_argument("--num-envs", type=int, default=16)
    testing.add_argument("--device", default="cuda:0")
    testing.add_argument("--seed", type=int, default=42)
    testing.add_argument("--viewer", choices=("native",), help="评估保存后进入 native 回放")
    playback = commands.add_parser("replay", help="根据本地结果重新执行并可视化")
    playback.add_argument("--run-dir", type=Path, required=True)
    playback.add_argument("--mode", choices=(*MODES, "both"), default="both")
    playback.add_argument("--scene-id", type=int, help="起始场景编号，省略则从第一条结果开始")
    playback.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        replay(args.run_dir.resolve(), args.mode, args.scene_id, args.device)


if __name__ == "__main__":
    main()
