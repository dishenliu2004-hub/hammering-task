"""复用现有锤击评估环境、缓存候选、Actor 和阶段回放的离线适配器。"""

import json
from pathlib import Path
from uuid import uuid4

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from mjlab.managers.recorder_manager import RecorderTermCfg
from mjlab.rl import RslRlVecEnvWrapper

from generation.actions import refine_pose
from hammer_rl.collection import HammerCollectionEnv, candidate_batches
from hammer_rl.env_cfg import make_env_cfg
from hammer_rl.evaluate import _TerminalMetrics, save_feedback
from hammer_rl.inference import load_models
from hammer_rl.prepare import export_scene_context
from mapping.omnipicker_adapter import home_gripper_reference, load_gripper_home

from ..features import extract_features, outcome_category, pose, relative_pose
from ..schema import OUTCOME_FIELDS, SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[2]


def read_episodes(path):
    """读取新格式记录，从原 bank 恢复下游计算所需的场景。"""
    from hammer_rl.env_cfg import SCENE, hammer_scene_spec
    from hammer_rl.vlm_grasp_selection import gripper_geometry, scene_context

    episodes = [json.loads(line) for line in path.read_text().splitlines()]
    banks, models, grippers, scenes = {}, {}, {}, {}
    for episode in episodes:
        data_file = episode["source"]["data_file"]
        if data_file not in banks:
            with np.load(data_file) as source:
                banks[data_file] = dict(source)
            models[data_file] = hammer_scene_spec(
                SCENE, float(banks[data_file]["hammer_head_extra_mass"])).compile()
        bank, model = banks[data_file], models[data_file]
        scene_id = int(np.searchsorted(
            bank["offsets"], episode["grasp"]["anygrasp"]["candidate_id"], side="right") - 1)
        profile = episode["tool"]["profile"]
        profile_key = json.dumps(profile, sort_keys=True)
        key = (data_file, scene_id, profile_key)
        if key not in scenes:
            if profile_key not in grippers:
                grippers[profile_key] = gripper_geometry(profile)
            scene = scene_context(bank, scene_id, model, profile, grippers[profile_key])["scene"]
            scene["support_geometry"]["normal_semantic"] = profile["support_frame"]["normal_semantic"]
            for part, name in zip(scene["support_geometry"]["parts"], profile["support_frame"]["model_geoms"]):
                part["type"] = int(model.geom(name).type[0])
            scenes[key] = scene
        episode["scene"] = scenes[key]
    return episodes


def _rotation(wxyz):
    return Rotation.from_quat(np.asarray(wxyz)[[1, 2, 3, 0]])


def _tool_frame(profile):
    frame = profile["tool_frame"]
    x = np.asarray(frame["graspable_axis_local"], dtype=float)
    z = np.asarray(frame["task_load_axis_local"], dtype=float)
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    return Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))


def _model_geometry(model, size, profile, gripper):
    frame = _tool_frame(profile)
    origin = np.asarray(profile["tool_frame"]["origin_body_local_m"])
    fields = profile["model_fields"]
    handle = model.geom(fields["graspable_geom"])
    functional = model.geom(fields["functional_geom"])
    body = model.body(fields["tool_body"])
    radius, half_length = size
    axis = _rotation(handle.quat).apply([0, 0, 1])
    axis *= np.sign(np.dot(axis, profile["graspable_part"]["axis_local"]))
    endpoints = [frame.inv().apply(handle.pos - origin + sign * (half_length + radius) * axis)
                 for sign in (-1, 1)]
    inertia_rotation = frame.inv() * _rotation(body.iquat)
    inertia = inertia_rotation.as_matrix() @ np.diag(body.inertia) @ inertia_rotation.as_matrix().T
    geometry = dict(
        graspable_length_m=float(2 * (half_length + radius)), graspable_width_m=float(2 * radius),
        depth_reference_m=float(2 * radius),
        functional_end_center_tool_m=frame.inv().apply(functional.pos - origin).tolist(),
        tool_mass_kg=float(body.mass[0]), tool_inertia_kg_m2=inertia.tolist(),
        center_of_mass_tool_m=frame.inv().apply(body.ipos - origin).tolist(),
        gripper_max_aperture_m=gripper["max_aperture_m"],
    )
    tool_frame = dict(
        graspable_segment_start=endpoints[0].tolist(), graspable_segment_end=endpoints[1].tolist(),
        graspable_axis_tool=frame.inv().apply(profile["tool_frame"]["graspable_axis_local"]).tolist(),
        task_load_axis_tool=frame.inv().apply(profile["tool_frame"]["task_load_axis_local"]).tolist(),
        origin_body_local_m=origin.tolist(), quaternion_body_xyzw=frame.as_quat().tolist(),
    )
    return geometry, tool_frame


def _episode(env, source, scene_id, candidate_id, index, action, refined, profile, gripper):
    bank = env.hammer.bank
    field = profile["bank_fields"]

    def scene_value(name):
        return bank[field[name]][scene_id].cpu().numpy()

    body_rotation = _rotation(scene_value("tool_quat"))
    tool_rotation = body_rotation * _tool_frame(profile)
    tool_position = scene_value("tool_pos") + body_rotation.apply(profile["tool_frame"]["origin_body_local_m"])
    tool_world = pose(tool_position, tool_rotation)
    support_world = pose(scene_value("support_pos"), _rotation(scene_value("support_quat")))
    geometry, frame = _model_geometry(env.sim.mj_model, scene_value("graspable_size"), profile, gripper)
    seed_position = env.hammer.seed_pos[index].cpu().numpy().copy()
    seed_rotation = _rotation(env.hammer.seed_quat[index].cpu().numpy())
    final_position, final_quaternion, pregrasp_position = [value[index].cpu().numpy() for value in refined]
    final_rotation = _rotation(final_quaternion)
    raw = {name: bank[name][candidate_id].cpu().numpy().tolist() for name in
           ("translations", "rotations", "depths", "widths", "scores")}
    extra_depth = profile["gripper_profile"]["candidate_extra_depth_m"]
    # 从缓存转换结果还原同候选的 TCP 偏移，保持原开度标定，不再次执行夹爪仿真。
    seed_center = np.asarray(raw["translations"]) + (raw["depths"] + extra_depth) * np.asarray(raw["rotations"])[:, 0]
    tcp_offset = seed_rotation.inv().apply(seed_center - seed_position)
    center = final_position + final_rotation.apply(tcp_offset)
    action_cfg = env.cfg.actions["grasp"]
    delta = np.tanh(action.cpu().numpy())
    seed_world = pose(seed_position, seed_rotation)
    final_world = pose(final_position, final_rotation)
    pregrasp_world = pose(pregrasp_position, final_rotation)
    support_geometry = dict(
        normal_local=profile["support_frame"]["normal_local"],
        normal_semantic=profile["support_frame"]["normal_semantic"],
        parts=[dict(type=int(env.sim.mj_model.geom(name).type[0]),
                    size_m=env.sim.mj_model.geom(name).size.tolist(),
                    pose_support=pose(env.sim.mj_model.geom(name).pos,
                                      _rotation(env.sim.mj_model.geom(name).quat)))
               for name in profile["support_frame"]["model_geoms"]],
    )
    return dict(
        schema_version=SCHEMA_VERSION,
        episode_id=f"{source['collection_id']}_scene{scene_id}_candidate{candidate_id}_episode{source['episode_index']}",
        source={**source, "source_type": "mujoco_sim", "trajectory_type": "post_training_policy_replay",
                **{key: profile[key] for key in ("tool_id", "tool_family", "task_family")}},
        scene=dict(scene_id=scene_id, tool_pose_world=tool_world, support_pose_world=support_world,
                   tool_pose_in_support_frame=relative_pose(support_world, tool_world),
                   support_geometry=support_geometry,
                   camera_intrinsics=bank["intrinsics"][scene_id].cpu().tolist(),
                   camera_pose_world=pose(bank["camera_pos"][scene_id].cpu().numpy(),
                                          _rotation(bank["camera_quat"][scene_id].cpu().numpy()))),
        tool=dict(**{key: profile[key] for key in ("tool_id", "tool_family", "tool_subfamily", "task_family")},
                  profile_id=profile["profile_id"], graspable_part_type=profile["graspable_part"]["type"],
                  functional_part_type=profile["functional_part"]["type"],
                  gripper_profile=profile["gripper_profile"]["id"], geometry_features=geometry,
                  tool_frame=frame, profile=profile),
        grasp=dict(
            anygrasp=dict(candidate_id=candidate_id,
                          candidate_index=candidate_id - int(bank["offsets"][scene_id]),
                          **raw, frame="world", extra_depth_m=extra_depth),
            seed_pos=seed_world["position_m"], seed_quat=seed_world["quaternion_xyzw"],
            final_pos=final_world["position_m"], final_quat=final_world["quaternion_xyzw"],
            pregrasp_pos=pregrasp_world["position_m"], world_quaternion_order="xyzw",
            seed_pose_tool=relative_pose(tool_world, seed_world),
            final_pose_tool=relative_pose(tool_world, final_world),
            pregrasp_pose_tool=relative_pose(tool_world, pregrasp_world),
            action_raw=action.cpu().tolist(),
            anygrasp_depth_m=raw["depths"], candidate_extra_depth_m=extra_depth,
            delta_translation_local_m=(delta[:3] * action_cfg.position_scale).tolist(),
            delta_rotation_axis_angle_local_rad=(delta[3:] * action_cfg.rotation_scale).tolist(),
            approach_axis_tool=tool_rotation.inv().apply(final_rotation.apply(
                profile["gripper_profile"]["approach_axis_mount_local"])).tolist(),
            closing_axis_tool=tool_rotation.inv().apply(final_rotation.apply(gripper["closing_axis"])).tolist(),
            closing_axis_source="home_contact_site_geometry_planned_not_actual_contact",
            planned_seed_grasp_center_tool_m=tool_rotation.inv().apply(seed_center - tool_position).tolist(),
            planned_grasp_center_tool_m=tool_rotation.inv().apply(center - tool_position).tolist(),
            planned_center_semantics="refined_mount_plus_cached_candidate_tcp_offset_not_measured_contact",
        ),
        visual_evidence=[],
    )


def _visual_examples(env, wrapper, episodes, rows, actions, output, collection_id, data_file):
    data = mujoco.MjData(env.sim.mj_model)
    selected = {}
    for index, episode in enumerate(episodes):
        category = outcome_category(episode)
        if category != "other":
            selected.setdefault(category, []).append(index)
    for category, indices in selected.items():
        directory = output / "visual_examples" / category / collection_id
        save_feedback(env, wrapper, data, [rows[index] for index in indices], actions[indices], directory)
        frames = json.loads((directory / "index.json").read_text())
        for local_index in sorted({frame["episode"] for frame in frames}):
            episode = episodes[indices[local_index]]
            context_path = directory / f"episode_{local_index}_scene.json"
            export_scene_context(data_file, episode["scene"]["scene_id"], context_path)
            context = json.loads(context_path.read_text())
            evidence = [dict(kind="stage", stage=frame["stage"],
                             path=str((directory / frame["file"]).relative_to(output)))
                        for frame in frames if frame["episode"] == local_index]
            evidence.extend([
                dict(kind="initial_rgb", path=str((directory / context["rgb"]).relative_to(output))),
                dict(kind="initial_depth", path=str((directory / context["depth"]).relative_to(output))),
                dict(kind="scene_context", path=str(context_path.relative_to(output))),
            ])
            episode["visual_evidence"] = evidence


def collect(args):
    profile = json.loads(args.tool_profile.read_text())
    saved = json.loads((args.checkpoint.parent / "run_config.json").read_text())
    with np.load(args.data_file) as bank:
        pairs = [(int(scene), candidate) for scene in np.flatnonzero(bank["split"] == (args.split == "eval"))
                 for candidate in range(int(bank["offsets"][scene]), int(bank["offsets"][scene + 1]))]
    episodes_count = args.episodes or len(pairs)
    cfg = make_env_cfg(saved["hammer_head_extra_mass"], data_file=str(args.data_file),
                       num_envs=min(args.num_envs, episodes_count), split=args.split, seed=args.seed,
                       training=False, reward_recipe=saved.get("reward_recipe"), record_shaping_scores=True)
    cfg.randomize_physics = False
    cfg.events.pop("physics", None)
    cfg.recorders["terminal"] = RecorderTermCfg(func=_TerminalMetrics)
    _, home = load_gripper_home(ROOT / profile["gripper_profile"]["model_xml"])
    reference, _ = home_gripper_reference(home)
    tips = np.array([home.site(name).xpos for name in profile["gripper_profile"]["contact_sites"]])
    gripper = dict(closing_axis=reference[:, 0], max_aperture_m=float(np.linalg.norm(tips[1] - tips[0])))
    env = HammerCollectionEnv(cfg, device=args.device)
    wrapper = RslRlVecEnvWrapper(env)
    collection_id = f"{args.output_dir.name}_{uuid4().hex[:12]}"
    source = dict(collection_id=collection_id, run_id=args.output_dir.name,
                  checkpoint=str(args.checkpoint.resolve()), data_file=str(args.data_file.resolve()),
                  split=args.split, reward_recipe=saved.get("reward_recipe"))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    episodes, rows, actions = [], [], []
    try:
        actor, _ = load_models(args.checkpoint, args.device, with_critic=False)
        env.seed(args.seed)
        for first, selected in candidate_batches(env, pairs, episodes_count):
            with torch.no_grad():
                action = actor(wrapper.get_observations())
                refined = refine_pose(env.hammer.seed_pos, env.hammer.seed_quat, action, cfg.actions["grasp"])
                # wrapper.step 会自动 reset，因此在执行前快照场景、候选和规划位姿。
                batch = [_episode(env, dict(source, episode_index=first + index), scene, candidate,
                                  index, action[index], refined, profile, gripper)
                         for index, (scene, candidate) in enumerate(selected.tolist()[:episodes_count - first])]
                _, reward, _, _ = wrapper.step(action)
                captured = env.recorder_manager.get_term("terminal").values
                for index, episode in enumerate(batch):
                    metrics = {key: float(value[index]) for key, value in captured.items()}
                    outcome = dict(metrics)
                    outcome["translation_drift_m"] = outcome.pop("translation_drift")
                    outcome["rotation_drift_rad"] = outcome.pop("rotation_drift")
                    outcome["strike_force_n"] = [metrics[f"strike_force_{strike}"] for strike in (1, 2, 3)]
                    outcome = {key: outcome[key] for key in (*OUTCOME_FIELDS, "strike_force_n")}
                    episode["outcome"] = outcome
                    episode["features"] = extract_features(episode, profile)
                    episode["grasp"].update({key: episode["features"][key] for key in (
                        "grasp_region_s", "depth_adjustment_m", "depth_adjustment_normalized")})
                    episodes.append(episode)
                    rows.append(dict(scene_id=episode["scene"]["scene_id"],
                                     candidate_id=episode["grasp"]["anygrasp"]["candidate_id"],
                                     reward=float(reward[index]), **metrics))
                actions.extend(action[:len(batch)].unbind())
            print(f"Collected {len(episodes)}/{episodes_count} episodes", flush=True)
        _visual_examples(env, wrapper, episodes, rows, torch.stack(actions), output, collection_id, args.data_file)
    finally:
        env.close()
    episode_file = output / "episodes.jsonl"
    with episode_file.open("a") as stream:
        for episode in episodes:
            record = {key: value for key, value in episode.items() if key != "scene"}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    history = read_episodes(episode_file)
    manifest = dict(
        schema_version=SCHEMA_VERSION, run_id=args.output_dir.name, **{key: source[key] for key in
        ("checkpoint", "data_file", "split")},
        tool_profile_id=profile["profile_id"], **{key: profile[key] for key in
        ("tool_id", "tool_family", "task_family")},
        episode_count=len(history),
        scene_count=len({(item["source"]["data_file"], item["scene"]["scene_id"]) for item in history}),
        candidate_count=len({(item["source"]["data_file"], item["grasp"]["anygrasp"]["candidate_id"]) for item in history}),
        visual_example_count=sum(bool(item["visual_evidence"]) for item in history),
        collections=list({item["source"]["collection_id"]: {
            key: item["source"][key] for key in ("collection_id", "checkpoint", "data_file", "split")}
                          for item in history}.values()),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Episodes: {episode_file}")
