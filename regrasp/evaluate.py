"""单场景离线抓前调姿与三击评估。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from mjlab.envs import ManagerBasedRlEnv

from generation.grippers import GRIPPERS, OMNIPICKER, OP3
from generation.measurements import evaluation_summary, write_evaluation_csv
from generation.resets import bind_candidates, restore_scene_state
from hammer_rl.env_cfg import make_env_cfg
from hammer_rl.vlm_grasp_selection import generate_grasps as generate_vlm_grasps, update_candidates
from hammer_rl.vlm_grasp_selection import ROOT, grasp_request, gripper_geometry, prepare_scene
from mapping.omnipicker_adapter import gripper_description
from vlm_prior_dataset.retrieve import retrieve_priors
from vlm_prior_dataset.schema import STRING, array_schema, object_schema
from vlm_reward.api_client import design
from vlm_reward.rgbd_context import hand_image_inputs
from .collect import FEATURE_PROMPT, FEATURE_SCHEMA, GRIPPER_IMAGE, OP3_PROFILE, PROFILE
from .placement import AnyGraspSegfault, approach_path, drive, geometry, move, observe, targets, transform, vlm_grip
from .ranker import extract_contact_cloud, load, pack_tool_features, predict

PLACEMENT_NAMES = ("平躺", "锤头落底斜靠", "锤柄落底斜靠", "锤柄竖直朝上", "底板侧边悬挑")

PLACEMENT_PROMPT = """根据深度图、scene_pointcloud 与候选中的 pc_* 纯观测点云净空摘要，结合可见支撑、柄部两侧和下方空间、夹爪进给方向、闭合包络及抬升条件，
判断当前摆放能否支持抓取后连续敲击三次并保持。逐条匹配 retrieved_priors 的 applicability 与 limitations，
优先参考 scene_suitability、closure_orientation、palm_support、lift_clearance。
区分摆放整体与最高分候选。最高分候选受阻时，先寻找其他可用握区。对看不见的间隙保留不确定性。
可直接正式抓取为 good，受条件限制为 conditional，摆放不适合抓取为 poor。只返回约定的 JSON。"""

CONTACT_PROMPT = """根据当前摆放评估 assessment，为后续正式抓取推荐新的放置区域。
temporary_ids 为兼容占位字段，给出适合短程搬放的 candidate_id；实际搬放固定使用本轮 grasp_selection 抓姿。""" + FEATURE_PROMPT


def gripper_profile(name):
    if name == OP3:
        return OP3_PROFILE, ROOT / "data/gripper_picture/omnipicker3.png"
    return PROFILE, GRIPPER_IMAGE


def vlm_grasp(env, args, snapshot):
    return generate_vlm_grasps(snapshot, [0], {env.cfg.hammer_model_id: env.sim.mj_model},
                               args.knowledge, args.vlm_config, gripper_name=env.cfg.gripper, concurrency=1)[0]


def assess(args, bank, snapshot, env):
    """同一轮内并发发起摆放判断与 VLM 抓姿生成。"""
    profile, image = gripper_profile(args.gripper)
    gripper = gripper_geometry(profile)
    context, visual, images = prepare_scene(bank, 0, env.sim.mj_model, profile, gripper, snapshot,
                                            snapshot.with_suffix(".json"), gripper_name=args.gripper)
    priors = retrieve_priors(args.knowledge)["retrieved_priors"]
    hand = hand_image_inputs(image)
    info = dict(gripper_description(ROOT / profile["gripper_profile"]["model_xml"]),
                max_aperture_m=gripper["max_aperture_m"])
    request, selection = grasp_request(context, visual, priors, info, len(hand))
    config = None if os.environ.get("CODEX_VLM_SOCKET") else yaml.safe_load(args.vlm_config.read_text())
    schema = object_schema(
        placement_suitability=dict(type="string", enum=["good", "conditional", "poor"]),
        prior_refs=array_schema(STRING), placement_reasons=array_schema(STRING),
        visual_limitations=array_schema(STRING))
    images = images + hand
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(design, config, PLACEMENT_PROMPT, request, images,
                              schema=schema, name="placement_assessment")
        decision = vlm_grasp(env, args, snapshot)
        assessment, _ = pending.result()

    def recommend(validate):
        schema = object_schema(temporary_ids=array_schema(selection["properties"]["candidate_id"]),
                               **FEATURE_SCHEMA["properties"])
        inputs = dict(request, assessment=assessment, tool=context["tool"], scene=context["scene"])
        result, _ = design(config, CONTACT_PROMPT, inputs, images, schema=schema, name="placement_contacts",
                           validate=validate)
        return result

    return assessment, decision, recommend, gripper["max_aperture_m"]


def single_scene(source, root):
    start, end = source["offsets"][root:root + 2]
    fields = ("local_pos", "local_quat", "open_ctrl", "mount_pos", "mount_quat",
              "translations", "rotations", "depths", "widths", "scores")
    arrays = {key: value[start:end] if key in fields else value[root:root + 1]
              for key, value in source.items() if key not in ("offsets", "hammer_head_extra_mass")}
    return dict(arrays, offsets=np.array([0, end - start]), hammer_head_extra_mass=source["hammer_head_extra_mass"])


def install(env, arrays, snapshot, *, reset=False):
    np.savez(snapshot, **arrays)
    task = env.hammer
    task.bank = {key: torch.tensor(value, device=env.device, dtype=task.bank[key].dtype)
                 for key, value in arrays.items()}
    task.selection = None
    task.scene_id.zero_()
    task.best_candidate.copy_(task.bank["scores"].argmax())
    task.candidate_id.copy_(task.best_candidate)
    if reset:
        env.reset()
        restore_scene_state(env.sim.data, slice(None), task.bank, task.scene_id)
        env.sim.forward()


@contextmanager
def scenes(args):
    with np.load(args.data_file) as bank:
        source = dict(bank)
    roots = np.flatnonzero(source["split"] == (args.split == "eval"))
    if args.scene_id is not None:
        roots = roots[roots == args.scene_id]
    roots = roots[:args.episodes or None].tolist()
    print(f"[regrasp] data_file={args.data_file} split={args.split} selected_scenes={len(roots)}", flush=True)
    if not roots:
        raise SystemExit("没有可评测的场景")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        snapshot = Path(directory) / "scene.npz"
        envs = {}
        model_ids, first = np.unique(source["hammer_model_id"][roots], return_index=True)
        try:
            for hammer_id, index in zip(model_ids.tolist(), first):
                np.savez(snapshot, **single_scene(source, roots[index]))
                cfg = make_env_cfg(float(source["hammer_head_extra_mass"]), data_file=snapshot,
                                   gripper=args.gripper, hammer_model_id=hammer_id, num_envs=1, split=args.split,
                                   seed=args.seed, training=False)
                cfg.randomize_physics = cfg.auto_reset = False
                cfg.events.pop("physics")
                envs[hammer_id] = ManagerBasedRlEnv(cfg, device=args.device)
            yield envs, snapshot, ((root, single_scene(source, root)) for root in roots)
        finally:
            for env in envs.values():
                env.close()


def execute(env, decision):
    task, data = env.hammer, env.sim.data
    mount = decision["execution_pose"]
    start = transform(data.mocap_pos[0, task.mocap_id].cpu().numpy(),
                      data.mocap_quat[0, task.mocap_id].cpu().numpy())
    pregrasp = transform(mount["pregrasp_pos"], mount["mount_quat"])
    drive(env, approach_path(start, pregrasp)[1:], mount["gripper_open_ctrl"])
    task.bank["hammer_pos"].copy_(data.xpos[:, task.hammer_id])
    task.bank["hammer_quat"].copy_(data.xquat[:, task.hammer_id])
    task.bank["qpos"].copy_(data.qpos)
    task.bank["qvel"].copy_(data.qvel)
    pairs = update_candidates(task.bank, [decision])
    ids, candidate = torch.tensor(pairs, device=env.device).unbind(-1)
    bind_candidates(env, ids, candidate, place_gripper=False)
    with torch.inference_mode():
        env.step(torch.zeros((1, env.action_manager.total_action_dim), device=env.device))


def metrics(term):
    values = {name: float(value[0]) for name, value in term.values.items()}
    for i in range(3):
        values[f"hit_{i + 1}"] = int(term.strike_hits[0, i])
        values[f"strike_impulse_{i + 1}"] = float(term.strike_impulse[0, i])
    return values


def direct(env, decision, log):
    log.update(formal_candidate_id=decision["candidate_id"], execution_pose=decision["execution_pose"])
    execute(env, decision)
    log.update(action="DIRECT", end_time=float(env.sim.data.time[0]))


def adjust(env, g, pair, log, bank, snapshot, *, anygrasp_retries=0):
    log["action"] = "MOVE"
    move(env, g, pair, log)
    log.update(move_result="executed", end_time=float(env.sim.data.time[0]))
    refreshed = observe(env, bank, anygrasp_retries=anygrasp_retries)
    if refreshed is None:
        log["new_candidates"] = 0
        return None
    install(env, refreshed, snapshot)
    log["new_candidates"] = len(refreshed["scores"])
    return refreshed


def episode(env, args, snapshot, bank, network, rounds):
    tried = []
    if not args.max_adjustments:
        rounds.append(dict(candidates=len(bank["scores"])))
        direct(env, vlm_grasp(env, args, snapshot), rounds[-1])
        return "formal", 0
    while True:
        assessment, decision, recommend, aperture = assess(args, bank, snapshot, env)
        log = dict(assessment=assessment, candidates=len(bank["scores"]), grasp_candidate_id=decision["candidate_id"],
                   start_time=float(env.sim.data.time[0]), action="STOP")
        rounds.append(log)
        if assessment["placement_suitability"] == "good" or len(tried) >= args.max_adjustments:
            break

        g = geometry(env)

        def cloud(result):
            return extract_contact_cloud(bank["depth"][0, 0], bank["intrinsics"][0],
                                         bank["camera_pos"][0], bank["camera_quat"][0],
                                         g.support, result["contact_regions"])

        def check(result):
            try:
                cloud(result)
            except IndexError as exc:
                raise ValueError("contact_regions 未覆盖任何可见深度点，请调整支架局部系下的区域中心和半尺寸") from exc

        recommendation = recommend(check)
        tool_feat = pack_tool_features(recommendation["tool_info"], aperture)
        poses, scores = predict(network, tool_feat, cloud(recommendation))
        pair = targets(g, vlm_grip(g, decision), poses, scores, tried)
        log.update(T_SO=np.linalg.solve(g.support, g.hammer).tolist(), recommendation=recommendation,
                   predicted_T_SO=poses.tolist(), scores=scores.tolist(), execution_pose=decision["execution_pose"])
        if pair is None:
            break
        tried.append(pair)
        try:
            bank = adjust(env, g, pair, log, bank, snapshot, anygrasp_retries=args.anygrasp_retries)
        except AnyGraspSegfault as exc:
            if not args.skip_anygrasp_errors:
                raise
            log.update(anygrasp_exit=-11, anygrasp_retries=args.anygrasp_retries)
            print(f"[regrasp] {str(exc).splitlines()[0]}", flush=True)
            return "anygrasp_error", len(tried)
        if bank is None:
            return "no_candidates", len(tried)

    direct(env, decision, log)
    return "formal", len(tried)


def compare(path, rows):
    with path.open() as stream:
        baseline = {r["root_scene_id"]: r["metrics"]["task_success"] for r in map(json.loads, stream)}
    changes = np.array([r["task_success"] - baseline[r["scene_id"]] for r in rows])
    print(dict(failure_to_success=int((changes > 0).sum()), success_to_failure=int((changes < 0).sum()),
               success_delta_pp=100 * changes.mean()))


def scene_summary(root, env, arrays, recorded, distance, reason):
    source_type = int(arrays["source_type"][0])
    return dict(scene_id=root, tool=f"hammer-{env.cfg.hammer_model_id}",
                source_type=source_type, initial_placement=PLACEMENT_NAMES[source_type],
                hit_count=int(recorded["hit_count"]) if recorded else None,
                mean_force_N=recorded["mean_force"] if recorded else None,
                grasp_to_head_distance_m=distance, reason=reason)


def resume_prefix(path, roots, envs):
    """Consume only a complete, ordered prefix. Never rewrite existing trace lines."""
    rows, scene_rows = [], []
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                raise ValueError("trace 末行不完整，停止续写")
            item = json.loads(line)
            root, arrays = next(roots, (None, None))
            if root is None or root != item["root_scene_id"]:
                raise ValueError("trace 与本次评测的场景顺序不一致，停止续写")
            env = envs[int(arrays["hammer_model_id"][0])]
            scene_rows.append(scene_summary(root, env, arrays, item["metrics"], item.get("grasp_to_head_distance_m"),
                                            item["reason"]))
            if item["reason"] == "anygrasp_error":
                continue
            values = item["metrics"].copy()
            if not values["hit_count"] and values["mean_force"] is None:
                values["mean_force"] = item.get("raw_mean_force", 0.0)
            row = dict(scene_id=root, **values)
            if values["mean_force"] is None or (rows and row.keys() != rows[0].keys()):
                raise ValueError("trace 指标不完整，停止续写")
            rows.append(row)
    print(f"[regrasp] resumed_scenes={len(scene_rows)} trace={path}", flush=True)
    return rows, scene_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--split", default="eval", choices=("train", "eval"))
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--scene-id", type=int)
    parser.add_argument("--knowledge", type=Path, default=Path("weight/prior_dataset/v1/prior_knowledge.jsonl"))
    parser.add_argument("--vlm-config", type=Path, default=Path("vlm_reward/configs/vlm_qwen38_flash.yaml"))
    parser.add_argument("--gripper", choices=GRIPPERS, default=OMNIPICKER, help="场景库与权重对应的夹爪，默认 %(default)s")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="按相同测试配置续写现有 trace，跳过已完成前缀")
    parser.add_argument("--anygrasp-retries", type=int, default=0, help="AnyGrasp 子进程段错误时对同一帧的重试次数")
    parser.add_argument("--skip-anygrasp-errors", action="store_true", help="重试耗尽的段错误单独记录，排除在有效指标之外")
    parser.add_argument("--max-adjustments", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=Path("weight/regrasp/placement.pt"))
    parser.add_argument("--direct-trace", type=Path, help="同一组根场景的直接组 trace，用于配对比较")
    args = parser.parse_args()
    if args.anygrasp_retries < 0:
        parser.error("--anygrasp-retries 必须非负")
    network = load(args.checkpoint) if args.max_adjustments else None
    rows = []
    scene_rows = []
    trace_path = args.output.with_suffix(".trace.jsonl")
    if args.resume and not trace_path.is_file():
        parser.error(f"续跑需要已有 trace 文件 {trace_path}")
    with scenes(args) as (envs, snapshot, roots), trace_path.open("a" if args.resume else "w") as trace:
        if args.resume:
            rows, scene_rows = resume_prefix(trace_path, roots, envs)
        for root, arrays in roots:
            env = envs[int(arrays["hammer_model_id"][0])]
            install(env, arrays, snapshot, reset=True)
            term = env.action_manager.get_term("grasp")
            distance = None

            def capture_grasp(grasp):
                nonlocal distance
                if grasp._substep == grasp.closure_end:
                    sites = env.sim.data.site_xpos[0]
                    center = (sites[grasp.narrow] + sites[grasp.wide]) / 2
                    head = sites[env.sim.mj_model.site("hammer_head_center").id]
                    distance = float((center - head).norm())

            rounds = []
            term.on_physics_step = capture_grasp
            reason, count = episode(env, args, snapshot, arrays, network, rounds)
            term.on_physics_step = None
            if reason == "anygrasp_error":
                scene_rows.append(scene_summary(root, env, arrays, None, None, reason))
                print(json.dumps(dict(root_scene_id=root, rounds=rounds, adjustments=count,
                                      reason=reason, metrics=None), ensure_ascii=False), file=trace, flush=True)
                print(f"root={root} moves={count} reason={reason} success=NA", flush=True)
                continue
            values = metrics(term)
            rows.append(dict(scene_id=root, **values))
            recorded = dict(values)
            if not recorded["hit_count"]:
                recorded["mean_force"] = None
            scene_rows.append(scene_summary(root, env, arrays, recorded, distance, reason))
            record = dict(root_scene_id=root, rounds=rounds, adjustments=count, reason=reason, metrics=recorded)
            record.update(grasp_to_head_distance_m=distance, raw_mean_force=values["mean_force"])
            print(json.dumps(record, ensure_ascii=False), file=trace, flush=True)
            print(f"root={root} moves={count} reason={reason} success={values['task_success']}", flush=True)
    mode = "placement" if args.max_adjustments else "direct"
    summary = evaluation_summary(mode, {key: np.array([r[key] for r in rows]) for key in rows[0]}) if rows else {}
    if args.skip_anygrasp_errors or len(rows) != len(scene_rows):
        summary.update(valid_scenes=len(rows), anygrasp_errors=len(scene_rows) - len(rows),
                       total_scenes=len(scene_rows),
                       conservative_task_success_percent=100 * sum(r["task_success"] for r in rows) / len(scene_rows))
    write_evaluation_csv(args.output, [summary])
    write_evaluation_csv(args.output.with_suffix(".scenes.csv"), scene_rows)
    print(summary)
    if args.direct_trace and rows:
        compare(args.direct_trace, rows)


if __name__ == "__main__":
    main()
