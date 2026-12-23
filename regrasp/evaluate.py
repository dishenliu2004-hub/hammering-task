"""单场景离线抓前调姿与三击评估。"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from mjlab.envs import ManagerBasedRlEnv

from generation.measurements import evaluation_summary, write_evaluation_csv
from generation.resets import bind_candidates, restore_scene_state
from hammer_rl.env_cfg import make_env_cfg
from hammer_rl.vlm_grasp_selection import generate_grasps as generate_vlm_grasps, update_candidates
from hammer_rl.vlm_grasp_selection import ROOT, grasp_request, gripper_geometry, prepare_scene
from mapping.omnipicker_adapter import gripper_description
from vlm_prior_dataset.retrieve import retrieve_priors
from vlm_prior_dataset.schema import STRING, VECTOR, array_schema, object_schema
from vlm_reward.api_client import design
from vlm_reward.rgbd_context import hand_image_inputs
from .placement import approach_path, drive, geometry, grasps, move, moves, observe, transform
from .ranker import CONTACT_FIELDS, load, predict

PLACEMENT_PROMPT = """根据可见支撑、柄部两侧和下方空间、夹爪进给方向、闭合包络及抬升条件，
判断当前摆放能否支持抓取后连续敲击三次并保持。逐条匹配 retrieved_priors 的 applicability 与 limitations，
优先参考 scene_suitability、closure_orientation、palm_support、lift_clearance。
区分摆放整体与最高分候选。最高分候选受阻时，先寻找其他可用握区。对看不见的间隙保留不确定性。
可直接正式抓取为 good，受条件限制为 conditional，摆放不适合抓取为 poor。只返回约定的 JSON。"""

CONTACT_PROMPT = """根据当前摆放评估 assessment、深度图、夹爪结构、AnyGrasp 候选及 retrieved_priors，
为后续正式抓取推荐锤子与支架的目标接触点。综合先验的适用条件和局限，让握区下方留空且两端稳定支撑。
temporary_ids 给出适合短程搬放的 candidate_id，desired_support 给出优先的支撑类型。
kind=1 为锤头落底板、锤柄抵挡板内侧，kind=2 为锤头搭挡板上沿、锤柄落底板。
scene.support_geometry.parts 依次为挡板和底板，size_m 为半尺寸，位姿四元数为 xyzw。
contacts 中每套方案含两对对应点。head_object 和 handle_object 分别为锤头和锤柄表面接触点，
用 tool 局部坐标表示；head_support 和 handle_support 为它们在支架上的对应点，用支架局部坐标表示。
所有坐标为米制 [x,y,z]，同一组对应点应能由同一个刚体位姿对齐。
参考 contact_examples 中的真实接触关系和尺寸，自由生成连续坐标，可沿支架调整位置。
返回所有推荐的不同组合，数量不限。只返回约定的 JSON。"""
PROFILE = json.loads((ROOT / "vlm_prior_dataset/profiles/hammer.json").read_text())


def assess(args, bank, snapshot, model):
    gripper = gripper_geometry(PROFILE)
    context, visual, images = prepare_scene(bank, 0, model, PROFILE, gripper, snapshot,
                                            snapshot.with_suffix(".json"))
    priors = retrieve_priors(args.knowledge)["retrieved_priors"]
    hand = hand_image_inputs(ROOT / "data/gripper_picture")
    info = dict(gripper_description(ROOT / PROFILE["gripper_profile"]["model_xml"]),
                max_aperture_m=gripper["max_aperture_m"])
    request, selection = grasp_request(context, visual, priors, info, len(hand))
    config = None if os.environ.get("CODEX_VLM_SOCKET") else yaml.safe_load(args.vlm_config.read_text())
    schema = object_schema(
        placement_suitability=dict(type="string", enum=["good", "conditional", "poor"]),
        prior_refs=array_schema(STRING), placement_reasons=array_schema(STRING),
        visual_limitations=array_schema(STRING))
    images = images + hand
    assessment, _ = design(config, PLACEMENT_PROMPT, request, images,
                           schema=schema, name="placement_assessment")

    def recommend(examples):
        kind = dict(type="integer", enum=[1, 2])
        contact = object_schema(kind=kind, **dict.fromkeys(CONTACT_FIELDS, VECTOR))
        schema = object_schema(temporary_ids=array_schema(selection["properties"]["candidate_id"]),
                               desired_support=array_schema(kind), contacts=array_schema(contact))
        inputs = dict(request, assessment=assessment, tool=context["tool"], scene=context["scene"],
                      contact_examples=examples)
        result, _ = design(config, CONTACT_PROMPT, inputs, images, schema=schema, name="placement_contacts")
        return result

    return assessment, context["anygrasp_candidates"], recommend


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
                                   hammer_model_id=hammer_id, num_envs=1, split=args.split,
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


def metrics(env):
    term = env.action_manager.get_term("grasp")
    values = {name: float(value[0]) for name, value in term.values.items()}
    for i in range(3):
        values[f"hit_{i + 1}"] = int(term.strike_hits[0, i])
        values[f"strike_impulse_{i + 1}"] = float(term.strike_impulse[0, i])
    return values


def direct(env, args, snapshot, log):
    decision = generate_vlm_grasps(snapshot, [0], env.sim.mj_model, args.knowledge,
                                   args.vlm_config, concurrency=1)[0]
    log.update(formal_candidate_id=decision["candidate_id"], execution_pose=decision["execution_pose"])
    execute(env, decision)
    log.update(action="DIRECT", end_time=float(env.sim.data.time[0]))


def adjust(env, g, pair, log, bank, snapshot):
    log["action"] = "MOVE"
    status = move(env, g, pair, log)
    log.update(move_result=status, end_time=float(env.sim.data.time[0]))
    if status in ("placed", "trial_failed"):
        refreshed = observe(env, bank)
        if refreshed is not None:
            install(env, refreshed, snapshot)
            log["new_candidates"] = len(refreshed["scores"])
            return refreshed, status
        log["new_candidates"] = 0
        return None, "no_candidates"
    return None, status


def episode(env, args, snapshot, bank, network, rounds):
    tried = []
    if not args.max_adjustments:
        rounds.append(dict(candidates=len(bank["scores"])))
        direct(env, args, snapshot, rounds[-1])
        return "formal", 0
    while True:
        assessment, candidates, recommend = assess(args, bank, snapshot, env.sim.mj_model)
        log = dict(assessment=assessment, candidates=len(candidates),
                   start_time=float(env.sim.data.time[0]), action="STOP")
        rounds.append(log)
        if assessment["placement_suitability"] == "good" or len(tried) >= args.max_adjustments:
            break

        recommendation = recommend(network[1]["examples"])
        poses = predict(network, recommendation["contacts"])
        g = geometry(env)
        grips = grasps(g, bank, candidates, recommendation["temporary_ids"])
        pairs = moves(g, grips, poses, recommendation, tried)
        log.update(T_SO=np.linalg.solve(g.support, g.hammer).tolist(), recommendation=recommendation,
                   predicted_T_SO=poses.tolist(), feasible_moves=len(pairs))
        if not pairs:
            break
        tried.append(pairs[0])
        bank, reason = adjust(env, g, pairs[0], log, bank, snapshot)
        if bank is None:
            return reason, len(tried)

    direct(env, args, snapshot, log)
    return "formal", len(tried)


def compare(path, rows):
    with path.open() as stream:
        baseline = {r["root_scene_id"]: r["metrics"]["task_success"] for r in map(json.loads, stream)}
    changes = np.array([r["task_success"] - baseline[r["scene_id"]] for r in rows])
    print(dict(failure_to_success=int((changes > 0).sum()), success_to_failure=int((changes < 0).sum()),
               success_delta_pp=100 * changes.mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--split", default="eval", choices=("train", "eval"))
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--scene-id", type=int)
    parser.add_argument("--knowledge", type=Path, default=Path("weight/prior_dataset/v1/prior_knowledge.jsonl"))
    parser.add_argument("--vlm-config", type=Path, default=Path("vlm_reward/configs/vlm_qwen38_flash.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-adjustments", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=Path("weight/regrasp/placement.pt"))
    parser.add_argument("--direct-trace", type=Path, help="同一组根场景的直接组 trace，用于配对比较")
    args = parser.parse_args()
    network = load(args.checkpoint) if args.max_adjustments else None
    rows = []
    with scenes(args) as (envs, snapshot, roots), args.output.with_suffix(".trace.jsonl").open("w") as trace:
        for root, arrays in roots:
            env = envs[int(arrays["hammer_model_id"][0])]
            install(env, arrays, snapshot, reset=True)
            rounds = []
            reason, count = episode(env, args, snapshot, arrays, network, rounds)
            values = metrics(env)
            rows.append(dict(scene_id=root, **values))
            recorded = dict(values)
            if not recorded["hit_count"]:
                recorded["mean_force"] = None
            print(json.dumps(dict(root_scene_id=root, rounds=rounds, adjustments=count,
                                  reason=reason, metrics=recorded), ensure_ascii=False), file=trace, flush=True)
            print(f"root={root} moves={count} reason={reason} success={values['task_success']}", flush=True)
    mode = "placement" if args.max_adjustments else "direct"
    summary = evaluation_summary(mode, {key: np.array([r[key] for r in rows]) for key in rows[0]})
    write_evaluation_csv(args.output, [summary])
    print(summary)
    if args.direct_trace:
        compare(args.direct_trace, rows)


if __name__ == "__main__":
    main()
