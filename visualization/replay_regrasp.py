"""在原生 MuJoCo 窗口中离线回放 regrasp.evaluate 的完整执行过程（调姿搬放与正式抓取三击）。

N 下一场景，P 上一场景，R 重放当前场景，空格暂停/继续。

cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer
MUJOCO_GL=glfw python -m visualization.replay_regrasp \
  --trace weight/hammer_rl/vlm_grasp_test/regrasp_20261229_183126/placement.trace.jsonl
"""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import mujoco
import mujoco.viewer
import numpy as np
from mjlab.envs import ManagerBasedRlEnv

from generation.actions import DT
from generation.grasp_hammer import candidate_to_mount
from generation.grippers import add_gripper_argument
from generation.observations import sync_data
from hammer_rl.env_cfg import make_env_cfg
from regrasp.evaluate import execute, install, single_scene
from regrasp.placement import geometry, move, observe, transfer_path, vlm_grip


class _Interrupt(Exception):
    pass


def _overlay(viewer, run_name, index, total, record, hammer_id, round_id, step, state):
    metrics = record["metrics"]
    force = metrics["mean_force"]
    force_text = f"{force:.2f} N" if force is not None else "-"
    suitability = step.get("assessment", {}).get("placement_suitability", "-")
    action = step["action"]
    if action == "MOVE":
        action = f"MOVE (cand={step['candidate_id']} goal={step['goal_id']} -> {step['move_result']})"
    elif action == "DIRECT":
        action = f"DIRECT (cand={step['formal_candidate_id']})"
    viewer.set_texts((
        mujoco.mjtFontScale.mjFONTSCALE_100.value,
        mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
        "Regrasp replay\nScene\nRound\nAssessment\nTrace action\nTrace outcome\nStatus\nControls",
        f"{run_name}\n"
        f"root {record['root_scene_id']} | hammer-{hammer_id} ({index + 1}/{total})\n"
        f"{round_id + 1}/{len(record['rounds'])}\n"
        f"{suitability}\n"
        f"{action}\n"
        f"{record['reason']} | hits {int(metrics['hit_count'])}/3"
        f" | success {int(metrics['task_success'])} | {force_text}\n"
        f"{state}\n"
        "N / P scene | R replay | Space pause",
    ))


def _replay_move(env, arrays, step):
    g = geometry(env)
    release = np.asarray(step["T_SO_release"])
    if "T_WG_path" in step:
        grip = vlm_grip(g, step)
        path = np.asarray(step["T_WG_path"])
    else:
        # 旧记录只有参考候选和释放目标，按原来的试提、外绕和分段下放回放。
        cid = step["candidate_id"]
        mount = candidate_to_mount(arrays, cid, gripper=env.cfg.gripper)
        grip = vlm_grip(g, dict(candidate_id=cid, execution_pose=mount))
        path = transfer_path(g, grip["path"][-1], grip["relative"], release)
    pair = dict(grip=grip, path=path, goal_id=step["goal_id"], rank=step["rule_rank"],
                release=release, rest=np.asarray(step["T_SO_rest"]))
    move(env, g, pair, {})


def _replay_direct(env, step):
    bank = env.hammer.bank
    decision = dict(scene_id=0, candidate_id=0, execution_pose=step["execution_pose"],
                    **{k: bank[k][0].cpu().numpy() for k in ("translations", "rotations", "widths", "depths")})
    execute(env, decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_gripper_argument(parser)
    parser.add_argument("--trace", type=Path, required=True, help="regrasp.evaluate 生成的 placement.trace.jsonl")
    parser.add_argument("--data-file", type=Path, help="离线场景缓存 .npz，默认读取 trace 同目录下的 .npz")
    parser.add_argument("--scene-id", type=int, help="只回放指定的 root_scene_id")
    parser.add_argument("--speed", type=float, default=1.0, help="播放倍率（默认 1.0）")
    parser.add_argument("--hold", type=float, default=1.5, help="单场景结束后的停留秒数（默认 1.5）")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    if args.scene_id is not None:
        records = [record for record in records if record["root_scene_id"] == args.scene_id]
    if not records:
        raise SystemExit("没有可回放的场景")
    data_file = args.data_file or next(args.trace.parent.glob("*.npz"))
    with np.load(data_file) as bank:
        source = dict(bank)
    source.setdefault("hammer_model_id", np.ones(len(source["qpos"]), dtype=np.int64))

    run_name = args.trace.parent.name
    pending_step = 0
    pending_reload = False
    paused = False

    def key_callback(key):
        nonlocal pending_step, pending_reload, paused
        if key == ord("N"):
            pending_step += 1
        elif key == ord("P"):
            pending_step -= 1
        elif key == ord("R"):
            pending_reload = True
        elif key == 32:
            paused = not paused

    roots = [record["root_scene_id"] for record in records]
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "scene.npz"
        envs, datas = {}, {}
        model_ids, first = np.unique(source["hammer_model_id"][roots], return_index=True)
        try:
            for hammer_id, first_index in zip(model_ids.tolist(), first):
                np.savez(snapshot, **single_scene(source, roots[first_index]))
                cfg = make_env_cfg(float(source["hammer_head_extra_mass"]), data_file=snapshot,
                                   gripper=args.gripper, hammer_model_id=hammer_id, num_envs=1, split="eval",
                                   seed=args.seed, training=False)
                cfg.randomize_physics = cfg.auto_reset = False
                cfg.events.pop("physics")
                envs[hammer_id] = ManagerBasedRlEnv(cfg, device=args.device)
                datas[hammer_id] = mujoco.MjData(envs[hammer_id].sim.mj_model)

            active_id = int(source["hammer_model_id"][roots[0]])
            substep = 0
            sync_data(envs[active_id], datas[active_id])

            with mujoco.viewer.launch_passive(
                envs[active_id].sim.mj_model, datas[active_id], key_callback=key_callback
            ) as viewer:
                def hook(target_env, target_data):
                    stride = target_env.action_manager.get_term("grasp").substeps
                    real_step = target_env.sim.step

                    def stepped():
                        nonlocal substep
                        real_step()
                        substep += 1
                        if substep % stride == 0:
                            while paused and viewer.is_running() and not (pending_step or pending_reload):
                                viewer.sync()
                                time.sleep(0.02)
                            if pending_step or pending_reload or not viewer.is_running():
                                raise _Interrupt()
                            start = time.monotonic()
                            with viewer.lock():
                                sync_data(target_env, target_data)
                            viewer.sync()
                            time.sleep(max(0.0, DT / args.speed - (time.monotonic() - start)))

                    target_env.sim.step = stepped

                for hammer_id, target_env in envs.items():
                    hook(target_env, datas[hammer_id])

                def hold(seconds, *, until_key=False):
                    deadline = time.monotonic() + seconds
                    while viewer.is_running() and not (pending_step or pending_reload):
                        viewer.sync()
                        if not until_key and not paused and time.monotonic() >= deadline:
                            break
                        time.sleep(0.02)

                index = 0
                while viewer.is_running():
                    record = records[index]
                    root = record["root_scene_id"]
                    arrays = single_scene(source, root)
                    hammer_id = int(arrays["hammer_model_id"][0])
                    env, data = envs[hammer_id], datas[hammer_id]
                    substep = 0
                    install(env, arrays, snapshot, reset=True)
                    if hammer_id != active_id:
                        sync_data(env, data)
                        sim = viewer._get_sim()
                        if sim is None:
                            break
                        with viewer.lock():
                            cam = (viewer.cam.type, viewer.cam.fixedcamid, viewer.cam.trackbodyid,
                                   viewer.cam.lookat.copy(), viewer.cam.distance,
                                   viewer.cam.azimuth, viewer.cam.elevation)
                        sim.load(env.sim.mj_model, data, "")
                        with viewer.lock():
                            (viewer.cam.type, viewer.cam.fixedcamid, viewer.cam.trackbodyid,
                             viewer.cam.lookat[:], viewer.cam.distance,
                             viewer.cam.azimuth, viewer.cam.elevation) = cam
                        active_id = hammer_id
                    else:
                        with viewer.lock():
                            sync_data(env, data)
                    try:
                        for round_id, step in enumerate(record["rounds"]):
                            _overlay(viewer, run_name, index, len(records), record, hammer_id,
                                     round_id, step, "running")
                            viewer.sync()
                            print(f"root={root} hammer={hammer_id} round={round_id + 1}/{len(record['rounds'])} "
                                  f"action={step['action']} reason={record['reason']} "
                                  f"success={int(record['metrics']['task_success'])}", flush=True)
                            if step["action"] == "MOVE":
                                _replay_move(env, arrays, step)
                                if (round_id + 1 < len(record["rounds"])
                                        and record["rounds"][round_id + 1]["action"] == "MOVE"
                                        and "T_WG_path" not in record["rounds"][round_id + 1]):
                                    arrays = observe(env, arrays)
                                    install(env, arrays, snapshot)
                            elif step["action"] == "DIRECT":
                                _replay_direct(env, step)
                        with viewer.lock():
                            sync_data(env, data)
                        _overlay(viewer, run_name, index, len(records), record, hammer_id,
                                 len(record["rounds"]) - 1, record["rounds"][-1], "finished")
                        hold(args.hold, until_key=index == len(records) - 1)
                    except _Interrupt:
                        pass

                    if pending_step or pending_reload:
                        index = (index + pending_step) % len(records)
                        pending_step = 0
                        pending_reload = False
                    elif index < len(records) - 1:
                        index += 1
        finally:
            for env in envs.values():
                env.close()


if __name__ == "__main__":
    main()
