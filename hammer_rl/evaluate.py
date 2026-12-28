"""从每个场景的 AnyGrasp 或知识库引导抓姿评估并回放锤击。"""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import mujoco
import numpy as np
import torch
from PIL import Image
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply

from .collection import HammerCollectionEnv, candidate_batches, hammer_groups
from .env_cfg import make_env_cfg
from generation.actions import grasp_action_dim, local_residual
from generation.grasp_hammer import EXTRA_DEPTH
from generation.grippers import add_gripper_argument
from generation.measurements import evaluation_summary, mean_strike_force, write_evaluation_csv
from generation.observations import sync_data
from .inference import load_models


class _TerminalMetrics(RecorderTerm):
    def record_pre_reset(self, env_ids):
        grasp = self._env.action_manager.get_term("grasp")
        values = grasp.values if grasp.vlm_signals is None else {**grasp.values, **grasp.vlm_signals.diagnostics}
        self.values = {name: value.clone() for name, value in values.items()}
        for index in range(3):
            self.values[f"hit_{index + 1}"] = grasp.strike_hits[:, index].clone()
            self.values[f"strike_impulse_{index + 1}"] = grasp.strike_impulse[:, index].clone()


@contextmanager
def evaluation_groups(args, model_ids, extra_mass, reward_recipe, *, viewer=False, record_shaping_scores=False):
    """同一型号共用一个模型，indices 始终指向截取并分组之前的请求顺序。"""
    groups = {}
    try:
        for h, indices, count in hammer_groups(model_ids, args.num_envs):
            # 逐组执行，单世界回放也能遍历全部型号。
            n = 1 if viewer else min(len(indices), max(1, count))
            cfg = make_env_cfg(extra_mass, data_file=args.data_file, gripper=args.gripper,
                hammer_model_id=h, num_envs=n, split=args.split, seed=args.seed,
                training=False, reward_recipe=reward_recipe, record_shaping_scores=record_shaping_scores)
            cfg.randomize_physics = False
            cfg.events.pop("physics")
            cfg.recorders["terminal"] = RecorderTermCfg(func=_TerminalMetrics)
            env_type = ManagerBasedRlEnv if viewer else HammerCollectionEnv
            env = env_type(cfg, device=args.device)
            groups[h] = (RslRlVecEnvWrapper(env), indices)
            env.seed(args.seed)
        yield groups
    finally:
        for wrapper, _ in groups.values():
            wrapper.close()


@torch.no_grad()
def save_feedback(groups, model_ids, rows, actions, directory):
    """先按全量表现选取代表尝试，再用各自的锤子模型回放。"""
    wrapper, _ = next(iter(groups.values()))
    term = wrapper.unwrapped.action_manager.get_term("grasp")
    progress = (("task_success", "hit_count", "lift_height") if term.vlm_signals is not None else
                ("task_success", "hit_progress", "grasp_before_swing", "lift_success", "hold_fraction", "capture"))
    ranked = sorted(range(len(rows)), key=lambda i: tuple(rows[i][name] for name in progress))
    indices = [ranked[0], ranked[-1]] if len(ranked) > 1 else ranked
    directory.mkdir(parents=True, exist_ok=True)
    selected = {}
    for i in indices:
        selected.setdefault(model_ids[rows[i]["scene_id"]], []).append(i)
    index = []
    for h, batch in selected.items():
        index.extend(_replay_feedback(groups[h][0], rows, actions, directory, batch))
    (directory / "index.json").write_text(json.dumps(index, indent=2))


def _replay_feedback(wrapper, rows, actions, directory, indices):
    env = wrapper.unwrapped
    data = mujoco.MjData(env.sim.mj_model)
    term = env.action_manager.get_term("grasp")
    pairs = [(rows[i]["scene_id"], rows[i]["candidate_id"]) for i in indices]
    stages = {getattr(term, stage): stage for stage in ("closure_end", "lift_end", "swing_start", "swing_end")}
    outcome_names = (
        "executed_width_m", "max_penetration",
        "lift_success", "grasp_before_swing", "wrap", "seat_closure", "seat_lift", "seat_before_swing",
        "stability", "translation_drift", "rotation_drift", "drop", "recovery_hold", "strike_force_1",
        "strike_force_2", "strike_force_3", "task_success", "hit_progress", "hold_fraction",
    )
    outcome_names = tuple(name for name in outcome_names if name in term.values)
    index = []
    with mujoco.Renderer(env.sim.mj_model, height=240, width=320) as renderer:
        for first, _ in candidate_batches(env, pairs, len(indices)):
            batch = indices[first:first + env.num_envs]
            batch_frames = {episode: [] for episode in batch}

            def capture(grasp):
                stage = stages.get(grasp._substep)
                if stage:
                    for env_id, episode in enumerate(batch):
                        row = rows[episode]
                        sync_data(env, data, env_id)
                        renderer.update_scene(data, camera="fixed")
                        filename = f"episode_{episode}_{stage}.png"
                        Image.fromarray(renderer.render()).save(directory / filename)
                        batch_frames[episode].append(dict(episode=episode, scene_id=row["scene_id"],
                                                          candidate_id=row["candidate_id"], stage=stage, file=filename))
                if grasp._substep == env.cfg.decimation:
                    for env_id, episode in enumerate(batch):
                        outcome = {key: float(grasp.values[key][env_id]) for key in outcome_names}
                        index.extend(dict(frame, **outcome) for frame in batch_frames[episode])

            term.on_physics_step = capture
            replay = [indices[i % len(indices)] for i in range(first, first + env.num_envs)]
            wrapper.step(actions[replay])
    term.on_physics_step = None
    return index


def _write_grasps(path, args, decisions):
    fields = ("scene_id", "candidate_id", "translations", "rotations", "widths", "depths", "execution_pose")
    record = dict(data_file=str(Path(args.data_file).resolve()), split=args.split, seed=args.seed,
                  hammer_head_extra_mass=args.hammer_head_extra_mass,
                  grasps=[{key: item[key] for key in fields} for item in decisions])
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(json.dumps(record, indent=2) + "\n")
        pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_gripper_argument(parser)
    parser.add_argument("--data-file", default="weight/hammer_rl/reset_bank_ab_256.npz")
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--policy", choices=("zero", "trained"), default="zero")
    parser.add_argument("--selection", choices=("sdk", "vlm_prior"), default="sdk")
    parser.add_argument("--knowledge", type=Path, default=Path("weight/prior_dataset/v1/prior_knowledge.jsonl"))
    parser.add_argument("--vlm-config", type=Path, default=Path("vlm_reward/configs/vlm.yaml"))
    parser.add_argument("--vlm-concurrency", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=32, help="最多评估的场景数，0 为全部")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--viewer", choices=("native",))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hammer-head-extra-mass", type=float, default=0.0)
    parser.add_argument("--grasp-depth-offset", type=float, default=0.0,
                        help="相对缓存抓姿沿接近方向的深度偏移（米）")
    parser.add_argument("--output", type=Path, help="保存汇总 CSV 或含局部位姿残差和 OP3 开度增量（米）的逐场景 NPZ")
    parser.add_argument("--resume", action="store_true", help="沿用 --output 对应的抓姿记录，继续 VLM 测试")
    parser.add_argument("--replay-grasps", type=Path, help="读取已保存的 VLM 抓姿，可配合 --viewer native 回放")
    parser.add_argument("--feedback-dir", type=Path, help="输出代表性尝试的阶段关键帧和索引")
    args = parser.parse_args()
    limit = args.episodes or None
    replay = None
    if args.replay_grasps:
        replay = json.loads(args.replay_grasps.read_text())
        args.selection = "vlm_prior"
        args.data_file = replay["data_file"]
        args.split = replay["split"]
        args.seed = replay["seed"]
        args.hammer_head_extra_mass = replay["hammer_head_extra_mass"]
    output_csv = args.output is not None and args.output.suffix.lower() == ".csv"
    replay_file = args.output.with_suffix(".grasps.json") if args.output and args.selection == "vlm_prior" else None
    trained_policy = args.selection == "sdk" and args.policy == "trained"
    if args.episodes < 0 or args.num_envs < 1:
        parser.error("episodes 必须非负，num-envs 必须为正")
    if trained_policy and args.checkpoint is None:
        parser.error("trained 策略需要 --checkpoint")
    with np.load(args.data_file) as source:
        model_ids = source["hammer_model_id"]
        if replay is None:
            scenes = np.flatnonzero(source["split"] == (args.split == "eval"))[:limit].tolist()
        else:
            decisions = replay["grasps"][:limit]
            scenes = [item["scene_id"] for item in decisions]
    if not scenes:
        parser.error("指定划分下没有抓取候选")
    reward_recipe = None
    if trained_policy:
        saved = json.loads((args.checkpoint.parent / "run_config.json").read_text())
        args.hammer_head_extra_mass = saved["hammer_head_extra_mass"]
        reward_recipe = saved.get("reward_recipe")
    policy = load_models(args.checkpoint, args.device)[0] if trained_policy else None
    with evaluation_groups(args, model_ids[scenes], args.hammer_head_extra_mass, reward_recipe,
                           viewer=bool(args.viewer)) as groups:
        if args.selection == "vlm_prior":
            from .vlm_grasp_selection import generate_grasps, update_candidates

            if replay is None:
                previous = (json.loads(replay_file.read_text())["grasps"]
                            if args.resume and replay_file is not None and replay_file.exists() else ())
                decisions = generate_grasps(
                    args.data_file, scenes, {h: w.unwrapped.sim.mj_model for h, (w, _) in groups.items()},
                    args.knowledge, args.vlm_config, gripper_name=args.gripper, concurrency=args.vlm_concurrency,
                    extra_depth=EXTRA_DEPTH + args.grasp_depth_offset,
                    previous=previous,
                    save=partial(_write_grasps, replay_file, args) if replay_file is not None else None)
        print(f"Evaluation: policy={'trained' if trained_policy else 'zero'}, selection={args.selection}, "
              f"scenes={len(scenes)}", flush=True)
        rows = [None] * len(scenes)
        actions = torch.empty((len(scenes), grasp_action_dim(args.gripper)), device=args.device)
        residuals = torch.empty_like(actions)
        completed = 0
        for wrapper, indices in groups.values():
            env, count = wrapper.unwrapped, wrapper.num_envs
            bank = env.hammer.bank
            if args.selection == "vlm_prior":
                pairs = update_candidates(bank, [decisions[i] for i in indices])
            else:
                best = env.hammer.best_candidate.cpu().tolist()
                pairs = [(scenes[i], best[scenes[i]]) for i in indices]
                depth_offset = torch.zeros_like(bank["local_pos"])
                depth_offset[:, 2] = args.grasp_depth_offset
                bank["local_pos"] += quat_apply(bank["local_quat"], depth_offset)
            if args.viewer:
                model, data = env.sim.mj_model, mujoco.MjData(env.sim.mj_model)
                from mujoco import viewer as mj_viewer
                sync_data(env, data)
                context = mj_viewer.launch_passive(model, data)
            else:
                context = nullcontext(None)
            with context as viewer:
                if viewer is not None:
                    def display(term):
                        if term._substep % term.substeps == 0:
                            start = time.monotonic()
                            sync_data(env, data)
                            viewer.sync()
                            time.sleep(max(0.0, 0.02 - (time.monotonic() - start)))
                    env.action_manager.get_term("grasp").on_physics_step = display
                for first, selected_tensor in candidate_batches(env, pairs, len(indices)):
                    batch = indices[first:first + count]
                    selected = selected_tensor.tolist()
                    # 环境会保留本批生成的状态张量，供下一批在上下文外 reset。
                    with torch.no_grad():
                        action = (policy(wrapper.get_observations()) if policy is not None else
                                  torch.zeros((count, env.action_manager.total_action_dim), device=env.device))
                        if args.output and not output_csv:
                            residual = local_residual(action, env.cfg.actions["grasp"],
                                                      bank["widths"][env.hammer.candidate_id])
                            if args.selection == "sdk":
                                residual[:, 2] += args.grasp_depth_offset
                            residuals[batch] = residual[:len(batch)]
                        if viewer is not None:
                            sync_data(env, data)
                        if args.feedback_dir:
                            actions[batch] = action[:len(batch)]
                        _, reward, _, _ = wrapper.step(action)
                        captured = env.recorder_manager.get_term("terminal").values
                    for i, row in enumerate(batch):
                        rows[row] = dict(scene_id=selected[i][0], candidate_id=selected[i][1],
                            reward=float(reward[i]), **{key: float(value[i]) for key, value in captured.items()})
                    completed += len(batch)
                    print(f"Evaluated {completed}/{len(scenes)} episodes", flush=True)
                if replay is not None and viewer is not None and completed == len(scenes):
                    while viewer.is_running():
                        time.sleep(0.02)
        if args.feedback_dir:
            save_feedback(groups, model_ids, rows, actions, args.feedback_dir)
        metrics = {name: np.array([row[name] for row in rows]) for name in rows[0]}
        for name in rows[0]:
            if name in ("scene_id", "candidate_id"):
                continue
            values = metrics[name]
            if name == "mean_force":
                mean = mean_strike_force(metrics)
                p50, p90, maximum = np.nanmedian(values), np.nanquantile(values, .9), np.nanmax(values)
            else:
                mean, p50, p90, maximum = values.mean(), np.median(values), np.quantile(values, .9), values.max()
            print(f"{name}: mean={mean:.6f}, p50={p50:.6f}, p90={p90:.6f}, max={maximum:.6f}")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if output_csv:
                mode = "trained" if trained_policy else args.selection
                write_evaluation_csv(args.output, [evaluation_summary(mode, metrics)])
                print(args.output)
            else:
                np.savez(args.output, residual=residuals.cpu().numpy(), **metrics)
            if replay_file is not None:
                if replay is not None:
                    _write_grasps(replay_file, args, decisions)
                print(replay_file)


if __name__ == "__main__":
    main()
