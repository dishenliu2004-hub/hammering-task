"""使用原生 manager env 和 PPO 训练锤击策略。"""

import argparse
from contextlib import redirect_stdout
from copy import copy
from dataclasses import asdict
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from .collection import HammerTrainingEnv, hammer_groups
from .env_cfg import make_env_cfg
from generation.curriculum import SGS_PARAMS
from generation.grippers import add_gripper_argument
from generation.resets import restore_start
from generation.measurements import mean_strike_force
from .rl_cfg import ROLLOUT_STEPS, ppo_cfg


class _SgsRunner(MjlabOnPolicyRunner):
    def save(self, path, infos=None):
        states = {h: term.state_dict() for h, term in self.env.curricula.items()}
        super().save(path, infos={**(infos or {}), "scene_sgs": states})


def _training_groups(args, config):
    with np.load(args.data_file) as bank:
        ids = bank["hammer_model_id"]
        if config["split"] == "train":
            ids = ids[bank["split"] == 0]
    seed = args.seed
    for model_id, _, n in hammer_groups(ids, args.num_envs):
        if n:
            cfg = make_env_cfg(args.hammer_head_extra_mass, data_file=args.data_file,
                gripper=config["gripper"], hammer_model_id=model_id, num_envs=n,
                split=config["split"], seed=seed, reward_recipe=args.reward_recipe)
            cfg.curriculum["scene_sgs"].params = config["scene_sgs"]
            yield HammerTrainingEnv(cfg, device=args.device)
            # mjlab 设置全局随机种子，后续型号沿用同一随机序列。
            seed = None


class _TrainingVecEnv(VecEnv):
    """各锤子独立仿真和 SGS，按型号顺序合并成一个 PPO 向量环境。"""

    def __init__(self, groups):
        self.groups = [RslRlVecEnvWrapper(env) for env in groups]
        first = self.groups[0]
        self.cfg, self.device = first.cfg, first.device
        self.num_actions, self.max_episode_length = first.num_actions, first.max_episode_length
        self.num_envs = sum(group.num_envs for group in self.groups)
        self.curricula = {
            group.cfg.hammer_model_id: group.unwrapped.curriculum_manager.get_term_cfg("scene_sgs").func
            for group in self.groups
        }

    @property
    def unwrapped(self):
        return self

    @property
    def common_step_counter(self):
        return self.groups[0].unwrapped.common_step_counter

    @common_step_counter.setter
    def common_step_counter(self, value):
        for group in self.groups:
            group.unwrapped.common_step_counter = value

    def get_observations(self):
        return torch.cat([group.get_observations() for group in self.groups])

    def reset(self):
        for group in self.groups:
            group.reset()

    def close(self):
        for group in self.groups:
            group.close()

    def bind_algorithm(self, alg):
        self.alg = alg
        self.sample = alg.act
        self.second_batch = None
        alg.act = self._act

    def _act(self, obs):
        if self.second_batch is not None:
            self.alg.transition = self.second_batch[0]
            return self.alg.transition.actions
        # 新一轮按物理世界顺序派发，上一批结果按样本顺序交给 runner。
        obs = self.get_observations()
        # 每轮采样前更新统计，随后冻结至本轮 PPO 优化结束。
        for model in (self.alg.actor, self.alg.critic):
            model.obs_normalizer.train()
            model.update_normalization(obs)
            model.obs_normalizer.eval()
        return self.sample(obs)

    def step(self, actions):
        if self.second_batch is not None:
            _, result = self.second_batch
            self.second_batch = None
            return result

        n = self.num_envs
        size = ROLLOUT_STEPS * n
        post_reset = self.alg.transition.observations.new_empty(size)
        rewards = torch.empty(size, device=self.device)
        metrics = {name: torch.empty_like(rewards) for name in self.cfg.metrics}
        placements = torch.empty(size, dtype=torch.long, device=self.device)
        curriculum_logs = [{} for _ in range(ROLLOUT_STEPS)]
        sample_groups = [[] for _ in range(ROLLOUT_STEPS)]
        sample_groups[0].append(copy(self.alg.transition))

        caller = torch.cuda.current_stream(self.device)
        offset = 0
        for group in self.groups:
            env = group.unwrapped
            end = offset + env.num_envs
            env._stream.wait_stream(caller)
            with torch.cuda.stream(env._stream):
                self._collect(env, actions[offset:end], offset, post_reset, rewards, metrics,
                              placements, curriculum_logs, sample_groups)
            caller.wait_stream(env._stream)
            offset = end

        hits = metrics["hit_count"]
        rates = {"lift_success": metrics["lift_success"], "valid_strike": metrics["valid_strike"],
                 "two_hit_success": (hits >= 2).float(), "three_hit_completion": (hits == 3).float()}
        # runner 会再次平均各批日志，因此每批共用这些整轮汇总值。
        iteration_metrics = {
            "Episode_Metrics/mean_force": mean_strike_force(metrics),
            "Episode_Metrics/two_hit_success": rates["two_hit_success"].mean(),
            "Episode_Metrics/three_hit_completion": rates["three_hit_completion"].mean(),
        }
        force_fields = ("hit_count", "strike_force_1", "strike_force_2", "strike_force_3")
        for source_type in range(5):
            selected = placements == source_type
            prefix = f"Episode_Metrics/source_type_{source_type}"
            iteration_metrics.update({f"{prefix}/{name}": values[selected].mean()
                                      for name, values in rates.items()})
            iteration_metrics[f"{prefix}/mean_force"] = mean_strike_force(
                {name: metrics[name][selected] for name in force_fields})
            iteration_metrics[f"Curriculum/scene_sgs/source_type_{source_type}_probability"] = (
                sum(group.num_envs * group.unwrapped.hammer.sampling_weights[
                    group.unwrapped.hammer.bank["source_type"] == source_type].sum()
                    for group in self.groups) / n)

        ready = []
        done = torch.ones(n, dtype=torch.long, device=self.device)
        for batch, group in enumerate(sample_groups):
            rows = slice(batch * n, (batch + 1) * n)
            transition = group[0]
            if len(group) > 1:
                for name in ("observations", "actions", "values", "actions_log_prob"):
                    if getattr(transition, name) is not None:
                        setattr(transition, name, torch.cat([getattr(t, name) for t in group]))
                if transition.distribution_params is not None:
                    transition.distribution_params = tuple(torch.cat(parts) for parts in
                        zip(*(t.distribution_params for t in group)))
            log = curriculum_logs[batch]
            log.update({f"Episode_Metrics/{name}": value[rows].mean() for name, value in metrics.items()})
            log.update(iteration_metrics)
            for name, term in self.cfg.rewards.items():
                log[f"Episode_Reward/{name}"] = log[f"Episode_Metrics/{name}"] * term.weight
            log["Episode_Termination/attempt_complete"] = n
            log["Train/total_reward"] = rewards[rows].mean()
            ready.append((transition, (post_reset[rows], rewards[rows], done, {"log": log})))
        self.alg.transition, result = ready[0]
        self.second_batch = ready[1] if len(ready) == 2 else None
        return result

    def _collect(self, env, actions, offset, post_reset, rewards, metrics,
                 placements, curriculum_logs, sample_groups):
        n = env.num_envs
        size = ROLLOUT_STEPS * n
        worlds = env._all_envs
        slots = worlds + offset
        source_types = env.hammer.bank["source_type"]
        logged = 0
        waiting = []
        env.start_attempts(worlds, actions)
        started, completed = n, 0
        while completed < size:
            ids, reward, scores = env.advance()
            rows = slots[ids]
            rewards[rows] = reward
            placements[rows] = source_types[env.hammer.scene_id[ids]]
            for name, value in scores.items():
                metrics[name][rows] = value
            completed += len(ids)
            obs, extras = env.reset(env_ids=ids)
            obs = TensorDict(obs, batch_size=[n])[ids]
            post_reset[rows] = obs
            if completed // n > logged:
                env.common_step_counter += 1
                log = curriculum_logs[logged]
                for key, value in extras["log"].items():
                    if key.startswith("Curriculum/"):
                        log[key] = log.get(key, 0) + value * n / self.num_envs
                logged += 1

            count = min(len(ids), size - started)
            if count:
                # 第二批仍按全局型号顺序连续排布，局部按重新派发的先后排布。
                first = self.num_envs + offset + started - n
                slots[ids[:count]] = torch.arange(first, first + count, device=self.device)
                action = self.sample(obs[:count])
                sample_groups[1].append(copy(self.alg.transition))
                env.start_attempts(ids[:count], action)
                started += count
            if count < len(ids) and completed < size:
                waiting.append(ids[count:])

        # MJWarp 始终整批积分。恢复收尾期间空闲世界已经抽好的初态，下一轮沿用同一观测。
        if waiting:
            idle = torch.cat(waiting)
            env.sim.reset(idle)
            restore_start(env, idle, env.hammer.candidate_id[idle])
            env.sim.forward()


def _enable_best_checkpoint(runner, run_dir, *, recipe_changed=False):
    best_path = run_dir / "model_best.pt"
    best_score = (
        torch.load(best_path, map_location="cpu", weights_only=False)["infos"]["best_score"]
        if not recipe_changed and best_path.exists() else float("-inf")
    )
    log = runner.logger.log

    def log_with_best(**kwargs):
        nonlocal best_score
        # 原日志方法会清空 ep_extras，先读取本轮指标。
        score = torch.stack([info["Train/total_reward"] for info in runner.logger.ep_extras]).mean().item()
        with redirect_stdout(StringIO()) as output:
            log(**kwargs)
        for line in output.getvalue().splitlines():
            label = line.split(":", 1)[0].strip()
            if (
                "Learning iteration " in line
                or label.startswith("Episode_Reward/")
                or label in ("Train/total_reward", "Total steps", "Iteration time")
                or (label.startswith("Mean ") and label.endswith(" loss"))
            ):
                print(line)
        if score > best_score:
            best_score = score
            runner.save(str(best_path), infos={
                "best_score": best_score,
                "env_state": {"common_step_counter": runner.env.unwrapped.common_step_counter},
            })

    runner.logger.log = log_with_best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_gripper_argument(parser)
    parser.add_argument("--data-file", default="weight/hammer_rl/reset_bank_ab_256.npz")
    parser.add_argument("--split", choices=("train", "all"), default="train")
    parser.add_argument("--reward-recipe", type=Path, help="离线 RewardRecipe JSON；省略时沿用原奖励")
    parser.add_argument("--reward-recipe-override", type=Path, help="本次续训采用的配方")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--max-iterations", type=int, default=5000, help="本次追加的 update 数")
    parser.add_argument("--start-iteration", type=int, help="本次训练的起始 update 编号")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--reset-scene-sgs",
        action="store_true",
        help="续训时使用本次数据路径和当前课程配置，清空课程状态并保留模型和优化器",
    )
    parser.add_argument("--init-from", type=Path, help="PPO 同结构权重初始化，不恢复优化器")
    parser.add_argument("--hammer-head-extra-mass", type=float, default=0.0)
    parser.add_argument("--log-dir", type=Path)
    args = parser.parse_args()
    recipe_changed = False
    if args.resume:
        run_dir = args.log_dir or args.resume.resolve().parent
        config = json.loads((args.resume.resolve().parent / "run_config.json").read_text())
        if args.log_dir:
            config["seed"] = args.seed
        args.hammer_head_extra_mass = config["hammer_head_extra_mass"]
        if args.reset_scene_sgs:
            # 显式重置课程时采用本次夹爪和缓存路径。
            config["gripper"] = args.gripper
            config["scene_sgs"] = SGS_PARAMS.copy()
            config["data_file"] = str(Path(args.data_file).resolve())
        args.data_file = config["data_file"]
        args.reward_recipe = args.reward_recipe_override or config.get("reward_recipe")
    else:
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        run_dir = args.log_dir or Path("weight/hammer_rl/runs") / stamp
        config = dict(data_file=str(Path(args.data_file).resolve()), split=args.split, gripper=args.gripper,
            hammer_head_extra_mass=args.hammer_head_extra_mass,
            seed=args.seed, scene_sgs=SGS_PARAMS.copy(), rl=asdict(ppo_cfg()))
    if args.reward_recipe is not None and (not args.resume or args.reward_recipe_override):
        recipe = json.loads(args.reward_recipe.read_text())
        recipe_changed = args.resume is not None and config.get("reward_recipe") != str(args.reward_recipe.resolve())
        config.update(reward_recipe=str(args.reward_recipe.resolve()),
                      recipe_id=recipe["recipe_id"], recipe_version=recipe["version"])
    # 续训时也按当前采集批数分配 RSL-RL 存储。
    if ROLLOUT_STEPS not in (1, 2):
        raise ValueError("ROLLOUT_STEPS must be 1 or 2.")
    config["rl"]["num_steps_per_env"] = ROLLOUT_STEPS
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2))
    env = _TrainingVecEnv(_training_groups(args, config))
    train_cfg = config["rl"]
    train_cfg["check_for_nan"] = False
    try:
        runner = _SgsRunner(env, train_cfg, str(run_dir), device=args.device)
        if args.resume:
            infos = runner.load(str(args.resume), map_location=args.device)
            runner.current_learning_iteration += 1
            if not args.reset_scene_sgs:
                for model_id, term in env.curricula.items():
                    term.load_state_dict(infos["scene_sgs"][model_id])
            # wrapper 构造时已经 reset，恢复状态后重新采样初始回合。
            env.reset()
        elif args.init_from:
            checkpoint = torch.load(args.init_from, map_location=args.device, weights_only=False)
            runner.alg.actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
            if "critic_state_dict" in checkpoint:
                runner.alg.critic.load_state_dict(checkpoint["critic_state_dict"], strict=True)
        if args.start_iteration is not None:
            runner.current_learning_iteration = args.start_iteration
        env.bind_algorithm(runner.alg)
        _enable_best_checkpoint(runner, run_dir, recipe_changed=recipe_changed)
        runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)
        checkpoint = run_dir / f"model_{runner.current_learning_iteration}.pt"
        runner.save(str(checkpoint), infos={"env_state": {"common_step_counter": env.unwrapped.common_step_counter}})
        print(f"checkpoint: {checkpoint.resolve()}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
