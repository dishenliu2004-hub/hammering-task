"""用一次 VLM 请求评估当前与历史版本的训练效果，自主决定是否修改奖励并沿最佳 checkpoint 续训。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from generation.grippers import OP3, add_gripper_argument
from generation.measurements import mean_strike_force
from vlm_prior_dataset.retrieve import retrieve_priors

from .api_client import design
from .observables import observable_context
from .program import MATH, check_recipe
from .reward_schema import PROGRAM_VERSION, reflection_schema
from .rgbd_context import hand_image_inputs, image_input
from .signals import SIGNALS

ROOT = Path(__file__).resolve().parent
TASK_METRICS = ("task_success", "mean_force")
SUMMARY_METRICS = (*TASK_METRICS, "hit_count", "lift_height", "lift_success", "max_penetration",
                   "executed_width_m", "drop", "reward")


def _validate_reflection(result):
    if result["update_reward"]:
        check_recipe(result)


def frame_image_inputs(directory, index):
    for frame in index:
        with Image.open(directory / frame["file"]) as image:
            yield image_input(image)


def feedback_context(metrics, index):
    summary = {}
    episodes = {name: metrics[name].tolist() for name in ("scene_id", "candidate_id")}
    names = [*SUMMARY_METRICS,
             *(key for key in metrics if key.startswith(("vlm_signal_", "vlm_obs_", "vlm_metric_")))]
    for name in names:
        values = metrics[name]
        finite = values[np.isfinite(values)]
        mean = float(finite.mean()) if finite.size else None
        if name == "mean_force":
            mean = float(mean_strike_force(metrics)) if metrics["hit_count"].sum() else None
        summary[name] = dict(mean=mean, valid=int(finite.size),
                             median=float(np.median(finite)) if finite.size else None,
                             p90=float(np.quantile(finite, 0.9)) if finite.size else None)
        episodes[name] = [float(v) if np.isfinite(v) else None for v in values]
    fields = ("episode", "scene_id", "candidate_id", "stage", "file", *names)
    return dict(metrics_summary=summary, episode_metrics=episodes,
                frame_index=[{key: value for key, value in frame.items() if key in fields}
                             for frame in index])


def train(args):
    command = [sys.executable, "-u", "-m", "hammer_rl.train", *args]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith("checkpoint: "):
                checkpoint = Path(line.removeprefix("checkpoint: ").strip())
        subprocess.CompletedProcess(command, process.wait()).check_returncode()
    return checkpoint.with_name("model_best.pt")


def reflect(config, recipe, feedback_dir, recipe_id, *, knowledge_file, version, history, gripper):
    frames = feedback_dir / "frames"
    index = json.loads((frames / "index.json").read_text())
    with np.load(feedback_dir / "metrics.npz") as metrics:
        task = feedback_context(metrics, index)
    task_metrics = {name: task["metrics_summary"][name]["mean"] for name in TASK_METRICS}
    generation = recipe["generation"]
    gripper_image = "omnipicker3.png" if gripper == OP3 else "omnipicker.png"
    images = [*hand_image_inputs(ROOT.parent / "data/gripper_picture" / gripper_image),
              *frame_image_inputs(frames, index)]
    recipe_fields = ("observables", "operators", "metrics", "reward", "mapping_prior", "rationale")
    current_program = {k: recipe[k] for k in ("recipe_id", *recipe_fields) if k in recipe}
    context = dict(task_id=recipe["task_id"], description=generation["description"],
                   signals=SIGNALS, **observable_context(), math_functions=sorted(MATH),
                   current_recipe=current_program, task=task,
                   evaluation=dict(task_metrics=task_metrics, history=history.copy()))
    context.update(retrieve_priors(knowledge_file))
    gripper_prompt = ("prompts/omnipicker-3_characteristics.md" if gripper == OP3
                      else "prompts/gripper_characteristics.md")
    prompt = (ROOT / gripper_prompt).read_text(encoding="utf-8")
    prompt += "\n\n" + (ROOT / config["reflection_prompt"]).read_text(encoding="utf-8")
    prompt += "\n\n" + (ROOT / "prompts/reward_program.md").read_text(encoding="utf-8")
    result, response_id = design(config, prompt, context, images,
                                 schema=reflection_schema(), name="reward_reflection",
                                 validate=_validate_reflection)
    eval_text = result.pop("evaluation")
    update_reward = result.pop("update_reward")
    current = dict(
        version=version,
        recipe_id=recipe["recipe_id"],
        recipe={k: recipe[k] for k in recipe_fields if k in recipe},
        task_metrics=task_metrics,
        metrics_summary={k: task["metrics_summary"][k] for k in SUMMARY_METRICS if k in task["metrics_summary"]},
        **eval_text,
        update_reward=update_reward,
        rationale=result["rationale"],
        model=config["model"],
        response_id=response_id,
    )
    history.append(current)
    evaluation = dict(current, history=history.copy())
    (feedback_dir / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n")
    if not update_reward:
        return recipe, evaluation
    metadata = {k: recipe[k] for k in ("task_id", "mapping_ref", "profile_id", "grasp_guidance") if k in recipe}
    next_recipe = dict(metadata, **result, recipe_id=recipe_id, version=PROGRAM_VERSION,
                       generation=dict(generation, model=config["model"], response_id=response_id,
                                       parent_recipe_id=recipe["recipe_id"], feedback_dir=str(feedback_dir),
                                       rationale=result["rationale"]))
    return next_recipe, evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_gripper_argument(parser)
    parser.add_argument("--initial-recipe", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/vlm.yaml")
    parser.add_argument("--total-iterations", type=int, required=True, help="总训练 PPO update 数")
    parser.add_argument("--max-iterations", type=int, required=True, help="每轮内循环的 PPO update 数")
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--hammer-head-extra-mass", type=float, required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    output = args.output_dir.resolve()
    prior_dir = ROOT.parent / ("weight/prior_dataset/omnipicker3/v1" if args.gripper == OP3
                               else "weight/prior_dataset/omnipicker/v1")
    recipe_path = args.initial_recipe.resolve()
    runtime = ["--seed", str(args.seed), "--device", args.device, "--gripper", args.gripper]
    data_args = ["--data-file", str(args.data_file)]
    recipe_args = [*data_args, "--split", "train", "--reward-recipe", str(recipe_path),
                   "--hammer-head-extra-mass", str(args.hammer_head_extra_mass)]
    rounds = (args.total_iterations + args.max_iterations - 1) // args.max_iterations
    history = []
    for version in range(1, rounds + 1):
        iterations = min(args.max_iterations, args.total_iterations - (version - 1) * args.max_iterations)
        checkpoint = train([*recipe_args, *runtime,
                            "--max-iterations", str(iterations), "--num-envs", str(args.num_envs),
                            "--start-iteration", str((version - 1) * args.max_iterations),
                            "--log-dir", str(output / f"ppo_v{version}")])
        subprocess.run([sys.executable, "-m", "vlm_prior_dataset.collect", *data_args, *runtime,
                        "--checkpoint", str(checkpoint), "--num-envs", str(args.num_envs),
                        "--output-dir", str(prior_dir)], check=True)
        subprocess.run([sys.executable, "-m", "vlm_prior_dataset.extract",
                        "--input-dir", str(prior_dir)], check=True)
        feedback_dir = output / f"feedback_v{version}"
        subprocess.run([sys.executable, "-m", "hammer_rl.evaluate", *data_args, *runtime,
                        "--split", "eval", "--policy", "trained", "--selection", "sdk",
                        "--checkpoint", str(checkpoint), "--episodes", "0", "--headless",
                        "--output", str(feedback_dir / "metrics.npz"),
                        "--feedback-dir", str(feedback_dir / "frames")], check=True)
        recipe = json.loads(recipe_path.read_text())
        next_recipe_path = output / f"reward_v{version + 1}.json"
        next_recipe, evaluation = reflect(config, recipe, feedback_dir, next_recipe_path.stem,
                                          knowledge_file=prior_dir / "prior_knowledge.jsonl",
                                          version=version, history=history, gripper=args.gripper)
        print(f"Evaluation v{version} (recipe={recipe['recipe_id']}, update_reward={evaluation['update_reward']}): "
              f"task={evaluation['task']}", flush=True)
        if version < rounds:
            if evaluation["update_reward"]:
                recipe_path = next_recipe_path
                recipe_path.write_text(json.dumps(next_recipe, ensure_ascii=False, indent=2) + "\n")
                recipe_args = ["--resume", str(checkpoint), "--reward-recipe-override", str(recipe_path)]
            else:
                recipe_args = ["--resume", str(checkpoint)]


if __name__ == "__main__":
    main()
