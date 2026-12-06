"""用一次 VLM 请求评价当前策略并修正奖励，沿最佳 checkpoint 续训。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from generation.rewards import mean_strike_force

from .api_client import design
from .reward_schema import AVAILABLE_FORMULAS, AVAILABLE_TERMS, reflection_schema
from .rgbd_context import image_input, reward_reference_inputs
from .suspended_grasp import render_grasps

ROOT = Path(__file__).resolve().parent
TASK_METRICS = ("stability", "task_success", "mean_force")


def frame_image_inputs(directory, index):
    for frame in index:
        with Image.open(directory / frame["file"]) as image:
            yield image_input(image)


def feedback_context(metrics, names, index):
    summary = {}
    episodes = {name: metrics[name].tolist() for name in ("scene_id", "candidate_id")}
    for name in names:
        values = metrics[name]
        if name == "mean_force":
            values = sum(metrics[f"strike_force_{i}"] for i in (1, 2, 3)) / metrics["hit_count"]
            summary[name] = dict(mean=float(mean_strike_force(metrics)), median=float(np.nanmedian(values)),
                                 p90=float(np.nanquantile(values, 0.9)))
        else:
            summary[name] = dict(mean=float(values.mean()), median=float(np.median(values)),
                                 p90=float(np.quantile(values, 0.9)))
        episodes[name] = values.tolist()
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


def reflect(config, mapping, recipe, feedback_dir, recipe_id, *, data_file, version, history):
    frames = feedback_dir / "frames"
    index = json.loads((frames / "index.json").read_text())
    bionic_frames = feedback_dir / "bionic_frames"
    with np.load(feedback_dir / "metrics.npz") as metrics, np.load(data_file) as bank:
        task = feedback_context(metrics, TASK_METRICS, index)
        bionic_index = render_grasps(bank, metrics, bionic_frames)
    task_metrics = {name: task["metrics_summary"][name]["mean"] for name in ("task_success", "mean_force")}
    bionic = dict(mapping_latent=mapping, mapping_prior=recipe["mapping_prior"], frame_index=bionic_index)
    generation = recipe["generation"]
    reference_counts, images = reward_reference_inputs(generation["hand_image"])
    images.extend(frame_image_inputs(bionic_frames, bionic_index))
    images.extend(frame_image_inputs(frames, index))
    context = dict(task_id=recipe["task_id"], description=generation["description"],
                   available_terms=AVAILABLE_TERMS, available_formulas=AVAILABLE_FORMULAS,
                   current_recipe=recipe, bionic=bionic, task=task, reference_image_counts=reference_counts,
                   evaluation=dict(task_metrics=task_metrics, history=history.copy()))
    prompt = (ROOT / "prompts/gripper_characteristics.md").read_text(encoding="utf-8")
    prompt += "\n\n" + (ROOT / config["reflection_prompt"]).read_text()
    result, response_id = design(config, prompt, context,
                                 images, schema=reflection_schema(), name="reward_reflection")
    current = dict(version=version, task_metrics=task_metrics, **result.pop("evaluation"),
                   model=config["model"], response_id=response_id)
    history.append(current)
    evaluation = dict(current, history=history.copy())
    (feedback_dir / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n")
    next_recipe = dict(recipe, **result, recipe_id=recipe_id, version="2.0",
                       generation=dict(generation, model=config["model"], response_id=response_id,
                                       parent_recipe_id=recipe["recipe_id"], feedback_dir=str(feedback_dir),
                                       rationale=result["rationale"]))
    return next_recipe, evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-recipe", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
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
    mapping = json.loads(args.mapping.read_text())
    output = args.output_dir.resolve()
    prior_dir = ROOT.parent / "weight/prior_dataset/test_002"
    recipe_path = args.initial_recipe
    runtime = ["--seed", str(args.seed), "--device", args.device]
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
        feedback_dir = output / f"feedback_v{version}"
        subprocess.run([sys.executable, "-m", "hammer_rl.evaluate", *data_args, *runtime,
                        "--split", "eval", "--policy", "trained", "--selection", "sdk",
                        "--checkpoint", str(checkpoint), "--episodes", "0", "--headless",
                        "--output", str(feedback_dir / "metrics.npz"),
                        "--feedback-dir", str(feedback_dir / "frames")], check=True)
        recipe = json.loads(recipe_path.read_text())
        next_recipe_path = output / f"reward_v{version + 1}.json"
        next_recipe, evaluation = reflect(config, mapping, recipe, feedback_dir, next_recipe_path.stem,
                                          data_file=args.data_file, version=version, history=history)
        print(f"Evaluation v{version}: bionic={evaluation['bionic']}; task={evaluation['task']}", flush=True)
        subprocess.run([sys.executable, "-m", "vlm_prior_dataset.collect", *data_args, *runtime,
                        "--checkpoint", str(checkpoint), "--num-envs", str(args.num_envs),
                        "--output-dir", str(prior_dir)], check=True)
        subprocess.run([sys.executable, "-m", "vlm_prior_dataset.extract",
                        "--input-dir", str(prior_dir)], check=True)
        if version < rounds:
            recipe_path = next_recipe_path
            recipe_path.write_text(json.dumps(next_recipe, ensure_ascii=False, indent=2) + "\n")
            recipe_args = ["--resume", str(checkpoint), "--reward-recipe-override", str(recipe_path)]


if __name__ == "__main__":
    main()
