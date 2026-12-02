"""评估当前 Teacher 的最佳模型，用 VLM 修正奖励并沿最佳 checkpoint 续训。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .api_client import design
from .reward_schema import AVAILABLE_FORMULAS, AVAILABLE_TERMS, reflection_schema
from .rgbd_context import hand_image_inputs, image_input

ROOT = Path(__file__).resolve().parent
FEEDBACK_METRICS = (
    "task_success", "valid_strike", "hit_progress", "strike_force_1", "strike_force_2",
    "strike_force_3", "mean_force", "drop", "lift_success", "grasp_before_swing",
    "hold_fraction", "capture", "wrap", "orientation", "stability", "translation_drift",
    "rotation_drift", "seat_closure", "seat_lift", "seat_before_swing", "recovery_hold",
    "prior_region", "prior_axis", "grasp_u_rl", "grasp_axis_cos2",
)
BIONIC_METRICS = ("grasp_axis_cos2", "prior_region", "prior_axis", "orientation")
TASK_METRICS = ("stability", "task_success", "mean_force")


def bionic_score(metrics):
    objectives = {name: float(metrics[name].mean()) for name in BIONIC_METRICS}
    return dict(objectives=objectives, score=float(np.mean(list(objectives.values()))))


def task_score(metrics):
    force = metrics["mean_force"]
    objectives = dict(stability=float(metrics["stability"].mean()),
                      task_success=float(metrics["task_success"].mean()),
                      mean_force_normalized=float((force / (force + 10.0)).mean()))
    score = (0.1 * objectives["stability"] + 0.5 * objectives["task_success"]
             + 0.4 * objectives["mean_force_normalized"])
    return dict(objectives=objectives, score=score)


def pareto_front(points):
    points = np.asarray(points)
    return [i for i, point in enumerate(points)
            if not np.any(np.all(points >= point, axis=1) & np.any(points > point, axis=1))]


def evaluate_feedback(feedback_dir, version, history):
    with np.load(feedback_dir / "metrics.npz") as metrics:
        bionic = bionic_score({name: metrics[name] for name in BIONIC_METRICS})
        task = task_score({name: metrics[name] for name in TASK_METRICS})
    current = dict(version=version, bionic=bionic, task=task,
                   combined_score=0.3 * bionic["score"] + 0.7 * task["score"])
    history.append(current)
    points = {name: [list(stage[name]["objectives"].values()) for stage in history]
              for name in ("bionic", "task")}
    points["joint"] = [[stage["bionic"]["score"], stage["task"]["score"]] for stage in history]
    fronts = {name: [history[i]["version"] for i in pareto_front(values)]
              for name, values in points.items()}
    preferred = history[int(np.argmax([stage["combined_score"] for stage in history]))]["version"]
    evaluation = dict(current, history=history, pareto_fronts=fronts, preferred_version=preferred)
    (feedback_dir / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n")
    return evaluation


def feedback_context(metrics, names, index):
    summary = {}
    episodes = {name: metrics[name].tolist() for name in ("scene_id", "candidate_id")}
    for name in names:
        values = metrics[name]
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


def reflect(config, mapping, recipe, feedback_dir, recipe_id):
    frames = feedback_dir / "frames"
    index = json.loads((frames / "index.json").read_text())
    with np.load(feedback_dir / "metrics.npz") as metrics:
        bionic = feedback_context(metrics, BIONIC_METRICS, index)
        task = feedback_context(metrics, TASK_METRICS, index)
    bionic.update(mapping_latent=mapping, mapping_prior=recipe["mapping_prior"])
    generation = recipe["generation"]
    images = hand_image_inputs(generation["hand_image"])
    for frame in index:
        with Image.open(frames / frame["file"]) as image:
            images.append(image_input(image))
    context = dict(task_id=recipe["task_id"], description=generation["description"],
                   available_terms=AVAILABLE_TERMS, available_formulas=AVAILABLE_FORMULAS,
                   current_recipe=recipe, bionic=bionic, task=task,
                   evaluation=json.loads((feedback_dir / "evaluation.json").read_text()))
    result, response_id = design(config, (ROOT / config["reflection_prompt"]).read_text(), context,
                                 images, schema=reflection_schema(), name="reward_reflection")
    return dict(recipe, **result, recipe_id=recipe_id, version="2.0",
                generation=dict(generation, model=config["model"], response_id=response_id,
                                parent_recipe_id=recipe["recipe_id"], feedback_dir=str(feedback_dir),
                                rationale=result["rationale"]))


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
    recipe_path = args.initial_recipe
    runtime = ["--seed", str(args.seed), "--device", args.device]
    data_args = ["--data-file", str(args.data_file)]
    recipe_args = [*data_args, "--split", "train", "--reward-recipe", str(recipe_path),
                   "--hammer-head-extra-mass", str(args.hammer_head_extra_mass)]
    rounds = (args.total_iterations + args.max_iterations - 1) // args.max_iterations
    history = []
    for version in range(1, rounds + 1):
        iterations = min(args.max_iterations, args.total_iterations - (version - 1) * args.max_iterations)
        checkpoint = train(["--stage", "teacher", *recipe_args, *runtime,
                            "--max-iterations", str(iterations), "--num-envs", str(args.num_envs),
                            "--start-iteration", str((version - 1) * args.max_iterations),
                            "--log-dir", str(output / f"teacher_v{version}")])
        feedback_dir = output / f"feedback_v{version}"
        subprocess.run([sys.executable, "-m", "hammer_rl.evaluate", *data_args, *runtime,
                        "--split", "eval", "--policy", "trained", "--selection", "learned",
                        "--checkpoint", str(checkpoint), "--episodes", "0", "--headless",
                        "--output", str(feedback_dir / "metrics.npz"),
                        "--feedback-dir", str(feedback_dir / "frames")], check=True)
        evaluation = evaluate_feedback(feedback_dir, version, history)
        print(f"Evaluation: bionic={evaluation['bionic']['score']:.6f}, "
              f"task={evaluation['task']['score']:.6f}, combined={evaluation['combined_score']:.6f}, "
              f"preferred_version={evaluation['preferred_version']}", flush=True)
        if version < rounds:
            recipe = json.loads(recipe_path.read_text())
            recipe_path = output / f"reward_v{version + 1}.json"
            next_recipe = reflect(config, mapping, recipe, feedback_dir, recipe_path.stem)
            recipe_path.write_text(json.dumps(next_recipe, ensure_ascii=False, indent=2) + "\n")
            recipe_args = ["--resume", str(checkpoint), "--reward-recipe-override", str(recipe_path)]


if __name__ == "__main__":
    main()
