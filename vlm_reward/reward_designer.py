"""由 ContactPose 接触证据生成仿生映射与初始奖励，并启动 PPO 奖励进化。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from mapping.export_mapping import build_mapping_inputs
from mapping.mapping_encoder import encode
from visualization.keypoint_preview import contactpose_images, save_preview

from .api_client import design
from .program import MATH
from .reward_schema import PROGRAM_VERSION, design_schema
from .signals import SIGNALS
from .rgbd_context import image_input, reward_reference_inputs

ROOT = Path(__file__).resolve().parent


def assemble_recipe(design_result, mapping, *, recipe_id, mapping_ref, profile_id):
    mapped = mapping["mapped_grasp"]
    return dict(version=PROGRAM_VERSION, recipe_id=recipe_id, task_id="hammer",
        mapping_ref=mapping_ref, profile_id=profile_id, **design_result,
        mapping_prior=dict(u_mean_RL=mapped["preferred_u_RL"], u_sigma_RL=mapped["u_sigma_RL"],
                           closing_axis_O=mapped["preferred_closing_axis_O"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand-image", type=Path, required=True, help="人手抓锤照片文件或仅包含照片的目录")
    parser.add_argument("--data-file", type=Path,
                        default=ROOT.parent / "weight/hammer_rl/reset_bank_v1_256.npz")
    parser.add_argument("--description", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/vlm.yaml")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--total-iterations", type=int, default=10000, help="总训练 PPO update 数")
    parser.add_argument("--max-iterations", type=int, default=5000, help="每轮内循环的 PPO update 数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    data_file = args.data_file.resolve()
    output = args.output_dir.resolve()
    mapping_path = output / "mapping.json"
    recipe_path = output / "reward_v1.json"
    preview_path = output / "grasp_preview.png"
    evidence, heatmap = build_mapping_inputs(data_file)
    reference_counts, images = reward_reference_inputs(args.hand_image)
    contact_images = [image_input(image) for image in contactpose_images(evidence, heatmap)]
    reference_counts["contactpose"] = len(contact_images)
    images.extend(contact_images)
    context = {"task_id": "hammer", "description": args.description, "signals": SIGNALS,
               "math_functions": sorted(MATH), "mapping_evidence": evidence,
               "reference_image_counts": reference_counts}
    prompt = (ROOT / "prompts/gripper_characteristics.md").read_text(encoding="utf-8")
    prompt += "\n\n" + (ROOT / config["prompt"]).read_text()
    prompt += "\n\n" + (ROOT / "prompts/reward_program.md").read_text(encoding="utf-8")
    result, response_id = design(config, prompt, context, images,
        schema=design_schema(len(evidence["gripper"]["keypoints_G_m"])), name="reward_design")
    mapping = encode(evidence, result.pop("bionic_mapping"))
    mapping["generation"] = dict(model=config["model"], response_id=response_id)
    output.mkdir(parents=True, exist_ok=True)
    mapping_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n")
    save_preview(mapping, preview_path)
    recipe = assemble_recipe(result, mapping, recipe_id=recipe_path.stem,
        mapping_ref=str(mapping_path), profile_id="default")
    recipe["generation"] = {"model": config["model"], "response_id": response_id,
        "mapping_image": str(preview_path), "hand_image": str(args.hand_image.resolve()),
        "data_file": str(data_file), "description": args.description}
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n")
    print(f"三维关键点对照图：{preview_path}\n奖励配方：{recipe_path}")
    with np.load(data_file) as bank:
        extra_mass = float(bank["hammer_head_extra_mass"])
    subprocess.run([sys.executable, "-m", "vlm_reward.reward_evolution",
                    "--initial-recipe", str(recipe_path), "--mapping", str(mapping_path),
                    "--data-file", str(data_file), "--output-dir", str(output), "--config", str(args.config),
                    "--total-iterations", str(args.total_iterations),
                    "--hammer-head-extra-mass", str(extra_mass),
                    "--num-envs", str(args.num_envs), "--max-iterations", str(args.max_iterations),
                    "--seed", str(args.seed), "--device", args.device], check=True)


if __name__ == "__main__":
    main()
