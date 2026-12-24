"""结合平级的人手抓持照片与接触热力图及辅助机构信息生成初始奖励，并启动 PPO 奖励自进化。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from generation.grippers import GRIPPERS, OP3, add_gripper_argument
from mapping.export_mapping import build_mapping_inputs
from visualization.keypoint_preview import contactpose_images

from .api_client import design
from .program import MATH, RewardProgram
from .reward_schema import PROGRAM_VERSION, design_schema
from .signals import SIGNALS
from .rgbd_context import image_input, reward_reference_inputs

ROOT = Path(__file__).resolve().parent
AUXILIARY_KEYS = ("coordinates", "handle_size_m", "task_context", "gripper")


def _validate_design(result):
    if result["mapping_prior"]["u_sigma_RL"] <= 0:
        raise ValueError("u_sigma_RL 必须为正数")
    RewardProgram(result, "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_gripper_argument(parser)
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
    evidence, heatmap = build_mapping_inputs(data_file, gripper_xml=GRIPPERS[args.gripper].xml)
    auxiliary_info = {k: evidence[k] for k in AUXILIARY_KEYS if k in evidence}
    contact_images = [image_input(image) for image in contactpose_images(evidence, heatmap)]
    gripper_image = ("gripper_picture/omnipicker3.png" if args.gripper == OP3
                     else "gripper_picture/omnipicker.png")
    reference_counts, images = reward_reference_inputs(args.hand_image, contact_images, gripper_image=gripper_image)
    context = {"task_id": "hammer", "description": args.description, "signals": SIGNALS,
               "math_functions": sorted(MATH), "auxiliary_info": auxiliary_info,
               "reference_image_counts": reference_counts}
    gripper_prompt = ("prompts/omnipicker-3_characteristics.md" if args.gripper == OP3
                      else "prompts/gripper_characteristics.md")
    prompt = (ROOT / gripper_prompt).read_text(encoding="utf-8")
    prompt += "\n\n" + (ROOT / config["prompt"]).read_text(encoding="utf-8")
    prompt += "\n\n" + (ROOT / "prompts/reward_program.md").read_text(encoding="utf-8")
    result, response_id = design(config, prompt, context, images,
        schema=design_schema(), name="reward_design", validate=_validate_design)
    grasp_guidance = result.pop("grasp_guidance")
    mapping = dict(version=PROGRAM_VERSION, task_id="hammer", auxiliary_info=auxiliary_info,
                   grasp_guidance=grasp_guidance, mapping_prior=result["mapping_prior"],
                   generation=dict(model=config["model"], response_id=response_id))
    output.mkdir(parents=True, exist_ok=True)
    mapping_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n")
    recipe = dict(version=PROGRAM_VERSION, recipe_id=recipe_path.stem, task_id="hammer",
                  mapping_ref=str(mapping_path), profile_id="default",
                  grasp_guidance=grasp_guidance, **result,
                  generation={"model": config["model"], "response_id": response_id,
                              "hand_image": str(args.hand_image.resolve()),
                              "data_file": str(data_file), "description": args.description})
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n")
    print(f"仿生抓持参考：{mapping_path}\n奖励配方：{recipe_path}")
    with np.load(data_file) as bank:
        extra_mass = float(bank["hammer_head_extra_mass"])
    subprocess.run([sys.executable, "-m", "vlm_reward.reward_evolution",
                    "--initial-recipe", str(recipe_path), "--gripper", args.gripper,
                    "--data-file", str(data_file), "--output-dir", str(output), "--config", str(args.config),
                    "--total-iterations", str(args.total_iterations),
                    "--hammer-head-extra-mass", str(extra_mass),
                    "--num-envs", str(args.num_envs), "--max-iterations", str(args.max_iterations),
                    "--seed", str(args.seed), "--device", args.device], check=True)


if __name__ == "__main__":
    main()
