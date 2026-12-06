"""对比原抓姿与知识库引导新抓姿在指定训练权重下的锤击表现。"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from generation.rewards import mean_strike_force

METRICS = ("lift_success", "grasp_before_swing", "valid_strike", "task_success")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, help="已有测试场景及 SDK 抓取位姿缓存")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--episodes", type=int, default=0, help="0 为全部评估场景；正值用于短运行")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--anygrasp-extra-depth", type=float, default=0.03,
                        help="AnyGrasp 原始预测深度上的额外深入量（米），替换缓存中的 0.03 m")
    parser.add_argument("--knowledge", type=Path, default=Path("weight/prior_dataset/test_002/prior_knowledge.jsonl"))
    parser.add_argument("--vlm-config", type=Path, default=Path("vlm_reward/configs/vlm.yaml"))
    parser.add_argument("--vlm-concurrency", type=int, default=4)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    config = json.loads((checkpoint.parent / "run_config.json").read_text())
    data_file = args.data_file or Path(config["data_file"])
    output_dir = args.output_dir or checkpoint.parent / f"comparison_{checkpoint.stem}"
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = [
        sys.executable, "-m", "hammer_rl.evaluate",
        "--split", "eval",
        "--episodes", str(args.episodes), "--num-envs", str(args.num_envs),
        "--seed", str(args.seed),
        "--device", args.device, "--headless",
    ]
    rows = []
    for mode, selection in (("trained", "sdk"), ("trained_vlm_prior", "vlm_prior")):
        result_path = output_dir / f"{mode}.npz"
        command = [*evaluation, "--data-file", str(data_file),
            "--policy", "trained", "--selection", selection,
            "--checkpoint", str(checkpoint),
            "--grasp-depth-offset", str(args.anygrasp_extra_depth - 0.03),
            "--output", str(result_path)]
        if selection == "vlm_prior":
            command += ["--knowledge", str(args.knowledge), "--vlm-config", str(args.vlm_config),
                        "--vlm-concurrency", str(args.vlm_concurrency),
                        "--vlm-output-dir", str(output_dir / "vlm_prior")]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL if selection == "sdk" else None)
        with np.load(result_path) as source:
            results = dict(source)
        result_path.unlink()
        rows.append((mode, len(results["scene_id"]),
                     *(results[name].mean() * 100.0 for name in METRICS), mean_strike_force(results)))
    comparison_path = output_dir / "metrics_comparison.csv"
    with comparison_path.open("w", newline="", encoding="utf-8") as comparison_output:
        comparison_writer = csv.writer(comparison_output)
        comparison_writer.writerow((
            "mode", "scenes", "lift_success_percent", "grasp_before_swing_percent",
            "valid_strike_percent", "task_success_percent", "mean_force_N",
        ))
        comparison_writer.writerows(rows)
    print(comparison_path)


if __name__ == "__main__":
    main()
