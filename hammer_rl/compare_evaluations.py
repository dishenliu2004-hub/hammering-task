"""对比训练策略和知识库引导的 VLM 抓姿的锤击表现。"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from generation.measurements import evaluation_summary, write_evaluation_csv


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
    parser.add_argument("--knowledge", type=Path, default=Path("weight/prior_dataset/v1/prior_knowledge.jsonl"))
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
    for mode, selection in (("trained", "sdk"), ("vlm_prior", "vlm_prior")):
        result_path = output_dir / f"{mode}.npz"
        command = [*evaluation, "--data-file", str(data_file),
            "--selection", selection,
            "--grasp-depth-offset", str(args.anygrasp_extra_depth - 0.03),
            "--output", str(result_path)]
        if selection == "vlm_prior":
            command += ["--policy", "zero", "--hammer-head-extra-mass", str(config["hammer_head_extra_mass"]),
                        "--knowledge", str(args.knowledge), "--vlm-config", str(args.vlm_config),
                        "--vlm-concurrency", str(args.vlm_concurrency)]
        else:
            command += ["--policy", "trained", "--checkpoint", str(checkpoint)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL if selection == "sdk" else None)
        with np.load(result_path) as source:
            results = dict(source)
        result_path.unlink()
        rows.append(evaluation_summary(mode, results))
    comparison_path = output_dir / "metrics_comparison.csv"
    write_evaluation_csv(comparison_path, rows)
    print(comparison_path)


if __name__ == "__main__":
    main()
