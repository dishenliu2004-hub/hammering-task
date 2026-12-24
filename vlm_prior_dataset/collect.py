"""加载训练后的策略，每个 reset bank 场景采集最高分候选的完整 Episode。"""

import argparse
from pathlib import Path

from generation.grippers import add_gripper_argument


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_gripper_argument(parser)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "eval", "all"), default="all")
    parser.add_argument("--selection", choices=("all",), default="all")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=0, help="0 为当前划分全部场景")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tool-profile", type=Path,
                        default=Path(__file__).resolve().parent / "profiles/hammer.json")
    args = parser.parse_args()
    from .adapters.hammer import collect
    collect(args)


if __name__ == "__main__":
    main()
