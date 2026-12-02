cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer

export MUJOCO_GL=osmesa
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

read -r -p '请输入 VLM API 基地址：' OPENAI_BASE_URL
read -r -s -p '请输入 VLM API Key：' OPENAI_API_KEY
printf '\n'
export OPENAI_BASE_URL OPENAI_API_KEY

export BANK="$PWD/weight/hammer_rl/reset_bank_v1_256.npz"
export RUN_DIR="$PWD/weight/hammer_rl/runs/teacher/vlm_no_hand_prior_$(date +%Y%m%d_%H%M%S)"
export NUM_ENVS=2048
export TOTAL_ITERATIONS=900
export MAX_ITERATIONS=1000

# 当前入口没有关闭人手先验的开关，使用内联启动流程。
# 不修改源码；实验产物写入新的 RUN_DIR。
# 从零训练，共 900 次 PPO 更新：200 + 200 + 200 + 200 + 100。

env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \
    -u ALL_PROXY -u all_proxy \
python -u - <<'PY'
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml
from PIL import Image

from vlm_reward.api_client import design
from vlm_reward.reward_evolution import FEEDBACK_METRICS, train
from vlm_reward.reward_schema import (
    AVAILABLE_TERMS, AVAILABLE_FORMULAS, _recipe_schema,
)
from vlm_reward.rgbd_context import image_input, rgbd_inputs

bank = Path(os.environ["BANK"]).resolve()
out = Path(os.environ["RUN_DIR"]).resolve()
num_envs = int(os.environ["NUM_ENVS"])
total = int(os.environ["TOTAL_ITERATIONS"])
per_round = int(os.environ["MAX_ITERATIONS"])
assert bank.is_file(), f"训练缓存不存在：{bank}"
assert min(num_envs, total, per_round) > 0
out.mkdir(parents=True, exist_ok=False)

config = yaml.safe_load(Path("vlm_reward/configs/vlm.yaml").read_text())
excluded = {"prior_region", "prior_axis", "grasp_u_rl", "grasp_axis_cos2"}
terms = {k: v for k, v in AVAILABLE_TERMS.items() if k not in excluded}
formulas = {
    k: v for k, v in AVAILABLE_FORMULAS.items()
    if k not in {"prior_gaussian", "prior_axis_power"}
}
schema = _recipe_schema()
item = schema["properties"]["terms"]["items"]["properties"]
item["id"]["enum"] = list(terms)
item["formula"]["enum"] = list(formulas)

description = "保持三次有效命中和终局持有，尽可能提高每一击的平均力"
prompt = """
你负责根据机器人锤击任务的仿真图像和物理指标设计、迭代强化学习奖励。
机器人每回合只决策一次6维抓姿残差，随后沿固定轨迹完成抓取、抬升、
搬运、三次敲击、恢复和卸载。整个训练场景库共用同一份奖励配方。

本实验不提供人手照片、人手关键点、ContactPose、接触先验或人手映射。
只能依据任务、机器人仿真图像和真实执行指标设计奖励。
只能使用 available_terms 和 available_formulas。
不允许引入先验位置、先验方向、先验匹配项或新指标。

以 task_success 为主要正向终局目标，drop 使用负权重。
可以使用抓取、抬升、包络、稳定持有和恢复指标提供辅助反馈。
力度奖励使用 grasp_before_swing 门控。
force 与 impact_impulse 避免重复计分。
identity 参数为 []；power 的指数为正；
force_mean_min 参数为 [alpha, force_ref_n]，alpha在0到1之间，force_ref_n为正；
hold_drift 参数为正的位置尺度和旋转尺度。
force_mean_min 仅用于 force，hold_drift 仅用于 stability。
每个奖励 id 最多出现一次。

初始设计结合 scene_context 和场景RGB、深度伪彩图。
后续迭代结合 current_recipe、metrics_summary、episode_metrics、
frame_index 及按索引顺序提供的阶段图像，调整奖励项、权重及公式参数。
frame_index 的 episode 对应 episode_metrics 的数组下标。
目标是提高完整任务成功率和有效敲击力度，避免辅助奖励主导训练。
只输出 terms 和不超过300字符的中文 rationale。
"""
(out / "prompt.txt").write_text(prompt, encoding="utf-8")

with np.load(bank) as source:
    mass = float(source["hammer_head_extra_mass"])
    scene_id = int(np.flatnonzero(source["split"] == 0)[0])

# 从训练划分导出机器人场景图像，不读取人手或映射数据。
scene_path = out / "scene.json"
subprocess.run([
    sys.executable, "-m", "hammer_rl.prepare",
    "--data-file", str(bank),
    "--scene-context", str(scene_path),
    "--scene-index", str(scene_id),
], check=True)
scene = json.loads(scene_path.read_text())
scene_context, initial_images = rgbd_inputs(scene, out, (0.1, 2.0))

base_context = dict(
    task_id="hammer",
    description=description,
    available_terms=terms,
    available_formulas=formulas,
)

# 现有环境要求该字段存在；这些固定占位值仅供兼容和日志计算。
# 先验奖励项和公式已从输出契约移除，且占位字段不会发送给VLM。
compatibility_prior = dict(
    u_mean_RL=0.0, u_sigma_RL=1.0, closing_axis_O=[0.0, 1.0, 0.0]
)

def generate_recipe(version, context, images):
    result, response_id = design(
        config, prompt, context, images,
        schema=schema, name="reward_without_hand_prior",
    )
    ids = [term["id"] for term in result["terms"]]
    assert len(ids) == len(set(ids))
    assert set(ids) <= set(terms)
    assert all(term["formula"] in formulas for term in result["terms"])
    recipe = dict(
        version="2.0", recipe_id=f"reward_v{version}",
        task_id="hammer", profile_id="default",
        mapping_prior=compatibility_prior,
        **result,
        generation=dict(
            model=config["model"], response_id=response_id,
            description=description, hand_prior_enabled=False,
            data_file=str(bank),
            created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        ),
    )
    path = out / f"reward_v{version}.json"
    path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n")
    return path, recipe

recipe_path, recipe = generate_recipe(
    1, dict(base_context, scene_context=scene_context), initial_images
)
checkpoint = None
rounds = (total + per_round - 1) // per_round

for version in range(1, rounds + 1):
    iterations = min(per_round, total - (version - 1) * per_round)
    args = [
        "--stage", "teacher", "--seed", "42", "--device", "cuda:0",
        "--num-envs", str(num_envs), "--max-iterations", str(iterations),
        "--log-dir", str(out / f"teacher_v{version}"),
    ]
    if checkpoint is None:
        args += [
            "--data-file", str(bank), "--split", "train",
            "--reward-recipe", str(recipe_path),
            "--hammer-head-extra-mass", str(mass),
        ]
    else:
        args += [
            "--resume", str(checkpoint),
            "--reward-recipe-override", str(recipe_path),
        ]

    checkpoint = train(args)
    feedback = out / f"feedback_v{version}"
    subprocess.run([
        sys.executable, "-m", "hammer_rl.evaluate",
        "--data-file", str(bank), "--split", "eval",
        "--policy", "trained", "--selection", "learned",
        "--checkpoint", str(checkpoint),
        "--episodes", "0", "--headless",
        "--seed", "42", "--device", "cuda:0",
        "--output", str(feedback / "metrics.npz"),
        "--feedback-dir", str(feedback / "frames"),
    ], check=True)

    if version == rounds:
        break

    summary, episodes = {}, {}
    with np.load(feedback / "metrics.npz") as metrics:
        for name in ("scene_id", "candidate_id"):
            episodes[name] = metrics[name].tolist()
        for name in FEEDBACK_METRICS:
            if name in excluded:
                continue
            values = metrics[name]
            summary[name] = dict(
                mean=float(values.mean()), median=float(np.median(values)),
                p90=float(np.quantile(values, 0.9)),
            )
            episodes[name] = values.tolist()

    frames = feedback / "frames"
    index = json.loads((frames / "index.json").read_text())
    clean_index = [
        {k: v for k, v in frame.items() if k not in excluded}
        for frame in index
    ]
    images = []
    for frame in index:
        with Image.open(frames / frame["file"]) as image:
            images.append(image_input(image.convert("RGB")))

    context = dict(
        base_context,
        current_recipe={k: recipe[k] for k in ("terms", "rationale")},
        metrics_summary=summary, episode_metrics=episodes,
        frame_index=clean_index,
    )
    recipe_path, recipe = generate_recipe(version + 1, context, images)

print(f"\n训练完成：{checkpoint}\n实验目录：{out}", flush=True)
PY