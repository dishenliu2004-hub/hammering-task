# 在独立测试场景评估策略

下面使用已有的 `test_bank_v1_150_light.npz`，其中包含 40 个测试场景，每场景最多 30 个 AnyGrasp 候选。
每个测试场景从 AnyGrasp 最高分抓姿执行一次 actor 的确定性残差。`test.npz` 中的 `residual` 与 `scene_id`、`candidate_id` 逐行对应，前三维为候选局部平移（米），后三维为局部轴角（弧度）。终端输出里看 `task_success` 的均值（完整成功率），以及 `mean_force` 和 `strike_force_1` 到 `strike_force_3`（成功敲击平均力度和各次敲击力度，单位 N）。汇总 `mean_force` 为全部场景三次窗口力的总和除以 `hit_count` 总和，零次成功为 NaN。

```bash
cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg
unset CODEX_VLM_SOCKET

{
  read -r -p '请输入 VLM API 基地址：' OPENAI_BASE_URL
  read -r -s -p '请输入 VLM API Key：' OPENAI_API_KEY
  printf '\n'
  export OPENAI_BASE_URL OPENAI_API_KEY
}

vlm_test_dir="weight/hammer_rl/vlm_grasp_test/qwen38_flash_$(date +%Y%m%d_%H%M%S)"
#vlm_test_dir="weight/hammer_rl/vlm_grasp_test/qwen38_flash_20261218_191730"
vlm_test_bank="$vlm_test_dir/test_bank_v1_150_light.npz"
mkdir -p "$vlm_test_dir"
cp weight/hammer_rl/test_bank_v1_150_light.npz "$vlm_test_bank"

python -m hammer_rl.evaluate \
  --selection vlm_prior \
  --data-file "$vlm_test_bank" \
  --knowledge weight/prior_dataset/v1/prior_knowledge.jsonl \
  --vlm-config /home/ubuntu20/CodeMujoco/hammering-task/vlm_reward/configs/vlm_qwen38_flash.yaml \
  --vlm-concurrency 4 \
  --split eval --episodes 0 --headless \
  --output "$vlm_test_dir/metrics_comparison.csv"
```

每个 VLM 抓姿生成后立即保存到 `metrics_comparison.grasps.json`。中断后，将 `vlm_test_dir` 和 `vlm_test_bank` 指回原运行目录和测试集副本，只重跑上面的 `python -m hammer_rl.evaluate` 命令并追加 `--resume`。脚本按场景编号补齐缺少的抓姿，再对全部指定场景运行仿真并写入汇总。中断前尚未生成抓姿记录时，续测会从第一个场景开始。

运行目录会包含场景缓存 `test_bank_v1_150_light.npz`、指标汇总 `metrics_comparison.csv` 和抓姿记录 `metrics_comparison.grasps.json`。抓姿记录指向本次运行的缓存副本。保留该副本的路径，即可用 MuJoCo 查看器重跑抓取、抬升和三次敲击，无需再次请求 VLM。

```bash
MUJOCO_GL=glfw python -m hammer_rl.evaluate \
  --replay-grasps "$vlm_test_dir/metrics_comparison.grasps.json" \
  --episodes 0 --viewer native
```

播放结束后窗口停留在最后一帧，关闭窗口即可退出。评估或回放时可用
`--feedback-dir "$vlm_test_dir/frames"` 导出代表性尝试的四个阶段关键帧和索引。

# 在独立场景测试不带有先验知识库知识的场景评估策略

先运行上面的环境配置和API配置指令，然后运行下面的指令

```bash
vlm_test_dir="weight/hammer_rl/vlm_grasp_test/qwen38_flash_no_kb_$(date +%Y%m%d_%H%M%S)"
vlm_test_bank="$vlm_test_dir/test_bank_v1_150_light.npz"
mkdir -p "$vlm_test_dir"
cp weight/hammer_rl/test_bank_v1_150_light.npz "$vlm_test_bank"

python -m hammer_rl.evaluate \
  --selection vlm_prior \
  --data-file "$vlm_test_bank" \
  --knowledge /dev/null \
  --vlm-config vlm_reward/configs/vlm_qwen38_flash.yaml \
  --vlm-concurrency 4 \
  --split eval --episodes 0 --headless \
  --output "$vlm_test_dir/metrics_comparison.csv"
```
