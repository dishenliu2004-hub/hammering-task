# 在独立测试场景评估策略

下面使用已有的 `test_bank_v1_25_top10.npz`，其中包含 25 个测试场景，每场景最多 10 个 AnyGrasp 候选。若需从零准备，先生成完整的 150 场景测试集，再导出 `25 10` 子集。[测试场景生成与子集导出](人工奖励函数运行说明.md#2-准备-a-场景和测试集)

```bash
test_bank=weight/hammer_rl/test_bank_v1_25_top10.npz

python -m hammer_rl.evaluate --policy trained --selection sdk \
  --checkpoint "$run_dir/ppo_v1/model_best.pt" --data-file "$test_bank" \
  --split eval --episodes 0 --headless --output "$run_dir/test.npz"
```

每个测试场景从 AnyGrasp 最高分抓姿执行一次 actor 的确定性残差。`test.npz` 中的 `residual` 与 `scene_id`、`candidate_id` 逐行对应，前三维为候选局部平移（米），后三维为局部轴角（弧度）。终端输出里看 `task_success` 的均值（完整成功率），以及 `mean_force` 和 `strike_force_1` 到 `strike_force_3`（成功敲击平均力度和各次敲击力度，单位 N）。汇总 `mean_force` 为全部场景三次窗口力的总和除以 `hit_count` 总和，零次成功为 NaN。

```bash
cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg

{
  read -r -p '请输入 VLM API 基地址：' OPENAI_BASE_URL
  read -r -s -p '请输入 VLM API Key：' OPENAI_API_KEY
  printf '\n'
  export OPENAI_BASE_URL OPENAI_API_KEY
}

vlm_test_dir="weight/hammer_rl/vlm_grasp_test/qwen38_flash_$(date +%Y%m%d_%H%M%S)"
vlm_test_bank="$vlm_test_dir/test_bank_v1_25_top10.npz"
mkdir -p "$vlm_test_dir"
cp weight/hammer_rl/test_bank_v1_25_top10.npz "$vlm_test_bank"

python -m hammer_rl.evaluate \
  --selection vlm_prior \
  --data-file "$vlm_test_bank" \
  --knowledge weight/prior_dataset/v1/prior_knowledge.jsonl \
  --vlm-config /home/ubuntu20/CodeMujoco/hammering-task/vlm_reward/configs/vlm_qwen38_flash.yaml \
  --vlm-concurrency 4 \
  --split eval --episodes 0 --headless \
  --output "$vlm_test_dir/metrics_comparison.csv"
```

运行目录会包含场景缓存 `test_bank_v1_25_top10.npz`、指标汇总 `metrics_comparison.csv` 和抓姿记录 `metrics_comparison.grasps.json`。抓姿记录指向本次运行的缓存副本。保留该副本的路径，即可用 MuJoCo 查看器重跑抓取、抬升和三次敲击，无需再次请求 VLM。

```bash
MUJOCO_GL=glfw python -m hammer_rl.evaluate \
  --replay-grasps "$vlm_test_dir/metrics_comparison.grasps.json" \
  --episodes 0 --viewer native
```

播放结束后窗口停留在最后一帧，关闭窗口即可退出。评估或回放时可用
`--feedback-dir "$vlm_test_dir/frames"` 导出代表性尝试的四个阶段关键帧和索引。
