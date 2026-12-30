# 只运行 VLM + 抓取前调姿网络

本组沿用[完整流程](只运行vlm+先验知识库+抓取前调姿网络.md)的双角色隔离、读取白名单、单次离线评测规则和本地套接字通信协议。只执行本页命令。使用本地 Codex（`6.3 astra ultra`）逐请求看图推理，不调用外部 API，不训练、不改源码。

## 本组设置

- 与完整组共用 `hammer_rl/vlm_grasp_selection.py` 的 `grasp_selection` 提示词，完整保留 `omnipicker-3_characteristics.md`（含第 5 节）、`retrieve_priors.md` 和先验融合指令。按 `design()` 原样接收 `prompt`、`context`、`images`、`schema`，不把组别说明写入提示词。
- `--knowledge /dev/null` 让原有 `retrieve_priors()` 返回空列表。保留 `retrieved_priors` 字段，值为 `[]`，不读取外部先验知识库。
- `--max-adjustments 2` 启用 `weight/regrasp/placement.pt`，每场最多搬放两次。摆放判断和接触区域推荐也沿用完整组各自的原始提示词。

## 阶段 0　运行前确认

按完整流程的阶段 0 核对本组启用的节点，文件存在性核对仅涉及源测试集、`weight/regrasp/placement.pt`、`weight/local_runtime` 和 `weight/pretrained_weights/anygrasp/checkpoint_detection.tar`。汇报本组命令、输出路径、依赖、节点输入输出、读取边界及套接字接入方式，等待用户确认。

## 阶段 1　离线评测

确认后按原顺序评测 OmniPicker-3 的全部 45 个 `eval` 场景。通过 `CODEX_VLM_SOCKET` 在同一会话中处理请求。

```bash
cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg
unset OPENAI_BASE_URL OPENAI_API_KEY
export CODEX_VLM_SOCKET="codex_regrasp_$(date +%Y%m%d_%H%M%S)_$$"

vlm_test_dir="weight/hammer_rl/vlm_grasp_test/regrasp_$(date +%Y%m%d_%H%M%S)"
vlm_test_bank="$vlm_test_dir/test_v1_45_light_op3.npz"
mkdir -p "$vlm_test_dir"
cp weight/hammer_rl/op3/test_v1_45_light_op3.npz "$vlm_test_bank"

python -u -m regrasp.evaluate \
  --data-file "$vlm_test_bank" --split eval --episodes 0 --gripper omnipicker-3 \
  --knowledge /dev/null \
  --checkpoint weight/regrasp/placement.pt --max-adjustments 2 \
  --device cuda:0 --seed 42 --output "$vlm_test_dir/placement.csv"
```

每次请求依次读取 `prompt`、`context`、`schema`、深度图 `0` 和夹爪图 `1`，只依据当前请求独立推理并按原 Schema 提交单行 JSON。

1. 每轮并发发起 `placement_assessment` 和 `grasp_selection`。按套接字实际顺序独立响应，摆放判断的 `prior_refs` 返回 `[]`。
2. 判为 `conditional` 或 `poor` 且未达上限时，响应 `placement_contacts`，给出 `tool_info`、`contact_regions` 和占位的 `temporary_ids`。由 `placement.pt` 预测目标，用本轮 VLM 抓姿搬放（`MOVE`）。重拍得到新候选后进入下一轮，无候选时以 `no_candidates` 结束。
3. 判为 `good` 或已达上限时，直接使用本轮已生成的抓姿执行正式抓取、抬升与三击（`DIRECT`），不再额外请求抓姿。

## 阶段 2　结果汇报

沿用完整流程的审计格式，列出实际命令、读取范围和 `$vlm_test_dir` 下的测试集副本、`placement.csv`、`placement.scenes.csv`、`placement.trace.jsonl`。逐场按 `root_scene_id` 汇总各轮 `placement_suitability`、`grasp_candidate_id`、`action`，搬放时列出 `goal_id` 和实际 `move_result`，正式抓取时列出 `formal_candidate_id`，最后报告 `reason`。

报告 `task_success_percent`、`lift_success_percent`、`grasp_before_swing_percent`、`valid_strike_percent`、`mean_force_N`，并列出逐场任务结果、命中次数及三次敲击的命中与冲量。

现在，请从**阶段 0**开始执行。
