# 只运行 VLM + 先验知识库

本组沿用[完整流程](只运行vlm+先验知识库+抓取前调姿网络.md)的双角色隔离、读取白名单、单次离线评测规则和本地套接字通信协议。只执行本页命令。使用本地 Codex（`6.3 astra ultra`）逐请求看图推理，不调用外部 API，不训练、不改源码。

## 本组设置

- 与完整组共用 `hammer_rl/vlm_grasp_selection.py` 的 `grasp_selection` 提示词，完整保留 `omnipicker-3_characteristics.md`（含第 5 节）、`retrieve_priors.md` 和先验融合指令。按 `design()` 原样接收 `prompt`、`context`、`images`、`schema`，不把组别说明写入提示词。
- `--knowledge` 指向 OmniPicker-3 的 `weight/prior_dataset/omnipicker3/v2/prior_knowledge.jsonl`。沿用 `retrieve_priors()`，仅使用当前请求 `retrieved_priors` 中的有效条目。
- `--max-adjustments 0` 进入直接抓取分支。命令沿用完整组的 `--checkpoint` 参数，程序不加载 `placement.pt`，不调用 `placement_assessment` 或 `placement_contacts`，不搬放、不重拍。

## 阶段 0　运行前确认

按完整流程的阶段 0 核对本组启用的节点，文件存在性核对仅涉及源测试集和上文指定的 OmniPicker-3 先验知识库。汇报本组命令、输出路径、依赖、节点输入输出、读取边界及套接字接入方式，等待用户确认。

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
  --knowledge /home/ubuntu20/CodeMujoco/hammering-task/weight/prior_dataset/omnipicker3/v2/prior_knowledge.jsonl \
  --checkpoint weight/regrasp/placement.pt --max-adjustments 0 \
  --device cuda:0 --seed 42 --output "$vlm_test_dir/placement.csv"
```

每次请求依次读取 `prompt`、`context`、`schema`、深度图 `0` 和夹爪图 `1`，只依据当前请求独立推理并按原 Schema 提交单行 JSON。

每场仅响应 `grasp_selection`，返回 `candidate_id`、`translations`、`rotations`、`widths`、`depths`。程序按原流程转换执行位姿，直接完成正式抓取、抬升与三击（`action="DIRECT"`，`adjustments=0`，`reason="formal"`）。

## 阶段 2　结果汇报

沿用完整流程的审计格式，列出实际命令、读取范围和 `$vlm_test_dir` 下的测试集副本、`placement.csv`、`placement.scenes.csv`、`placement.trace.jsonl`。逐场按 `root_scene_id` 汇总 `formal_candidate_id`、`action`、`adjustments` 和 `reason`。直接抓取组没有摆放判断及搬放字段。

报告 `task_success_percent`、`lift_success_percent`、`grasp_before_swing_percent`、`valid_strike_percent`、`mean_force_N`，并列出逐场任务结果、命中次数及三次敲击的命中与冲量。

现在，请从**阶段 0**开始执行。
