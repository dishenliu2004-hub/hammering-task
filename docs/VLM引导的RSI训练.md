# 从零训练 VLM 引导的锤击策略

**准备场景 → 生成映射与奖励 → PPO 训练 → 全量采集与知识提炼 → 结合先验评价与反思 → 续训或独立测试。**

VLM 负责定奖励。策略通过 PPO 学习如何微调 AnyGrasp 给出的初始抓姿，每个回合只决策一次，随后由 MuJoCo 执行固定轨迹。目标是三次有效命中且结束时仍持有锤子，同时尽可能提高每一击的平均力。

## 1. 激活环境并输入 VLM 地址和密钥

打开 Bash 终端，按顺序执行下面的命令。后续步骤都在这个终端里运行。

```bash
cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg
```

当前奖励设计、反思和先验提炼的模型名均为 `qwen4-max`。准备能访问这个模型的服务地址和密钥。服务需支持 Responses API、图像输入和 JSON Schema 输出。奖励设计与反思读取[奖励模型配置](../vlm_reward/configs/vlm.yaml)，先验提炼单独读取[先验提取配置](../vlm_prior_dataset/configs/prior.yaml)；使用其他模型时分别修改相应的 `model:` 字段。

将下面整段复制到终端。出现第一个提示时，粘贴服务商给出的 **API 基地址**并回车，SDK 会自动追加 `/responses`。出现第二个提示时，粘贴 **API Key** 并回车。输入密钥时终端不会显示字符。

```bash
{
  read -r -p '请输入 VLM API 基地址：' OPENAI_BASE_URL
  read -r -s -p '请输入 VLM API Key：' OPENAI_API_KEY
  printf '\n'
  export OPENAI_BASE_URL OPENAI_API_KEY
}
```

## 2. 生成奖励并启动训练

将 `hand_image` 改为人手抓锤照片文件或仅包含照片的目录路径。生成初始奖励时，按文件名排序读取目录中的全部照片。`mapping` 直接读取 ContactPose 的 `full28_use/hammer` 右手关节和接触热力图，配准到工具规范坐标系并在内存生成三视角编号热力图。同一次 VLM 请求结合人手抓锤照片、三视角接触热力图与夹爪机构参数，给出抓持策略指导、参考先验并设计奖励。数据源和手侧见 `mapping/configs/mapping.yaml`；仿生抓持参考和新奖励程序均保存为 V3.0。 [奖励提示词](../vlm_reward/prompts/reward_design.md)

```bash
bank="/home/ubuntu20/CodeMujoco/hammering-task/weight/hammer_rl/op3/train_v1_375_light_op3.npz"
run_dir="weight/hammer_rl/runs/vlm_$(date +%Y%m%d_%H%M%S)"
hand_image="data/grasp_picture"
env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \
    -u ALL_PROXY -u all_proxy \
  python -m vlm_reward.reward_designer \
  --hand-image "$hand_image" --data-file "$bank" \
  --description "敲击时保持三次有效命中，尽可能提高每一击的平均力。同时综合考虑抓取、搬运与敲击全过程中夹爪的空间朝向与姿态合理性，确保整体操作满足真实物理部署条件。此外结合人手抓取信息的引导，学习人类的仿生抓取特点" \
  --num-envs 3000 \
  --total-iterations 800 --max-iterations 50 \
  --output-dir "$run_dir"
```

命令保存 `mapping.json` 和 `reward_v1.json` 后直接启动 PPO。每份奖励程序用 `operators` 定义算子、用 `metrics` 定义诊断指标、用 `reward` 给出完整的逐回合回报。新一轮可以增删这些定义。[程序接口](../vlm_reward/prompts/reward_program.md)

指定缓存包含 300 个训练场景和 75 个反馈评估场景。每次 reset 由 SGS 抽取训练场景，actor 从该场景的 AnyGrasp 最高分抓姿探索一次 6 维局部残差，随后执行固定锤击轨迹。每轮内循环使用同一份奖励配方，轮间由 VLM 根据评估反馈修正配方并续训。

每轮 PPO 训练结束后（含末轮），采集器加载本轮 PPO 更新中平均 `Train/total_reward` 最高的权重 `$run_dir/ppo_vN/model_best.pt`。外循环使用采集器默认的 `--split all --episodes 0`，覆盖缓存的全部训练和反馈评估场景，每场景只重放 AnyGrasp 最高分候选，执行一次 Actor 残差调整和完整抓取、抬升、保持、三次敲击任务，每个场景得到一条 Episode。原始 train/eval 标签保留；采集和常规评估均关闭物理随机化。初始 RGB-D 覆盖全部场景，按任务结果分类保存代表性四阶段回放。[采集实现](../vlm_prior_dataset/adapters/hammer.py)

自动构库共用项目根目录下的 `weight/prior_dataset/v1/`。每轮采集覆盖该目录的 `episodes.jsonl`、`manifest.json` 和当前场景初始 RGB-D，清单记录本轮来源权重；代表性阶段图按采集 ID 保存。已有知识文件保留，供下一次提炼协调。[构库操作说明](../vlm_prior_dataset/README.md)

Python 先计算全量几何特征、任务结果、关联、分位区间与 Bootstrap 统计，再按 4×4 拼接 RGB-D 总览图。提取器用一次逻辑 VLM 请求同时分析全部场景记录、Python 统计、RGB-D 总览图以及全部 active 历史知识和 pending_review 提案，返回每场景的放置适合性、原始最高分候选可执行性评价、0–12 条新知识提案和历史协调操作。每轮均重新分析当前全部场景；历史 Episode 不混入本轮样本。API 客户端仅在已完成响应的 JSON 解析失败或结果不是对象时重试，最多请求三次。[提炼提示词](../vlm_prior_dataset/prompts/extract_priors.md)

Python 依据 add / update / merge / retain / conflict / supersede 操作维护知识 ID、版本与状态，写入 `prior_knowledge.jsonl`、`knowledge_history.jsonl` 和 `knowledge_conflicts.jsonl`；场景评价、统计与清单分别写入 `placement_assessments.jsonl`、`analysis_report.json` 和 `knowledge_manifest.json`。冲突提案置为 pending_review，原有效知识保留。独立评估中的 `--selection vlm_prior` 也读取有效先验来生成抓姿。

知识库更新后，每轮反思（含末轮）只评估锤击任务效果。VLM 比较本轮与历史轮次的任务完成率和成功敲击平均力度，并结合适用的先验、当前奖励配方、本轮物理信号、自定义指标和动态阶段图像决定是否修正奖励。任务文字评价、两个原始任务指标与历史记录保存在同轮 `evaluation.json`。还有下一轮且决定更新时，保存新配方并续训。末轮完成评价后结束。[统一评价与反思提示词](../vlm_reward/prompts/reward_reflection.md)

