# 从零训练 VLM 引导的锤击策略

**准备场景 → 生成映射与奖励 → PPO 训练 → 每轮评价与反思 → 全量采集与知识提炼 → 续训或独立测试。**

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

将 `hand_image` 改为人手抓锤照片文件或仅包含照片的目录路径。目录中的照片按文件名排序读取，初始奖励生成和每轮反思均读取全部照片。`mapping` 直接读取 ContactPose 的 `full28_use/hammer` 右手关节和接触热力图，复用官方函数建立骨段对应，并在内存生成三视角编号热力图。同一次 VLM 请求依次判断主要承力关节、确定人手与夹爪对应、生成单一参考抓姿并设计奖励。数据源和手侧见 `mapping/configs/mapping.yaml`；最终映射和新奖励程序均保存为 V3.0。 [奖励提示词](../vlm_reward/prompts/reward_design.md)

```bash
bank="/home/ubuntu20/CodeMujoco/hammering-task/weight/hammer_rl/reset_bank_v1_300.npz"
run_dir="weight/hammer_rl/runs/vlm_$(date +%Y%m%d_%H%M%S)"
hand_image="data/grasp_picture"
env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \
    -u ALL_PROXY -u all_proxy \
  python -m vlm_reward.reward_designer \
  --hand-image "$hand_image" --data-file "$bank" \
  --description "敲击时保持三次有效命中，尽可能提高每一击的平均力" \
  --num-envs 2500 \
  --total-iterations 600 --max-iterations 50 \
  --output-dir "$run_dir"
```

命令保存 `mapping.json` 和 `reward_v1.json` 后直接启动 PPO。每份奖励程序用 `operators` 定义算子、用 `metrics` 定义诊断指标、用 `reward` 给出完整的逐回合回报。新一轮可以增删这些定义。[程序接口](../vlm_reward/prompts/reward_program.md)

指定缓存包含 250 个训练场景和 50 个反馈评估场景。每次 reset 由 SGS 抽取训练场景，actor 从该场景的 AnyGrasp 最高分抓姿探索一次 6 维局部残差，随后执行固定锤击轨迹。每轮内循环使用同一份奖励配方，轮间由 VLM 根据评估反馈修正配方并续训。

每轮评估（含末轮）按反馈集顺序等距取 10 个场景，用本轮最佳策略已输出的候选局部残差，在固定悬空的锤子上重新执行抓取。正侧、俯视和对侧斜视相机在同一闭合末帧拍照。照片和索引位于 `$run_dir/feedback_vN/bionic_frames/`。同一次反思 VLM 请求先对照人手照片与整组 30 张夹爪照片，评价抓持位置、两指对向与包覆关系；再只比较当前及历史的任务完成率与成功敲击平均力度，说明任务学习的优点和不足，不输出数值评分、综合分、Pareto 或推荐轮次。随后结合当前配方、映射、本轮使用的物理信号、自定义指标和动态阶段图像修正奖励。两方向文字评价、两个原始任务参数与历史保存在同轮 `evaluation.json`。末轮仍评价，但不保存返回的新配方或继续训练。[悬空场景](../assets/suspended_grasp.xml) · [统一评价与反思提示词](../vlm_reward/prompts/reward_reflection.md)

每轮统一评价与反思结束后（含末轮），采集器加载本轮 PPO 更新中平均 `Train/total_reward` 最高的权重 `$run_dir/ppo_vN/model_best.pt`。外循环使用采集器默认的 `--split all --episodes 0`，覆盖缓存的全部 256 个场景（205 个训练场景和 51 个反馈评估场景），每场景只重放 AnyGrasp 最高分候选，执行一次 Actor 残差调整和完整抓取、抬升、保持、三次敲击任务，得到 256 条 Episode。原始 train/eval 标签保留；采集和常规评估均关闭物理随机化。初始 RGB-D 覆盖全部场景，按任务结果分类保存代表性四阶段回放。[采集实现](../vlm_prior_dataset/adapters/hammer.py)

自动构库共用项目根目录下的 `weight/prior_dataset/v1/`。每轮采集覆盖该目录的 `episodes.jsonl`、`manifest.json` 和当前场景初始 RGB-D，清单记录本轮来源权重；代表性阶段图按采集 ID 保存。已有知识文件保留，供下一次提炼协调。[构库操作说明](../vlm_prior_dataset/README.md)

Python 先计算全量几何特征、任务结果、关联、分位区间与 Bootstrap 统计，再拼接 16 张 4×4 RGB-D 总览图。提取器用一次逻辑 VLM 请求同时分析全部 256 条记录、全部 Python 统计、16 张总览图以及全部 active 历史知识和 pending_review 提案，返回每场景的放置适合性、原始最高分候选可执行性评价、0–12 条新知识提案和历史协调操作。每轮均重新分析当前全部场景；历史 Episode 不混入本轮样本。API 客户端仅在已完成响应的 JSON 解析失败或结果不是对象时重试，最多请求三次。[提炼提示词](../vlm_prior_dataset/prompts/extract_priors.md)

Python 依据 add / update / merge / retain / conflict / supersede 操作维护知识 ID、版本与状态，写入 `prior_knowledge.jsonl`、`knowledge_history.jsonl` 和 `knowledge_conflicts.jsonl`；场景评价、统计与清单分别写入 `placement_assessments.jsonl`、`analysis_report.json` 和 `knowledge_manifest.json`。冲突提案置为 pending_review，原有效知识保留。若还有下一轮，提炼完成后才保存统一反思返回的新奖励配方并续训；末轮完成评价和提炼后结束。PPO 仍以最高分候选和 Actor 残差训练，知识由独立评估中的 `--selection vlm_prior` 使用。

也可以在训练后单独完成一次构库，使用同一知识库目录：

```bash
prior_dir="weight/prior_dataset/v1"
python -m vlm_prior_dataset.collect \
  --data-file "$bank" --checkpoint "$run_dir/ppo_v1/model_best.pt" \
  --split all --episodes 0 --num-envs 16 --device cuda:0 \
  --output-dir "$prior_dir"
python -m vlm_prior_dataset.extract \
  --input-dir "$prior_dir" --config vlm_prior_dataset/configs/prior.yaml
python -m vlm_prior_dataset.retrieve \
  --knowledge weight/prior_dataset/v1/prior_knowledge.jsonl
```

`retrieve` 在本地读取全部 active 知识内容，兼容旧五字段记录，不调用 VLM。后续抓姿请求携带全部有效知识，由原抓姿 VLM 判断适用性。手动重放历史 checkpoint 时，需确认其奖励配方采用当前 `operators` / `metrics` / `reward` 接口；仅含旧 `terms` 字段的配方会在环境初始化时报 `KeyError: 'operators'`。

`--num-envs` 设置同时运行的独立 MuJoCo 物理世界数。每个世界在启动时采样一次锤子质量与惯量、指面摩擦和扭簧刚度，同一训练进程内跨 reset 沿用。从 checkpoint 续训时，在 `hammer_rl.train --resume` 命令中传入所需的 `--num-envs`。

`--total-iterations` 指定总训练 PPO 更新数，默认 10000；`--max-iterations` 指定每轮内循环的 PPO 更新数，默认 5000。外循环次数由两者相除向上取整，末轮只训练剩余次数。例如总计 12000、每轮 5000 时，依次训练 5000、5000、2000 次，统一评价与反思三次，保存两份后续配方。总更新数不超过单轮更新数时，流程在 V1 统一评价与反思和先验提取完成后结束。

默认使用 512 个并行世界、种子 42 和 `cuda:0`；上方命令显式使用 2048 个并行世界。训练 checkpoint 保存在 `$run_dir/ppo_vN/`。上方示例共 600 次更新，每轮 100 次，共构库 6 次、统一评价与反思 6 次、保存后续配方 5 份；加上初始奖励设计，共 13 次逻辑 VLM 请求，实际请求次数受解析重试影响。下方评估命令使用 `ppo_v1`，评估其他轮次时修改阶段目录。

## 4. 在独立测试场景评估策略

```bash
test_bank=weight/hammer_rl/test_bank_v1_128.npz
if [ ! -f "$test_bank" ]; then
  python -m generation.prepare --test-set --output "$test_bank"
fi

python -m hammer_rl.evaluate --policy trained --selection sdk \
  --checkpoint "$run_dir/ppo_v1/model_best.pt" --data-file "$test_bank" \
  --split eval --episodes 0 --headless --output "$run_dir/test.npz"
```

每个测试场景从 AnyGrasp 最高分抓姿执行一次 actor 的确定性残差。`test.npz` 中的 `residual` 与 `scene_id`、`candidate_id` 逐行对应，前三维为候选局部平移（米），后三维为局部轴角（弧度）。终端输出里看 `task_success` 的均值（完整成功率），以及 `mean_force` 和 `strike_force_1` 到 `strike_force_3`（成功敲击平均力度和各次敲击力度，单位 N）。汇总 `mean_force` 为全部场景三次窗口力的总和除以 `hit_count` 总和，零次成功为 NaN。

使用提炼知识调整抓姿时，运行下面的评估命令。每个测试场景独立调用一次 VLM，输入初始深度伪彩图、最高分候选、策略修正后的位姿及全部 active 知识，输出最终绝对抓姿后执行完整任务。`--vlm-concurrency` 控制请求并发数，默认 4；这部分请求需单独计入 token 消耗。

```bash
python -m hammer_rl.evaluate --policy trained --selection vlm_prior \
  --checkpoint "$run_dir/ppo_v1/model_best.pt" --data-file "$test_bank" \
  --knowledge weight/prior_dataset/v1/prior_knowledge.jsonl \
  --vlm-config vlm_reward/configs/vlm.yaml --vlm-concurrency 4 \
  --split eval --episodes 0 --headless --output "$run_dir/test_vlm_prior.npz"
```
