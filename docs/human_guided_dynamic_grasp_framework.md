# 人类示范引导的动态任务导向抓取姿态生成框架

**Human-Guided Reward Generation for Dynamic Task-Oriented Grasp Learning**

## 一、研究目标

将人手抓持工具时的接触位置、包覆和掌侧承托转化为欠驱动夹爪可学习的奖励，再用仿真中的实际抓取和敲击结果修正奖励。项目当前实现锤击任务。OmniPicker 在每个回合做一次抓姿决策，随后执行预设的抓取、搬运、三次挥击、两次恢复和最终卸载。完整任务成功要求三次均有效命中，且最终卸载结束、开始撤离前仍有效持锤。

研究重点是初始抓姿对动态持有、滑移、敲击力和恢复的影响。工具在抬升结束时的位姿用于计算后续固定执行轨迹，PPO 优化候选抓姿的局部残差。

## 二、整体技术框架

```mermaid
flowchart TD
    A[人手照片与 ContactPose 功能性先验] --> C[VLM 生成初始奖励配方]
    B[OmniPicker 结构与敲击任务描述] --> C
    C --> D[策略在 train 划分训练]
    D --> E[评估本阶段最终 checkpoint]
    E --> F[逐回合指标与四阶段图像]
    F -->|还有训练阶段| G[VLM 生成下一阶段配方]
    G --> H[从当前 checkpoint 恢复训练状态]
    H --> D
    F -->|最终阶段| I[最终策略权重]
```

每个训练阶段使用一份固定配方。V1 从头训练，V2 及以后从上一阶段最终 checkpoint 续训，继承 actor、critic、优化器和 SGS 场景采样状态。VLM 每次根据当前阶段反馈生成一份配方，供下一阶段直接使用。最后一阶段训练完成后只执行评估。

## 三、核心方法

### 3.1 人手功能先验与机器人适配

初始生成直接读取本地 ContactPose 的 `full28_use/hammer` 右手关节与接触网格，以及用户提供的人手抓锤照片、动态任务描述和 OmniPicker 模型。官方最近骨段函数建立热力图与关节的空间关联，三视角编号热力图和各骨段的接触强度、位置、距离统计在内存中送入同一次 VLM 请求。VLM 依次判断主要承力关节、确定人手到夹爪的功能对应、生成单一参考抓姿，再设计奖励。最终结果写入 V3.0 的 `mapping.json`；接触热力值不换算为力值。

| `mapping.json` 字段 | 内容 |
| --- | --- |
| `hand_grasp` | 工具坐标系中的 21 个人手关节、名称、手侧及骨架连接。 |
| `contact_evidence` | 热力图与人手骨段的对应统计及关联方法。 |
| `load_bearing_joints` | VLM 判断的主要承力关节、功能和接触依据。 |
| `gripper` | 欠驱动二指结构、具名关节与关键点、接触部位、被动弹簧及耦合约束。 |
| `mapped_grasp` | VLM 输出的单一基座位姿、关节组对应、抓持区域宽度及其派生奖励参数。 |
| `task_context` | 原始记录中的工具工作端和主要载荷类型。 |

映射以锤柄中点为工具坐标系原点，保留源物体坐标配准。数据源、记录和手侧由 `mapping/configs/mapping.yaml` 指定；源人手与热力图保留原始尺寸，VLM 按训练缓存的平均锤柄尺寸生成夹爪参考位姿。由返回的基座位姿变换 home 接触 Site 中点，得到 `u_mean_RL = x / 目标柄半长`，由同一旋转变换夹爪自身的闭合方向，连同模型输出的 `u_sigma_RL` 初始化现有 `mapping_prior`。后续反思可调整这三个机器人奖励参数，原始接触证据、承力分析和关节对应保持固定。 [映射输入](../mapping/export_mapping.py) · [证据与奖励参数](../mapping/mapping_encoder.py) · [夹爪结构读取](../mapping/omnipicker_adapter.py)

### 3.2 VLM 配方生成与反馈修正

初始 VLM 请求返回 `bionic_mapping`、奖励程序和设计理由。`reward_designer` 保存最终 `mapping.json`、`reward_v1.json` 和 `grasp_preview.png`，不保存热力图或请求中间文件。预览展示模型返回的唯一参考位姿及关节组对应，并圈出承力关节。该抓姿用于引导奖励，训练的初始抓姿仍来自场景缓存中的 AnyGrasp 候选。 [初始生成入口](../vlm_reward/reward_designer.py) · [初始提示词](../vlm_reward/prompts/reward_design.md)

奖励配方使用 V3.0 JSON。VLM 可用物理测量定义新算子（`operators`）与中间指标（`metrics`），并通过 `reward` 自由组合逐回合回报。PPO 直接使用该程序。后续反思可以增删或替换整套定义。 [配方 Schema](../vlm_reward/reward_schema.py) · [程序接口](../vlm_reward/prompts/reward_program.md)

每轮由同一次 VLM 请求依次进行仿生评价、任务评价和奖励反思。仿生评价对照原始人手照片与悬空抓取的三视角闭合末帧，说明抓持位置、两指对向及包覆关系的优点和不足；任务评价只比较当前和历史的完整任务完成率、成功敲击平均力度，不计算分数、综合分或轮次排名。奖励修正再结合这些评价、人手照片和映射、当前配方，以及本轮程序的输入测量、自定义指标和代表性阶段帧。两方向文字评价、原始任务参数与历史写入当轮 `evaluation.json`，下一阶段程序使用 V3.0 JSON，生成记录包含模型、响应 ID、父配方 ID、反馈目录和生成理由。末轮仍评价，但不保存返回的新配方或继续训练。[反思提示词](../vlm_reward/prompts/reward_reflection.md) · [闭环调度器](../vlm_reward/reward_evolution.py)

### 3.3 AnyGrasp 引导的 RL 策略

场景准备阶段缓存初始物理状态、深度图和 AnyGrasp 候选。训练时 SGS 根据各场景最近的 `task_success` 历史分配场景采样概率，reset 绑定选中场景的 AnyGrasp 最高分候选。策略使用 87 维 `privileged` 观测，actor 针对该候选输出一次 6 维局部残差。平移按 `tanh` 后的分量乘 `0.10 m`，旋转按 `tanh` 后的轴角分量乘 `π/5 rad`，再与候选基座位姿合成。 [重置与观测](../generation/resets.py) · [残差合成与敲击轨迹](../generation/actions.py) · [SGS](../generation/curriculum.py)

Critic 在 PPO 中估计状态价值。阶段结束后，actor 对 `eval` 划分中每个场景的 AnyGrasp 最高分候选输出确定性残差，仿真执行一次完整尝试，保存指标与回放帧。配方切换发生在两段独立的训练调用之间，续训使用 `--resume`、`--reward-recipe-override` 和本阶段的 `--log-dir`。 [候选推理](../hammer_rl/inference.py) · [训练入口](../hammer_rl/train.py) · [评估入口](../hammer_rl/evaluate.py)

## 四、运行与产物

从项目根目录运行。使用 `hammer` 环境，预先设置可接收图像和 JSON Schema 输出的 Responses API 服务地址 `OPENAI_BASE_URL` 与密钥 `OPENAI_API_KEY`。默认模型由 YAML 配置指定。`--hand-image` 支持单张人手抓锤照片或仅包含照片的目录；目录中的照片按文件名排序，初始奖励生成和每轮反思均读取全部照片。 [VLM 配置](../vlm_reward/configs/vlm.yaml)

```bash
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg

output_dir="weight/hammer_rl/runs/vlm_$(date +%Y%m%d_%H%M%S)"
python -m vlm_reward.reward_designer \
  --hand-image data/grasp_picture \
  --data-file weight/hammer_rl/reset_bank_v1_256.npz \
  --description "保持三次有效命中及卸载前持有，提高各次敲击平均力" \
  --output-dir "$output_dir" \
  --total-iterations 10000 \
  --max-iterations 5000
```

保存预览和初始奖励后自动启动训练。`--total-iterations` 表示总训练 PPO 更新数，默认 10000；`--max-iterations` 表示每轮内循环的 PPO 更新数，默认 5000。外循环次数为两者相除向上取整，末轮只追加剩余更新。例如总计 12000、每轮 5000 时，依次训练 5000、5000、2000 次。每阶段训练后执行评估，只有后面还有训练阶段时才修正奖励，因此奖励修正次数为外循环次数减一。总数不超过内循环轮次时，仅执行 V1 训练和评估。

| 产物 | 用途 |
| --- | --- |
| `mapping.json`、`grasp_preview.png` | 保存原始先验、机器人映射和初始关键点对照。 |
| `reward_vN.json` | 保存第 N 阶段实际使用的配方。 |
| `ppo_vN/run_config.json`、`ppo_vN/model_<iteration>.pt` | 保存本阶段配置与训练权重。训练入口的 `checkpoint:` 行给出交接用的最终权重。 |
| `feedback_vN/metrics.npz`、`feedback_vN/frames/index.json` 与关键帧 | 保存本阶段完整反馈评估及闭合、抬升、挥击前、挥击结束的代表性图像。 |

PPO 使用 reset bank 的 `train` 划分，闭环评估使用同一 bank 的 `eval` 划分。因为 `eval` 参与奖励修正，最终独立测试使用 `generation.prepare --test-set` 生成的另一份缓存。锤击实验可在不同锤柄尺寸和初态下分析完整成功率与各次敲击力度。清扫和单视角点云直接生成抓姿属于后续研究方向。 [场景准备](../generation/prepare.py) · [训练和评估指标](TRAINING_METRICS.md)
