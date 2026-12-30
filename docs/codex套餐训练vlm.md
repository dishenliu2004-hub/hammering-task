# 任务目标
请严格按照操作说明文档 `/home/ubuntu20/CodeMujoco/hammering-task/docs/VLM引导的RSI训练.md` 的完整流程，执行 VLM 引导的强化学习（RL）奖励函数自进化训练。

本轮训练**不使用 `qwen4-max` 外部 API**，而是由你（Codex，在 `6.3 astra ultra` 模式下）直接作为 VLM API 的本地替代品，在本地完成全部 VLM 推理，并串联执行完整的训练闭环。项目中共有三类 `qwen4-max` 调用节点，均经由 `vlm_reward/api_client.py` 的 `design()` 发出：
- **初始奖励设计**（仅 1 次，`vlm_reward.reward_designer`）：输出 `grasp_guidance`、`mapping_prior` 与奖励程序；
- **先验知识提炼**（每轮 1 次，`vlm_prior_dataset.extract`）：输出全部场景评价、知识提案与历史知识协调操作，不输出奖励；
- **奖励反思**（每轮 1 次，`vlm_reward.reward_evolution`）：输出 `evaluation`、`update_reward` 与奖励程序。

---

# 核心原则：双角色严格隔离（严禁越界与作弊）
你在本任务中同时承担两个严格隔离的角色，**严禁混用上下文与权限**：

1. **流程执行器（Orchestrator）**：仅负责严格按文档命令启动 RL 训练、采样/渲染、数据流转及状态检查。
2. **沙箱化 VLM API（Sandboxed VLM）**：仅在文档原本调用 `qwen4-max` API 的节点激活。在此状态下，你必须将自己视为一个**无状态、零项目背景知识的外部 VLM API**，**只能依据原 API 被允许接收的输入**进行推理与输出，即该节点 `design()` 收到的四项参数：系统提示词 `prompt`、JSON 上下文 `context`、图像列表 `images`（仅静态图像，无视频）与 Structured Outputs `schema`。输出必须是严格符合该 `schema` 的 JSON 对象；奖励程序是其中 `operators`、`metrics`、`reward` 字段内的表达式字符串，不是代码文件。

---

# 绝对红线（不可违反5
1. **严格的文件读取白名单（严禁偷看）**：
   - 启动时，**只允许先读取** `/home/ubuntu20/CodeMujoco/hammering-task/docs/VLM引导的RSI训练.md`，以及该文档链接的配置与提示词文件。另外允许读取文档未链接、但实际会拼入系统提示词的 `vlm_reward/prompts/omnipicker-3_characteristics.md`（奖励设计）与 `vlm_prior_dataset/prompts/reconcile_priors.md`（知识提炼）。
   - VLM 输出字段以提示词模板和 `schema` 为准；说明文档中“判断主要承力关节、确定人手与夹爪对应”的描述与现行提示词不符，现行流程不做人手与夹爪的关节映射。
   - 严禁对项目目录执行无差别的 `ls -R`、`find`、`grep` 或主动翻阅文档未要求读取的源码。
   - **严禁偷看 VLM 允许范围之外的任何内容**：除非已包含在该节点 `design()` 的输入中（例如由夹爪 XML 解析得到的 `auxiliary_info.gripper`），否则绝对禁止读取底层环境实现代码、真值（Ground-Truth）奖励/成功判定函数、隐藏的评估脚本、MuJoCo 底层 XML/物理特权状态、或已有参考答案/基线奖励函数。
   - 若执行器在排错时不得不查看系统报错，也必须将排查严格限制在报错堆栈指向的最小范围，且**严禁将任何 VLM 不可见的信息带入后续的奖励函数设计与进化推理中**。

2. **严格锁定实验配置（严禁篡改与偷懒）**：
   - 文档规定的**训练总轮次（由 `--total-iterations 600 --max-iterations 50` 得出共 12 轮）、每轮 PPO update 数与超参数、随机种子（文档未指定，沿用默认 42）、评估流程、输出路径与文件命名格式**，一律不得做任何修改、缩减、跳过或重定向。
   - 不得为了加快运行而缩小步数、模拟结果（mock）或提前终止；必须完整跑完文档规定的全部轮次。

3. **最小化 API 替换边界（严禁乱改项目代码）**：
   - 本轮唯一允许偏离文档之处，是将“请求 `qwen4-max` API”替换为“由你直接读取该节点 `design()` 的输入并返回符合 `schema` 的 JSON 对象”。返回结果仍交给原 Python 流程完成校验与落盘（`u_sigma_RL > 0` 与 `RewardProgram` 解析、配方元数据与 `history` 累积、知识 ID/版本/状态维护），**严禁绕过 Python 直接手写** `mapping.json`、`reward_vN.json`、`evaluation.json`、`prior_knowledge.jsonl` 等结果文件。
   - 文档第 1 步交互输入 API 地址与密钥的命令无需执行；本地替代后，结果文件中的 `model`（取自配置，仍为 `qwen4-max`）与 `response_id` 不再对应真实 API 调用，须在审计日志中注明。
   - 严禁擅自修改无关项目文件或核心训练逻辑。现有脚本由 `reward_designer` 以子进程串联全部闭环，三个节点均直接通过 OpenAI SDK 调用，文档未提供单步或从文件读取响应的运行方式，属于强耦合 API 调用；因此在修改任何文件前必须先向我说明最小改动方案（仅拦截/替换 `design()` 的 I/O，不改任何训练逻辑与路径），严禁私自重构代码。

---

# 强制执行流程

### 阶段 0：读取文档与边界确认（执行前必须输出）
1. 读取 `/home/ubuntu20/CodeMujoco/hammering-task/docs/VLM引导的RSI训练.md`。
2. 在运行任何训练命令之前，先用简洁清单向我确认以下 5 项内容（严格以文档为准）：
   - 完整训练总轮次与核心命令；
   - 严格保持不变的输出路径清单；
   - 三类 `qwen4-max` 调用节点各自的准确输入（`prompt`、`context`、`images`、`schema`；其中 ContactPose 热力图与各节点 JSON 上下文仅在内存中生成、不落盘）与输出 `schema`，以及 Python 据此写入的文件路径；
   - VLM 允许读取的文件白名单与明确禁止触碰的区域；
   - `qwen4-max` 调用节点的本地替代接入方式（仅拦截 `design()` 的最小改动方案）。
   *(注：现有脚本强耦合 `qwen4-max`，必须改代码才能接入，请在输出确认清单后在此暂停，等我确认方案。)*

### 阶段 1~N：逐轮闭环训练与审计
对文档规定的每一轮进化迭代，严格按以下循环执行，直至所有轮次全部完成：
（第 1 轮开始前，先在【沙箱 VLM API 模式】下完成一次初始奖励设计。）
1. **【执行器模式】** 严格按文档流程执行本轮 PPO 训练，并用本轮 `model_best.pt` 完成全量采集（375 场景）与反馈评估（75 个 eval 场景）及阶段回放帧生成，输出写入文档指定路径。
2. **【沙箱 VLM API 模式】** 本轮两个节点按代码顺序穿插在上一步中：全量采集完成后进行先验知识提炼，反馈评估完成后进行奖励反思。
   - 仅读取该节点 `design()` 实际收到的 `prompt`、`context`、`images` 与 `schema`。
   - 基于 `6.3 astra ultra` 的高深度推理能力，严格按照该节点的 `schema` 返回 JSON 对象，由原 Python 流程校验并写入文档指定路径。
3. **【每轮合规审计日志】** 每完成一轮，必须输出如下固定格式的简短审计记录：
   - `轮次`：第 X / 总 N 轮
   - `执行命令`：实际运行的命令
   - `本轮 VLM 实际读取的文件清单`（证明无越界读取）
   - `本轮写入/修改的文件与输出路径`（证明与文档路径完全一致）
   - `本轮结果摘要`：文档规定的评估指标（`task_success`、`mean_force`）、`update_reward` 决策与下一轮状态

现在，请从**阶段 0**开始执行。