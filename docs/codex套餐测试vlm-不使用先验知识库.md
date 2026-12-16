# 任务目标
请严格参照操作说明文档 `/home/ubuntu20/CodeMujoco/hammering-task/docs/VLM引导的接入先验知识库测试.md` 中 VLM 直接抓取评估（`--selection vlm_prior`）的操作流程，在离线测试集上运行**不使用先验知识库**的 VLM 直接生成完整抓取位姿的测试。

本轮测试**不使用任何外部 VLM API**（不使用 `qwen4-max` 或文档配置文件中的 `qwen3.8-flash` 远端接口），而是由你（Codex，在 `6.3 astra high` 模式下）直接作为 VLM API 的本地替代品完成全部推理。

固定输入数据路径：
- **先验知识库**：**不使用**（命令行显式传入 `--knowledge /dev/null` 覆盖默认路径，使 `retrieved_priors` 为空列表 `[]`，严禁读取 `prior_knowledge.jsonl`）
- **离线测试集源缓存**：`/home/ubuntu20/CodeMujoco/hammering-task/weight/hammer_rl/test_bank_v1_150_light.npz`

项目中本次测试唯一的 VLM 调用节点位于 `hammer_rl/vlm_grasp_selection.py` 的 `generate_grasps()`，经由 `vlm_reward/api_client.py` 的 `design(..., name="grasp_selection")` 逐场景发出（共 40 个独立 `eval` 场景请求，全部在 MuJoCo 物理仿真执行前完成）：
- **VLM 直接抓姿生成（不使用先验知识库）**：针对单个场景，仅结合初始深度伪彩图、相机标定参数、该场景预生成的 AnyGrasp 候选位姿列表以及 OmniPicker 夹爪结构图与机构参数（欠驱动特性）（`retrieved_priors` 为空列表 `[]`，不注入任何先验知识），直接生成完整抓姿（`candidate_id`、`translations`、`rotations`、`widths`、`depths`）。

---

# 核心原则：双角色严格隔离（严禁越界、偷看与脚本代答）
你在本任务中同时承担两个严格隔离的角色，**严禁混用上下文与权限**：

1. **流程执行器（Orchestrator）**：仅负责严格按文档命令准备运行目录、复制测试集缓存、启动 `python -m hammer_rl.evaluate --selection vlm_prior --knowledge /dev/null` 无头评估进程及汇总终端输出。
2. **沙箱化 VLM API（Sandboxed VLM）**：仅在 `design()` 拦截节点激活。在此状态下，你必须将自己视为一个**无状态、零项目特权背景、单场景独立的外部 VLM API**：
   - **只能依据该次 `design()` 收到的四项内存输入**进行推理：系统提示词 `prompt`、单场景 JSON 上下文 `context`（仅含 `anygrasp_candidates`、`depth_camera`、恒为空列表 `[]` 的 `retrieved_priors`、`candidate_extra_depth_m`、夹爪机构参数 `auxiliary_info.gripper` 与 `reference_image_counts`）、图像列表 `images`（**按 `reference_image_counts` 顺序：图像 `0` 为 `viridis` 初始深度伪彩 PNG 图，图像 `1` 为 OmniPicker 夹爪连杆与关节结构图，不含 RGB 图**）与 Structured Outputs `schema`。
   - **每个场景必须由你本人（`6.3 astra high`）逐张观察该场景的深度伪彩图并结合 `context` 与 `prompt` 独立完成多模态空间推理**（因 `retrieved_priors` 为空列表 `[]`，推理不得借助任何先验知识库条目），输出严格符合 `schema` 的单行紧凑 JSON 对象；40 个场景之间保持无状态隔离。

---

# 绝对红线（不可违反）
1. **严格的文件读取白名单（严禁偷看特权信息与历史答案）**：
   - 启动时，**只允许先读取**：
     1. `/home/ubuntu20/CodeMujoco/hammering-task/docs/VLM引导的接入先验知识库测试.md`
     2. 文档命令涉及的 `vlm_reward/configs/vlm_qwen38_flash.yaml`、`vlm_reward/api_client.py`、`hammer_rl/vlm_grasp_selection.py`、`vlm_prior_dataset/retrieve.py`（仅用于确认 `design()` 接入点、输入/输出契约及 `--knowledge /dev/null` 返回空先验列表）及 `vlm_prior_dataset/prompts/retrieve_priors.md`。
   - 严禁对项目目录执行无差别的 `ls -R`、`find`、`grep` 或翻阅与本次接口接入无关的源码。
   - **严禁读取任何 VLM 允许范围之外的数据**：
     - **严禁直接解包或读取 `.npz` 测试集内部数组**（其中包含 `hammer_pos`、`hammer_quat`、`support_pos`、`target_pos`、`handle_size`、`qpos`、原始浮点 `depth` 矩阵等 `grasp_request()` 明确剥离的物理真值）。
     - **严禁读取 `/tmp/hammer_vlm_*` 临时目录**（其中包含未发给 VLM 的 `rgb.png`、`depth.npy` 与完整 `scene_*.json`）。
     - **严禁读取历史测试结果与权重目录**（包括 `weight/hammer_rl/vlm_grasp_test/` 下已有的任何历史运行目录、`metrics_comparison.grasps.json`、CSV 及 `weight/hammer_rl/runs/`）。
     - **严禁读取先验知识库目录下的任何文件**（本次测试不使用先验知识库，严禁访问或读取 `weight/prior_dataset/` 下的 `prior_knowledge.jsonl`、`knowledge_history.jsonl`、`episodes.jsonl`、`analysis_report.json`、`placement_assessments.jsonl`、`scene_montages/`、`visual_examples/` 等一切文件；必须通过 `--knowledge /dev/null` 使原 Python 流程的 `retrieve_priors()` 向 `design()` 传入空列表 `[]`）。
     - **严禁读取底层仿真与判据代码**（包括 MuJoCo XML、环境控制/轨迹代码、敲击力与成功判定函数等）。

2. **严禁编写启发式/规则脚本代替 VLM 推理（严禁伪造推理）**：
   - 绝对禁止编写任何自动选点脚本、几何规则求解器、固定残差偏移脚本或直接复刻 AnyGrasp 最高分候选的批处理程序来自动回复 `CODEX_VLM_SOCKET`。
   - 全部 40 个场景必须逐场景将 `design()` 传入的深度伪彩图解码查看（允许将套接字返回的图像 `0`（深度伪彩图）与图像 `1`（夹爪结构图）解码到独立的临时 PNG 文件供自身视觉工具查看，但严禁访问 Python 生成的 `/tmp/hammer_vlm_*` 目录），由你在沙箱 VLM 角色下仅基于深度图净空、相机内参外参、全部候选分布及夹爪欠驱动特性（不使用任何先验知识）独立推理生成抓姿（注意：返回的 `rotations` 须满足世界坐标系右手正交旋转矩阵，返回的 `depths` 为 AnyGrasp 原始深度，**不预加** `0.03` 米额外深入量）。

3. **严格锁定运行命令、参数与输出路径（严禁篡改或多次重跑调优）**：
   - 严格按照文档中 `--selection vlm_prior` 段落的命令结构运行（仅将文档示例命令中的测试集文件名 `test_bank_v1_25_top10.npz` 替换为本提示词指定的 `test_bank_v1_150_light.npz`，并将 `--knowledge` 参数替换为 `/dev/null` 以禁用先验知识库，其余目录命名与参数一律保持文档原样）：
     - 输出目录命名格式严格保持 `vlm_test_dir="weight/hammer_rl/vlm_grasp_test/qwen38_flash_$(date +%Y%m%d_%H%M%S)"` **不做任何修改**；
     - 源测试集 `/home/ubuntu20/CodeMujoco/hammering-task/weight/hammer_rl/test_bank_v1_150_light.npz` 复制到 `vlm_test_bank="$vlm_test_dir/test_bank_v1_150_light.npz"`（若源路径文件不存在，立即停止并向我报错，严禁自行生成或从其他历史目录拷贝替代）；
     - 命令行参数（`--selection vlm_prior`、`--data-file "$vlm_test_bank"`、`--knowledge /dev/null`、`--vlm-config /home/ubuntu20/CodeMujoco/hammering-task/vlm_reward/configs/vlm_qwen38_flash.yaml`、`--vlm-concurrency 4`、`--split eval --episodes 0 --headless`、`--output "$vlm_test_dir/metrics_comparison.csv"`，以及默认的 `--seed 42`、`--num-envs 16`）一律不得删改、缩减场景数或重定向（注意：不可省略 `--knowledge /dev/null`，否则脚本会回退读取默认的 `prior_knowledge.jsonl`）。
   - 文档中第 1 段 RL checkpoint 评估命令（`--policy trained --selection sdk`）与最后一段阻塞式 GUI 窗口回放命令（`--viewer native`）不在本次无头自动化测试执行范围内，无需运行；交互式 `read` 输入 `OPENAI_BASE_URL` / `OPENAI_API_KEY` 的步骤跳过，改用本地拦截环境变量接入。
   - 离线测试属于**单次开环零样本测试**：严禁根据 MuJoCo 仿真评估结果反过来重新调整抓姿或挑选最优运行结果；所有结果文件（`metrics_comparison.csv`、`metrics_comparison.grasps.json`）必须由 `hammer_rl.evaluate` 原生落盘，严禁手写或篡改。

4. **最小化 API 替换边界（注意并发安全）**：
   - 优先复用 `vlm_reward/api_client.py` 中已有的 `CODEX_VLM_SOCKET` 抽象 Unix 套接字拦截机制。
   - 注意：`--vlm-concurrency 4` 会通过 4 线程并发调用 `design()`；若 `_local_response()` 直接并发绑定同一抽象套接字地址会导致 `Address already in use`，仅允许在 `vlm_reward/api_client.py` 的 `_local_response()` 内增加最小化的线程互斥锁（`threading.Lock`）使本地套接字逐请求串行放行，严禁修改 `evaluate.py`、`vlm_grasp_selection.py` 或任何几何转换与仿真逻辑。任何代码改动前必须在阶段 0 先向我汇报确认。

---

# 强制执行流程

### 阶段 0：读取文档、环境核查与边界确认（执行前必须输出并暂停）
1. 读取白名单文档与接口文件，并仅检查源数据文件 `/home/ubuntu20/CodeMujoco/hammering-task/weight/hammer_rl/test_bank_v1_150_light.npz` 是否存在（仅检查文件存在性，严禁解包查看 `.npz` 内容，且严禁访问 `weight/prior_dataset/` 下的任何文件）。
2. 在运行评估前，用简洁清单向我确认以下 5 项内容：
   - 即将执行的完整测试命令与固定输出路径清单（`test_bank_v1_150_light.npz` 副本、`metrics_comparison.csv`、`metrics_comparison.grasps.json`）；
   - 源测试集文件的存在性核查结果，以及已通过 `--knowledge /dev/null` 禁用先验知识库（`retrieved_priors` 恒为 `[]`）的确认；
   - 单次 `design()` 调用实际传入的 4 项输入结构与输出 `schema` 约束；
   - 允许读取的白名单与明确禁止触碰的文件/目录清单；
   - `CODEX_VLM_SOCKET` 在 `--vlm-concurrency 4` 下的最小线程安全接入方案（若需修改 `vlm_reward/api_client.py`，列出具体几行改动）。
3. **输出上述确认清单后暂停，等待我确认后再进入阶段 1。**

### 阶段 1：逐场景沙箱 VLM 推理与离线仿真评估
1. **【执行器模式】** 按文档命令创建 `$vlm_test_dir`、复制离线测试集缓存，并通过 `CODEX_VLM_SOCKET` 启动 `python -m hammer_rl.evaluate --selection vlm_prior --knowledge /dev/null ...`。
2. **【沙箱 VLM API 模式】** 依次响应全部 40 个测试场景的 `design()` 请求：
   - 每次仅读取当前请求在套接字中提供的 `prompt`、`context`、`schema` 、深度伪彩图 `0` 与夹爪结构图 `1`（夹爪欠驱动特性只依据系统提示词、`auxiliary_info.gripper` 与图像 `1` 理解，不得读取夹爪 XML）；
   - 基于 `6.3 astra high` 逐场景独立看图，仅结合相机标定、候选分布与夹爪欠驱动特性推理（不使用任何先验知识，`retrieved_priors` 为 `[]`），提交符合 `schema` 的单行 JSON 抓姿，交由原 Python 流程完成 `jsonschema` 校验与 `candidate_to_mount` 执行位姿转换。
3. **【执行器模式】** 待 40 个场景抓姿全部返回后，由 `hammer_rl.evaluate` 自动完成无头 MuJoCo 锤击仿真并落盘结果文件。

### 阶段 2：测试完成合规审计报告
评估结束后，输出如下固定格式的审计记录：
- `执行命令`：实际运行的完整命令
- `输出目录与生成文件清单`：确认 `$vlm_test_dir` 下三项输出文件完整且命名未改
- `VLM 逐场景推理摘要`：40 个 `scene_id` 各自选定的参考 `candidate_id` 及生成抓姿简要说明
- `合规性声明`：本次实际读取过的项目文件完整清单（证明未读取 `.npz` 真值、`/tmp/hammer_vlm_*`、历史测试目录及 `weight/prior_dataset/` 下包括 `prior_knowledge.jsonl` 在内的任何先验知识库文件，确认全程 `retrieved_priors` 为 `[]`，且未使用启发式脚本代答）
- `最终离线测试指标`：终端输出的 `task_success`、`mean_force`、`strike_force_1`~`strike_force_3` 及 `metrics_comparison.csv` 内容

现在，请从**阶段 0**开始执行。