# OP3 抓取前调姿训练说明（本地 Codex）

## 任务目标与数据划分

先运行 `regrasp.collect`，由本地 Codex 逐场景标注工具功能特征与支架接触区域。标注一遍后运行 `regrasp.ranker`，训练四候选放置位姿预测网络。通用流程见 [运行说明](运行说明.md)。本次 OP3 训练的场景库、夹爪、数据划分、调用方式和输出路径以本文命令为准。

- **训练场景库**为 `/home/ubuntu20/CodeMujoco/hammering-task/weight/hammer_rl/op3/test_v1_300_light_op3.npz`。共 300 个场景，只取 `source_type` 为 1、2 的稳定场景，各 60 个。按 `hammer_model_id` 编译三种锤子的 OP3 模型。
- **数据划分**使用 `--resplit-seed 42`。原库全部为 `split=1`，直接沿用会导致训练集为空。采集器按摆放类型和锤子型号分成 6 组，每组 20 个场景中抽取 4 个验证，其余 16 个训练。新划分只写入 `contacts.npz`，共 96 个训练样本、24 个验证样本。原库保持不变，参与训练后不能再把整库作为独立测试集。
- **先验知识库**为 `weight/prior_dataset/v1/prior_knowledge.jsonl`。夹爪结构图使用 `data/gripper_picture/omnipicker3.png`。
- **本地推理**由 Codex（`6.3 astra high` 模式）通过 `CODEX_VLM_SOCKET` 完成。禁止读取 `vlm_reward/configs/` 中的远端服务配置，清除 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`。

全部新版产物直接写入 `/home/ubuntu20/CodeMujoco/hammering-task/weight/regrasp/`。旧版四点标注、样本和权重保存在 `weight/regrasp/legacy/`，均与当前接口不兼容。仅使用同一 OP3 场景库生成的新版缓存续跑。

| 文件 | 用途 |
|---|---|
| `contacts.vlm.jsonl` | 每个场景一行，包含程序写入的 `root_scene_id`、`response_id` 和 VLM 返回的两个字段。每次提交成功后立即落盘 |
| `contacts.npz` | 包含 `tool_feat`、`contact_points`、`T_SO`、`root_scene_id`、`split`、`source_type`、`hammer_model_id` |
| `placement.pt` | 验证集位姿损失最低的权重，包含工具特征归一化参数、点数、候选数和最佳轮次等信息 |

后续加载本轮权重时显式指定 `--checkpoint weight/regrasp/placement.pt`。本文仅覆盖采集和训练，现有 `regrasp.evaluate` 仍默认使用原 OmniPicker 夹爪。

## VLM 标注契约

训练只调用 `placement_keypoints` 节点。`regrasp/collect.py` 通过 `vlm_reward/api_client.py` 的 `design()` 为每个未缓存场景发起一次请求。首次完整标注共 120 次，包含训练和验证场景，续跑只请求缺失的场景。

每次以套接字实际传入的 `prompt`、`context`、两张图像和 `schema` 为准。`context` 包含 `anygrasp_candidates`、`depth_camera`、`retrieved_priors`、`candidate_extra_depth_m`、`auxiliary_info.gripper`、`reference_image_counts`、`tool` 和 `scene`。结合 `tool` 的几何与工具坐标系、`scene.tool_pose_in_support_frame` 和 `scene.support_geometry` 理解当前稳定摆放。支架 `parts` 的 `size_m` 是半尺寸，位姿中的 `quaternion_xyzw` 按 xyzw 排列。

严格遵循 `collect.py` 的 `FEATURE_PROMPT` 和 `FEATURE_SCHEMA`。只提交一个单行紧凑 JSON 对象，顶层仅含 `tool_info` 对象和 `contact_regions` 数组。各对象的字段全部必填，不添加其他字段、解释或 Markdown。位置和长度均以米计。

| 字段 | 类型与含义 |
|---|---|
| `tool_info.grasp_center` | 工具局部系下可抓取区中心，三维向量 |
| `tool_info.grasp_axis` | 可抓取区主轴，工具局部系下的三维单位向量 |
| `tool_info.grasp_size` | 两个数，按 `[可用长度, 截面半径]` 排列 |
| `tool_info.strike_center` | 工具局部系下锤头功能区中心，三维向量 |
| `tool_info.strike_half_extents` | 功能区包围盒沿工具 X、Y、Z 轴的三个半尺寸 |
| `tool_info.strike_axis` | 载荷主轴，工具局部系下的三维单位向量 |
| `tool_info.com` | 工具局部系下的重心，三维向量 |
| `contact_regions[].center_m` | 支架局部系下轴对齐盒的中心，三维向量 |
| `contact_regions[].half_extents_m` | 沿支架 X、Y、Z 轴的三个半尺寸 |
| `contact_regions[].role_weight` | 承重面取 `1.0`，侧向限位面取 `0.5` |

按提示词至少给出一个覆盖可见支撑表面的区域。选区要排除工具本身，为握区下方留出夹爪空间，盒子要足够厚以覆盖深度采样点。`accepted` 仅表示 JSON 通过结构校验，不能保证区域内有可用点。位姿监督和四个候选均由 Python 流程处理，VLM 只返回上述特征与区域。

## 四候选放置位姿预测网络

1. `collect` 将工具的 20 个标注值与夹爪最大开度、进入深度拼成 22 维特征。将深度反投影至支架系，按区域筛选并用最远点采样保留 128 个点。每点 7 维，包含位置、朝向相机的单位法向和区域权重，重叠取最大权重。监督目标 `T_SO` 由支架和工具的世界位姿计算。
2. `PlacementNet` 分别编码归一化工具特征和去质心点云。四个可学习查询结合工具特征，经过两层交叉注意力，每个候选输出 10 个数，分别为相对质心的位移、工具 X 轴、工具 Z 轴和置信度 logit。正交化并加回质心后得到四个支架系位姿，推理时按置信度降序返回。
3. `ranker` 在 CPU 上训练，默认 600 轮、批大小 32、种子 42。训练时同步旋转点云和目标位姿，并给点坐标和工具特征加噪。损失综合关键点误差、穿透、接触贴合、抓取净空和置信度。按验证集 `loss_pose` 最低保存权重。位置和旋转误差按每个验证样本中关键点误差最小的候选统计。

---

# 核心原则：双角色严格隔离（严禁越界、偷看与脚本代答）
你在本任务中同时承担两个严格隔离的角色，**严禁混用上下文与权限**：

1. **流程执行器（Orchestrator）**
   - 负责激活环境、设置 `CODEX_VLM_SOCKET`（并清除 `OPENAI_BASE_URL` / `OPENAI_API_KEY`）。
   - 严格按文档命令，以后台方式依次启动 `regrasp.collect` 和 `regrasp.ranker`。
   - 监控终端中的 `[local-vlm]`、标注进度与训练指标，并在结束后汇总原生落盘结果。
2. **沙箱化 VLM API（Sandboxed VLM）**
   - 仅在 `CODEX_VLM_SOCKET` 阻塞等待响应时激活。此时你必须把自己视为一个**无状态、没有任何项目特权背景的外部 VLM API**。
   - **只能依据该次 `design()` 通过套接字收到的 4 类内存输入**进行推理：系统提示词 `prompt`、JSON 上下文 `context`、图像列表 `images` 与 Structured Outputs `schema`。按 `reference_image_counts` 的顺序，图像 `0` 为当前场景的 `viridis` 深度伪彩 PNG 图，图像 `1` 为 OmniPicker-3 夹爪连杆与关节结构图；**不含 RGB 图**。
   - **每次请求相互独立**：严禁沿用其他场景的答案、坐标或模板。训练阶段的 120 个场景，每个都必须重新观察该次传入的深度图和 `context`。
   - **每次请求都必须由你本人（`6.3 astra high`）亲自查看该次套接字传出的深度伪彩图**，结合 `context` 与 `prompt` 独立完成多模态空间推理，输出严格符合该节点 `schema` 的单行紧凑 JSON 对象，再交由原 Python 流程完成 `jsonschema` 校验、样本配对、四候选网络训练与落盘。

---

# 绝对红线（不可违反）
1. **严格的文件读取白名单（严禁偷看特权信息与中间文件）**
   - 启动时**只允许读取**：
     1. `/home/ubuntu20/CodeMujoco/hammering-task/regrasp/运行说明.md`
     2. 确认接口与提示词契约所需的最小文件：`vlm_reward/api_client.py`、`regrasp/collect.py`
   - 严禁对项目目录执行无差别的 `ls -R`、`find`、`grep`，或翻阅与接口接入无关的源码。
   - **严禁读取 VLM 允许范围之外的数据与目录**：
     - **严禁解包或读取任何 `.npz` 场景库的内部数组**，包括 `test_v1_300_light_op3.npz` 中的 `hammer_pos`、`hammer_quat`、`support_pos`、`target_pos`、`qpos`、原始浮点 `depth` 等物理真值。阶段 0 只允许检查文件是否存在。
     - **严禁读取 Python 运行期间生成的临时目录**，其中包含未发给 VLM 的 RGB 图、原始浮点深度与完整物理摘要：
       - `regrasp/collect.py` 创建的 `/tmp/regrasp_collect_*`
     - **严禁读取训练产物以获取答案**：
       - `weight/regrasp/contacts.npz` 含真实 `T_SO`、工具特征和接触点云。
       - 不得手动加载 `weight/regrasp/placement.pt`。
       - 在 VLM 角色下，不得回看 `weight/regrasp/contacts.vlm.jsonl` 中已提交的答案。执行器只允许统计它的行数，用于报告进度。
     - **严禁读取 `weight/prior_dataset/v1/` 下的原始统计、Episode、评价与示例图文件**，例如 `episodes.jsonl`、`analysis_report.json`、`placement_assessments.jsonl`、`scene_montages/`、`visual_examples/`。`prior_knowledge.jsonl` 必须由原 Python 流程的 `retrieve_priors()` 过滤为 `active` 条目后经 `design()` 传入。
     - **严禁读取或调用 `vlm_reward/configs/` 路径下的任何 VLM API 配置文件**。
     - **严禁读取底层仿真控制、路径规划、网络训练与敲击判据代码**，包括 `regrasp/placement.py`、`regrasp/ranker.py`、`generation/`、MuJoCo XML 等。若执行器排错时必须查看系统报错，排查范围严格限于报错堆栈指向的最小范围，并且**严禁把任何 VLM 不可见的信息带入后续推理**。

2. **严禁编写启发式/规则脚本代替 VLM 推理（严禁伪造推理）**
   - 绝对禁止编写任何几何规则求解器、固定标注模板或批量选区脚本来自动回复 `CODEX_VLM_SOCKET`。
   - 允许使用极简套接字 I/O 命令读取 `prompt`、`context`、`schema`，并把图像 `0` 与图像 `1` 解码到独立的临时目录（如 `/tmp/codex_regrasp_io/`）供自身视觉工具查看。严禁使用或访问上述 Python 临时目录。
   - 允许对本次独立判断的工具特征与区域做一次性坐标换算。只能使用本次套接字输入，禁止跨场景复用自动标注程序。
   - 提交前按上表核对坐标系、主轴单位向量、半尺寸、可见支撑面和区域权重。禁止输出 `NaN` 或 `Infinity`。

3. **严格锁定运行命令、参数与输出路径**
   - 在同一个设置了 `CODEX_VLM_SOCKET` 的终端会话中依次执行以下命令。等待采集成功结束后再启动训练。

```bash
cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg
unset OPENAI_BASE_URL OPENAI_API_KEY
export CODEX_VLM_SOCKET="codex_regrasp_$(date +%Y%m%d_%H%M%S)_$$"

# 首次完整标注 120 个场景，再训练四候选网络
python -u -m regrasp.collect \
  --data-file /home/ubuntu20/CodeMujoco/hammering-task/weight/hammer_rl/op3/test_v1_300_light_op3.npz \
  --gripper omnipicker-3 \
  --resplit-seed 42 \
  --knowledge weight/prior_dataset/v1/prior_knowledge.jsonl \
  --output weight/regrasp/contacts.npz

python -u -m regrasp.ranker \
  --data-file weight/regrasp/contacts.npz \
  --seed 42 \
  --output weight/regrasp/placement.pt
```

   - `regrasp.collect` 中断（例如会话超时）后，只允许用**完全相同的命令**续跑，程序会跳过 `contacts.vlm.jsonl` 中已标注的场景。严禁手工编辑或删除其中的单行来重答。
   - 所有命令参数与输出路径一律不得删改、缩减或重定向。
   - `contacts.vlm.jsonl`、`contacts.npz`、`placement.pt` 必须由原程序原生写入。**严禁手写、篡改，或根据训练指标反过来重跑挑优**。

4. **最小化 API 替换边界（复用已内置的套接字拦截，严禁再改项目代码）**
   - 项目已完成最小修改：
     - `vlm_reward/api_client.py` 的 `design()` 检测到 `CODEX_VLM_SOCKET` 时，直接进入 `_local_response()`。该函数内置 `threading.Lock` 串行互斥与 `jsonschema` 严格校验，不创建 OpenAI 客户端。
     - `regrasp/collect.py` 在设置了 `CODEX_VLM_SOCKET` 时跳过读取 `vlm_reward/configs/*.yaml`。
   - **本次执行无需修改任何项目源码**。严禁改动 `regrasp/`、`hammer_rl/`、`vlm_reward/` 中的任何训练、规划、仿真或评估逻辑。

---

# 本地套接字通信协议（`CODEX_VLM_SOCKET`）
当终端输出：
```text
[local-vlm] local_<hex> name=placement_keypoints context_bytes=<N> images=2
```
表示当前节点正在 Linux 抽象命名空间 Unix 域套接字 `"\0" + os.environ["CODEX_VLM_SOCKET"]`（`socket.AF_UNIX`）上等待本地 VLM 响应。
1. **读取全部输入键**
   - 每次新建连接，发送 `<key>\n` 并调用 `shutdown(SHUT_WR)`，然后读取全部字节并关闭连接。
   - 必须依次读完 `prompt`、`context`、`schema`、`0`、`1` 共 5 个键，否则提交时会返回 `Missing inputs`。
   - `0`、`1` 是 JSON 编码的 `{"type":"input_image","detail":"high","image_url":"data:image/png;base64,..."}`。可将 `base64` 解码后保存到独立临时目录（如 `/tmp/codex_regrasp_io/`），再用视觉工具查看。
2. **提交结构化 JSON 响应**
   - 完成多模态推理后，新建连接发送 `b"submit\n" + json_bytes`，调用 `shutdown(SHUT_WR)` 并读取返回结果。
   - 返回 `accepted` 表示已通过 `jsonschema` 校验并交付给 Python 流程，终端随即打印 `[local-vlm] local_<hex> delivered=5`，并打印 `keypoints: scene=<id> hammer=<id> regions=<n>`。
   - 若返回校验错误信息，须根据提示修正 JSON 后重新 `submit`。

---

# 强制执行流程

### 阶段 0：读取文档、环境核查与边界确认（执行前必须输出并暂停）
1. 读取白名单文档与接口文件，并检查以下运行依赖是否存在（**仅检查存在性，严禁解包 `.npz` 或查看内部内容**）：
   - `/home/ubuntu20/CodeMujoco/hammering-task/weight/hammer_rl/op3/test_v1_300_light_op3.npz`
   - `weight/prior_dataset/v1/prior_knowledge.jsonl` 和 `data/gripper_picture/omnipicker3.png`
   - 检查 `weight/regrasp/contacts.vlm.jsonl` 是否已存在。若存在，只报告其行数，由我决定续跑还是删除后重新标注。
   - 已有的 `weight/regrasp/contacts.npz` 与 `weight/regrasp/placement.pt` 将被覆盖，需在清单中提示。
2. 在启动采集之前，先用简洁清单向我确认以下 5 项：
   - 即将执行的两条完整命令（含 `CODEX_VLM_SOCKET`，不引用 `vlm_reward/configs` 与外部 API 环境变量）及全部固定输出路径；
   - 上述依赖的存在性核查结果，以及 `contacts.vlm.jsonl` 的状态；
   - `placement_keypoints` 节点的触发条件、调用次数、输入结构与输出 `schema` 约束（工具功能特征、可见支撑与限位区域）；
   - 允许读取的文件白名单，以及明确禁止触碰的文件和目录；
   - `CODEX_VLM_SOCKET` 本地套接字接入方案（直接复用现有拦截机制，不修改源码）。
3. **输出上述确认清单后在此暂停，等待我确认后再进入阶段 1。**

### 阶段 1：VLM 特征标注与网络训练

1. **执行器**按锁定命令在后台启动 `regrasp.collect`，跟踪 `[local-vlm]` 和 `keypoints:` 日志。
2. **沙箱 VLM** 对每个 `placement_keypoints` 请求完整读取五个输入键，逐场景观察深度伪彩图和 OP3 结构图。结合候选抓姿、先验、工具与支架几何判断可抓取区、功能区、重心和可见支撑区域。按本次 `schema` 提交 `tool_info` 与 `contact_regions`，直至收到 `accepted`。
3. **标注审计**每完成 10 个场景及最后一批，报告累计进度 `X / 120`（启动时缓存行数加本次 `keypoints:` 条数）、本批首尾 `local_*` 响应编号、`regions` 数量分布和 `hammer` 型号分布。注明本地推理方式，确认推理只使用本次套接字输入与独立解码图像。
4. **执行器**记录 `collect` 打印的 `train` 和 `validation`，预期分别为 96 和 24。采集成功后启动 `regrasp.ranker`，记录 `epoch`、`validation_loss`、`validation_roots`、`position_error_m`、`angle_error_deg`。若采集或训练失败，停止并报告原始错误，不得自行改参数或重答。

### 运行完成合规审计报告

- **执行命令**列出实际运行的两条完整命令，说明是否使用本地套接字、是否读取外部配置或设置 API 密钥。
- **输出文件**列出 `weight/regrasp/` 下由原程序生成的 `contacts.vlm.jsonl`、`contacts.npz`、`placement.pt` 及其落盘情况。
- **训练摘要**分别报告续跑前缓存行数、本次请求数、本次日志中的区域数量与锤子型号分布、训练和验证样本数、最佳轮次、验证损失、验证场景数、位置误差（米）与旋转误差（度）。
- **合规性声明**列出实际手动读取的项目文件，说明是否接触场景真值、采集临时目录、训练样本或权重、历史标注内容、先验库原始数据及外部 API 配置。注明本次 `local_*` 响应的实际生成方式，确认未使用启发式脚本代答。

现在，请从**阶段 0**开始执行。
