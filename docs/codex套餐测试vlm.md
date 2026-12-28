# 任务目标
请基于 `/home/ubuntu20/CodeMujoco/hammering-task/regrasp/evaluate.py`（并参考 `/home/ubuntu20/CodeMujoco/hammering-task/regrasp/运行说明.md` 中“2. 测试流程”与“3. 调用 VLM API 训练并评测”的环境与结果说明；`regrasp/` 已按下方闭环规则完成最小源码适配，阶段 0 仅核对并汇报确认），在离线测试集上运行“VLM 摆放判断与抓姿生成同步进行 → `conditional`/`poor` 时必调用放置权重并以该 VLM 抓姿搬放调姿、循环重判 → 抓取到三击”的完整测试。本轮直接使用已训练的放置网络权重，**不运行** `regrasp.collect` 与 `regrasp.ranker`。

本轮测试**不使用任何外部 VLM API**（不使用 `qwen4-max` 或 `vlm_reward/configs/` 下任何配置文件对应的远端接口），而是由你（Codex，在 `6.3 astra high` 模式下）直接作为 VLM API 的本地替代品完成全部推理。

固定输入数据路径：
- **先验知识库**：`/home/ubuntu20/CodeMujoco/hammering-task/weight/prior_dataset/omnipicker3/v1/prior_knowledge.jsonl`
- **离线测试集源缓存**：`/home/ubuntu20/CodeMujoco/hammering-task/weight/hammer_rl/op3/test_v1_45_light_op3.npz`（按原始顺序评测 hammer-1、hammer-2、hammer-3 的全部 `eval` 放置场景，共 300 个）
- **放置网络权重**：`/home/ubuntu20/CodeMujoco/hammering-task/weight/regrasp/placement.pt`（按 OmniPicker-3 夹爪特征训练）
- **测试夹爪**：OmniPicker-3（`--gripper omnipicker-3`；仿真场景 `assets/scenes/scene2.xml`，夹爪结构图 `data/gripper_picture/omnipicker3.png`，夹爪特性提示词 `vlm_reward/prompts/omnipicker-3_characteristics.md`）
- **重拍运行依赖**：`weight/local_runtime`（AnyGrasp SDK 与授权）及 `weight/pretrained_weights/anygrasp/checkpoint_detection.tar`

每个场景按以下闭环逻辑执行（默认 `--max-adjustments 2`）：
1. 每轮开始时，VLM 读取当前场景深度图、AnyGrasp 候选、夹爪信息与先验，**判断当前位置是否适合抓取（`placement_assessment`）与生成当前情况下的抓取位姿（`grasp_selection`）同步进行**（两个独立节点同轮并发发起）。
2. 当判断物体的放置姿态是 `conditional` 或 `poor` 且已调姿次数未达上限（`< --max-adjustments`）时，**一定要调用放置网络训练权重（`placement.pt`）进行抓取前的姿态调整**：VLM 生成工具功能特征 `tool_info` 与支架接触区域 `contact_regions`（`placement_contacts`），程序将其转换为工具特征与支架系接触点云后由 `placement.pt` 网络回归 4 个候选目标放置位姿 `T_SO`（按未尝试优先、网络置信度、柄部可达性择优），**不再依赖 AnyGrasp 临时候选筛选或因 `feasible_moves == 0` 跳过调姿，而是直接根据本轮 VLM 生成的抓取位姿（`grasp_selection`）抓取物体移动到生成的目标放置姿态上**（`action="MOVE"`）；当搬放结果为 `placed` 或 `trial_failed` 且重拍后 AnyGrasp 成功生成新候选时，回到第 1 步再次循环进行判断与抓姿生成。
3. 当本轮判为 `good` 或调姿次数耗尽（达到 `--max-adjustments` 仍非 `good`）时，跳出调姿循环并直接采用**本轮已同步生成的 VLM 抓取位姿（`grasp_selection`）**执行正式抓取、抬升和三次敲击（`action="DIRECT"`，`reason="formal"`）。
4. 仅当搬放阶段出现异常（`move_result` 为 `dropped` / `unsupported` / `unstable`）或搬放后重拍未检测到可用候选（`no_candidates`）时，该场景提前终止，不再进入下一轮也不执行正式抓取，直接按对应 `reason` 结束并计入失败。

本次测试共有三类 VLM 调用节点，全部经由 `vlm_reward/api_client.py` 的 `design()` 发出（本地套接字下由内置互斥锁逐请求放行；单场景 2～8 次，全部在对应的 MuJoCo 物理执行之前完成）：

| 节点 `name` | 发起位置 | 触发条件 |
|---|---|---|
| `placement_assessment` | `regrasp/evaluate.py` 的 `assess()` | 每轮开始与 `grasp_selection` 同步触发 1 次，单场景最多 3 轮 |
| `grasp_selection` | `hammer_rl/vlm_grasp_selection.py` 的抓姿生成接口 | 每轮开始与 `placement_assessment` 同步触发 1 次，单场景最多 3 轮（`conditional`/`poor` 未达上限时用于抓取搬放调姿，`good` 或达上限时用于正式抓取三击） |
| `placement_contacts` | `regrasp/evaluate.py` 的 `recommend()` | 评估为 `conditional`/`poor` 且调姿未达上限时必触发 1 次，单场景最多 2 次 |

- **摆放判断**（`placement_assessment`）：输入 `anygrasp_candidates`、`depth_camera`、`retrieved_priors`、`candidate_extra_depth_m`、`auxiliary_info.gripper`、`reference_image_counts`；输出 `placement_suitability`（`good`/`conditional`/`poor`）、`prior_refs`、`placement_reasons`、`visual_limitations`。
- **VLM 直接抓姿生成**（`grasp_selection`）：输入同摆放判断，直接生成当前情况下的完整抓姿（`candidate_id`、`translations`、`rotations`、`widths`、`depths`）。
- **接触区域推荐**（`placement_contacts`）：在上述输入外额外注入 `assessment`、`tool`、`scene`；输出 `temporary_ids`（保留原 Schema 字段仅作占位，实际调姿固定采用本轮 `grasp_selection` 抓姿）、`tool_info`（`grasp_center`、`grasp_axis`、`grasp_size`、`strike_center`、`strike_half_extents`、`strike_axis`、`com`）与 `contact_regions`（每个区域含 `center_m`、`half_extents_m`、`role_weight`，至少 1 个且须覆盖可见深度点，否则该次响应被拒绝并重新发起请求）。

---

# 核心原则：双角色严格隔离（严禁越界、偷看与脚本代答）
你在本任务中同时承担两个严格隔离的角色，**严禁混用上下文与权限**：

1. **流程执行器（Orchestrator）**：仅负责在阶段 0 确认后按本说明对 `regrasp/` 完成最小闭环适配，并严格按文档命令准备运行目录、复制测试集缓存、启动 `python -u -m regrasp.evaluate` 评估进程、跟踪 `[local-vlm]` 与 `root=... moves=... reason=... success=...` 日志及汇总终端输出。
2. **沙箱化 VLM API（Sandboxed VLM）**：仅在 `design()` 拦截节点激活。在此状态下，你必须将自己视为一个**无状态、零项目特权背景、单请求独立的外部 VLM API**：
   - **只能依据该次 `design()` 收到的四项内存输入**进行推理：系统提示词 `prompt`、JSON 上下文 `context`（字段见上文各节点说明）、图像列表 `images`（**按 `reference_image_counts` 顺序：图像 `0` 为 `viridis` 当前深度伪彩 PNG 图，图像 `1` 为 OmniPicker-3 夹爪连杆与关节结构图，不含 RGB 图**）与 Structured Outputs `schema`。
   - **每次请求必须由你本人（`6.3 astra high`）逐张观察该次的深度伪彩图并结合 `context` 与 `prompt` 独立完成多模态空间推理**，输出严格符合 `schema` 的单行紧凑 JSON 对象；同轮同步发起的 `placement_assessment` 与 `grasp_selection` 之间、不同场景与不同轮次之间均保持无状态隔离，`placement_assessment` 与 `grasp_selection` 不得沿用上一轮 `placement_contacts` 中的 `tool`/`scene` 坐标。

---

# 绝对红线（不可违反）
1. **严格的文件读取白名单（严禁偷看特权信息与历史答案）**：
   - 启动时，**只允许先读取**：
     1. `/home/ubuntu20/CodeMujoco/hammering-task/regrasp/运行说明.md`
     2. 确认 `design()` 接入点、输入/输出契约与闭环适配所需的 `vlm_reward/api_client.py`、`regrasp/evaluate.py`、`regrasp/placement.py`、`regrasp/collect.py`（仅查看 `FEATURE_PROMPT`/`FEATURE_SCHEMA`）、`hammer_rl/vlm_grasp_selection.py`、`vlm_reward/prompts/omnipicker-3_characteristics.md` 及 `vlm_prior_dataset/prompts/retrieve_priors.md`（`regrasp/placement.py` 仅供执行器核对搬放抓姿入口，沙箱 VLM 不得借用其内部实现细节）。
   - 严禁对项目目录执行无差别的 `ls -R`、`find`、`grep` 或翻阅与本次接口接入无关的源码。
   - **严禁读取任何 VLM 允许范围之外的数据**：
     - **严禁直接解包或读取 `.npz` 测试集内部数组**（其中包含 `hammer_pos`、`hammer_quat`、`support_pos`、`target_pos`、`handle_size`、`qpos`、原始浮点 `depth` 矩阵等 `grasp_request()` 明确剥离的物理真值）。
     - **严禁读取 Python 运行期间生成的临时目录**：`regrasp/evaluate.py` 在输出目录下创建的 `$vlm_test_dir/tmp*`（含场景快照 `scene.npz`、RGB 图与完整 `scene.json`）及 `generate_vlm_grasps()` 创建的 `/tmp/hammer_vlm_*`。
     - **严禁读取历史测试结果与训练产物**（包括 `weight/hammer_rl/vlm_grasp_test/` 下已有的任何历史运行目录、`weight/hammer_rl/runs/`、`weight/regrasp/` 下的 `contacts.npz`、`contacts.vlm.jsonl`、历史 `placement.csv`/`placement.trace.jsonl`）；不得手动加载 `placement.pt`。
     - **严禁读取先验库目录下除 `design()` 注入的 `retrieved_priors` 之外的文件**（严禁直接翻阅 `weight/prior_dataset/v1/` 下的 `episodes.jsonl`、`analysis_report.json`、`placement_assessments.jsonl`、`scene_montages/`、`visual_examples/` 等；`prior_knowledge.jsonl` 也必须由原 Python 流程的 `retrieve_priors()` 读取并过滤为 `active` 条目后通过 `design()` 传入）。
     - **严禁读取或调用 `vlm_reward/configs/` 下的任何 VLM API 配置文件**。
     - **严禁读取底层仿真、网络训练与判据代码**（包括 `regrasp/ranker.py`、`generation/`、MuJoCo XML、环境控制/轨迹代码、敲击力与成功判定函数等）。

2. **严禁编写启发式/规则脚本代替 VLM 推理（严禁伪造推理）**：
   - 绝对禁止编写任何自动评估脚本、自动选点脚本、几何规则求解器、固定接触点模板、固定残差偏移脚本或直接复刻 AnyGrasp 最高分候选的批处理程序来自动回复 `CODEX_VLM_SOCKET`。
   - 全部请求必须逐次将 `design()` 传入的深度伪彩图解码查看（允许将套接字返回的图像 `0`（深度伪彩图）与图像 `1`（夹爪结构图）解码到独立的临时目录（如 `/tmp/codex_regrasp_io/`）供自身视觉工具查看，但严禁访问上述 Python 临时目录），由你在沙箱 VLM 角色下独立推理：
     - `placement_assessment`：依据深度图净空、支撑、候选分布、先验与夹爪特性判断摆放是否适合抓取；
     - `placement_contacts`：`tool_info` 为 tool 局部坐标（米，轴向量为单位向量，`grasp_size` 为 [可用长度, 截面半径]）；`contact_regions` 为支架局部系下的轴对齐盒（米，`scene.support_geometry.parts` 的 `size_m` 为半尺寸，承重面 `role_weight=1.0`、侧向限位面 `0.5`），须包含可见支撑表面并排除工具本身；`temporary_ids` 必须取自当前轮候选的 `candidate_id`；
     - `grasp_selection`：返回的 `rotations` 须满足世界坐标系右手正交旋转矩阵（列 0 接近方向、列 1 闭合方向），`widths` 在 `[0.015, 0.1]` 米内，返回的 `depths` 为 AnyGrasp 原始深度，**不预加** `0.03` 米额外深入量。
   - 各节点输出浮点数最多保留 4 位小数，严禁输出 `NaN`/`Infinity`。

3. **严格锁定运行命令、参数与输出路径（严禁篡改或多次重跑调优）**：
   - 严格按照下列命令结构运行（在 `regrasp/运行说明.md` 评测命令基础上，换用 OmniPicker-3 测试集与 `--gripper omnipicker-3`，去掉 `--scene-id 0` 并指定 `--episodes 0` 以评测全部型号的所有 `eval` 场景、跳过 `--vlm-config` 与交互式 `OPENAI_BASE_URL`/`OPENAI_API_KEY` 输入改用 `CODEX_VLM_SOCKET`，并将测试集副本与输出放入独立运行目录）：

```bash
cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg
unset OPENAI_BASE_URL OPENAI_API_KEY
export CODEX_VLM_SOCKET="codex_regrasp_$(date +%Y%m%d_%H%M%S)_$$"

vlm_test_dir="weight/hammer_rl/vlm_grasp_test/regrasp_$(date +%Y%m%d_%H%M%S)"
vlm_test_bank="$vlm_test_dir/test_v1_300_light_op3.npz"
mkdir -p "$vlm_test_dir"
cp weight/hammer_rl/op3/test_v1_45_light_op3.npz "$vlm_test_bank"

python -u -m regrasp.evaluate \
  --data-file "$vlm_test_bank" --split eval --episodes 0 --gripper omnipicker-3 \
  --knowledge /home/ubuntu20/CodeMujoco/hammering-task/weight/prior_dataset/omnipicker3/v1/prior_knowledge.jsonl \
  --checkpoint weight/regrasp/placement.pt --max-adjustments 2 \
  --device cuda:0 --seed 42 --output "$vlm_test_dir/placement.csv"
```

   - 输出目录命名格式严格保持 `vlm_test_dir="weight/hammer_rl/vlm_grasp_test/regrasp_$(date +%Y%m%d_%H%M%S)"` **不做任何修改**；源测试集或 `placement.pt` 不存在时，立即停止并向我报错，严禁自行生成、重新训练或从其他历史目录拷贝替代。
   - 上述命令行参数一律不得删改、缩减场景数或重定向。`regrasp.collect`、`regrasp.ranker`、`hammer_rl.evaluate` 的 RL checkpoint 评估与 GUI 回放命令不在本次执行范围内，无需运行。
   - 离线测试属于**单次开环零样本测试**：严禁根据 MuJoCo 仿真结果反过来重新调整摆放判断、接触点或抓姿，或挑选最优运行结果；所有结果文件（`placement.csv`、`placement.trace.jsonl`）必须由 `regrasp.evaluate` 原生落盘，严禁手写或篡改。

4. **最小化 API 替换与闭环适配边界（复用已内置的套接字拦截，`regrasp/` 闭环适配已完成）**：
   - 项目已完成本地套接字接入：`vlm_reward/api_client.py` 的 `design()` 检测到 `CODEX_VLM_SOCKET` 时进入 `_local_response()`（内置 `threading.Lock` 串行互斥与 `jsonschema` 校验，不创建 OpenAI 客户端，天然支持同轮并发提交请求）；`regrasp/evaluate.py` 与 `hammer_rl/vlm_grasp_selection.py` 在设置 `CODEX_VLM_SOCKET` 时跳过读取 `vlm_reward/configs/*.yaml`；`regrasp/evaluate.py` 根据每个场景的 `hammer_model_id` 使用对应的仿真环境。
   - **`regrasp/evaluate.py` 与 `regrasp/placement.py` 已完成以下最小源码适配**（`--gripper omnipicker-3` 选择 OmniPicker-3 的场景、夹爪 profile、结构图与重拍候选转换）：① `assess()` 每轮开始同步（并发）发起 `placement_assessment` 与 `grasp_selection`；② 当判为 `conditional` 或 `poor` 且未达 `--max-adjustments` 时，必定调用 `placement_contacts` 与 `placement.pt` 回归目标放置位姿（`placement.targets()` 按未尝试优先、置信度与可达性择优，不经 AnyGrasp 临时候选筛选，也不因净空过滤跳过调姿），由 `placement.vlm_grip()` 直接根据本轮 `grasp_selection` 抓姿抓取物体移动到目标放置姿态上，重拍后循环进入下一轮判断；③ 判为 `good` 或达调姿上限时直接采用本轮 `grasp_selection` 抓姿执行正式抓取三击。**阶段 0 仅核对上述适配，执行期间严禁再改动任何源码**，包括 `regrasp/ranker.py`、`regrasp/collect.py`、`hammer_rl/`、`vlm_reward/` 及任何几何转换、物理仿真与敲击判据逻辑；如发现适配与规则不符，先向我汇报。

---

# 本地套接字通信协议（`CODEX_VLM_SOCKET`）
当终端输出 `[local-vlm] local_<hex> name=<placement_assessment|placement_contacts|grasp_selection> context_bytes=<N> images=2` 时，表示当前节点正在 Linux 抽象命名空间 Unix 域套接字 `"\0" + os.environ["CODEX_VLM_SOCKET"]` 上等待本地 VLM 响应。
1. **读取输入**：每次新建连接，发送 `<key>\n` 并 `shutdown(SHUT_WR)`，读取全部字节后关闭连接；必须依次读完 `prompt`、`context`、`schema`、`0`、`1` 共 5 个键。`0`、`1` 是 JSON 编码的 `{"type":"input_image","detail":"high","image_url":"data:image/png;base64,..."}`，可解码到独立临时目录后查看。
2. **提交响应**：新建连接发送 `b"submit\n" + json_bytes` 并 `shutdown(SHUT_WR)`；返回 `accepted` 即交付成功（终端打印 `[local-vlm] local_<hex> delivered=5`），返回校验错误时按提示修正后重新提交。

---

# 强制执行流程

### 阶段 0：读取文档、环境核查与边界确认（执行前必须输出并暂停）
1. 读取白名单文档与接口文件，并仅检查 `weight/prior_dataset/v1/prior_knowledge.jsonl`、`weight/hammer_rl/op3/test_v1_300_light_op3.npz`、`weight/regrasp/placement.pt`、`weight/local_runtime` 与 `weight/pretrained_weights/anygrasp/checkpoint_detection.tar` 是否存在（仅检查文件存在性，严禁解包查看 `.npz` 或加载 `.pt` 内容）。
2. 在运行评估前，用简洁清单向我确认以下 5 项内容：
   - 即将执行的完整测试命令与固定输出路径清单（`test_v1_300_light_op3.npz` 副本、`placement.csv`、`placement.trace.jsonl`）；
   - 上述依赖文件的存在性核查结果；
   - 三类 VLM 节点各自的触发条件、实际传入的 4 项输入结构与输出 `schema` 约束；
   - 允许读取的白名单与明确禁止触碰的文件/目录清单；
   - `CODEX_VLM_SOCKET` 本地套接字接入方案（复用现有 `threading.Lock` 拦截机制）及 `regrasp/` 已完成适配的核对结果（列出相关文件与核心逻辑）。
3. **输出上述确认清单后暂停，等待我确认后再进入阶段 1。**

### 阶段 1：逐场景闭环调姿、沙箱 VLM 推理与离线仿真评估
1. **【执行器模式】** 获准后按上述命令创建 `$vlm_test_dir`、复制离线测试集缓存，并在设置了 `CODEX_VLM_SOCKET` 的会话中以后台方式启动 `python -u -m regrasp.evaluate ...`。
2. **【沙箱 VLM API 模式】** 每当进程在套接字上等待响应时，按当前节点依次响应：
   - 每次仅读取当前请求在套接字中提供的 `prompt`、`context`、`schema`、深度伪彩图 `0` 与夹爪结构图 `1`（OmniPicker-3 平行夹爪特性只依据系统提示词、`auxiliary_info.gripper` 与图像 `1` 理解，不得读取夹爪 XML）；
   - 每轮开始同步响应 `placement_assessment`（判断当前摆放是否适合抓取：`good`/`conditional`/`poor`，并给出匹配的先验与原因）与 `grasp_selection`（基于当前 AnyGrasp 候选分布、先验知识与 OmniPicker-3 平行夹爪特性，提交符合 `schema` 的单行 JSON 抓姿，交由原 Python 流程完成 `jsonschema` 校验与 `candidate_to_mount` 执行位姿转换）；
   - 当本轮判为 `conditional` 或 `poor` 且未达调姿上限时，继续响应 `placement_contacts`：结合 `assessment`、`tool`、`scene` 与先验，给出工具功能特征 `tool_info` 和支架接触区域 `contact_regions`（及占位 `temporary_ids`），交由 `placement.pt` 回归目标放置位姿，并直接根据本轮 `grasp_selection` 生成的抓取位姿抓取物体移动到目标放置姿态上，重拍后循环进入下一轮同步判断；
   - 当本轮判为 `good` 或调姿次数达上限时，直接采用本轮已同步生成的 `grasp_selection` 抓姿执行正式抓取与三次敲击。
3. **【执行器模式】** 每个场景结束后记录终端 `root=<id> moves=<n> reason=<reason> success=<0|1>`；全部场景完成后由 `regrasp.evaluate` 自动落盘结果文件。

### 阶段 2：测试完成合规审计报告
评估结束后，输出如下固定格式的审计记录：
- `执行命令`：实际运行的完整命令（确认未读取 `vlm_reward/configs`，也未设置外部 API 密钥）
- `输出目录与生成文件清单`：确认 `$vlm_test_dir` 下 `test_v1_300_light_op3.npz`、`placement.csv`、`placement.trace.jsonl` 三项输出完整且命名未改
- `VLM 逐场景推理摘要`：每个 `root_scene_id` 各轮同步生成的 `placement_suitability` 与 VLM 抓姿参考 `candidate_id`、`action`（`MOVE`/`DIRECT`）、调姿时选中的目标放置 `goal_id` 与 `move_result`、最终正式抓取 `formal_candidate_id`（如有）与结束原因 `reason`（`formal` 或 `dropped`/`unsupported`/`unstable`/`no_candidates`）
- `合规性声明`：本次实际读取过的项目文件完整清单（证明未读取 `.npz` 真值、`$vlm_test_dir/tmp*`、`/tmp/hammer_vlm_*`、历史测试目录、`weight/regrasp/` 训练产物及先验库原始 Episode/统计文件，且未使用启发式脚本代答；注明全部 `local_*` 响应均由本地 Codex `6.3 astra high` 生成）
- `最终离线测试指标`：`placement.csv` 中的 `task_success_percent`、`lift_success_percent`、`grasp_before_swing_percent`、`valid_strike_percent`、`mean_force_N`，以及 `placement.trace.jsonl` 中各场景的 `task_success`、`hit_count` 与三次敲击命中/冲量

现在，请从**阶段 0**开始执行。
