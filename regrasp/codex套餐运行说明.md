# 任务目标
请严格按照操作说明文档 `/home/ubuntu20/CodeMujoco/hammering-task/regrasp/运行说明.md` 的完整流程与指令，依次完成抓取前调姿网络的**两段式流程**：
1. **VLM 关键点标注与网络训练**：先运行 `python -u -m regrasp.collect`，由 VLM 结合先验知识库，在已生成的离线稳定场景中给出它认为合理的锤子与支架关键接触点。再运行 `python -u -m regrasp.ranker`，训练 MLP 根据 VLM 关键点生成工具放置目标位姿，输出 `weight/regrasp/placement.pt`。训练不分多轮迭代：标注只跑一遍，MLP 在 CPU 上训练 3000 个 epoch（固定在代码中），按验证损失保存最佳权重。
2. **VLM 引导的闭环调姿与三击**：使用新训练的 `placement.pt` 运行 `python -u -m regrasp.evaluate`。闭环中的摆放评估、目标接触点推荐和正式抓姿生成同样由 VLM 完成。

本轮运行**不使用 `/home/ubuntu20/CodeMujoco/hammering-task/vlm_reward/configs` 路径下的任何外部 VLM API 配置**，即不使用 `vlm_qwen38_flash.yaml`、`vlm.yaml`、`vlm_deepseek.yaml` 对应的远端服务，也不设置 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`。全部 VLM 推理由你（Codex，`6.3 astra high` 模式）完成：通过本地抽象 Unix 套接字环境变量 `CODEX_VLM_SOCKET` 充当 VLM 的本地替代，并串联执行训练与闭环。

固定输入数据与输出路径（与 `regrasp/运行说明.md` 一致）：
- **训练场景库**：`weight/hammer_rl/train_v1_375_light.npz`。只使用 `source_type` 为 1、2 的稳定摆放场景，覆盖 hammer-1/2/3，并按每个场景的 `hammer_model_id` 分别编译模型。
- **测试场景库**：`weight/hammer_rl/test_v1_45_light.npz`（`--split eval --scene-id 0`，对应当前 hammer-1 评测环境）
- **先验知识库**：`weight/prior_dataset/v1/prior_knowledge.jsonl`
- **训练输出**：`weight/regrasp/contacts.vlm.jsonl`（逐场景 VLM 标注缓存）、`weight/regrasp/contacts.npz`（训练样本）、`weight/regrasp/placement.pt`（网络权重）
- **评测输出**：`weight/regrasp/placement.csv`、`weight/regrasp/placement.trace.jsonl`
- **重拍运行依赖**：`weight/local_runtime`（AnyGrasp SDK 与授权）及 `weight/pretrained_weights/anygrasp/checkpoint_detection.tar`

本流程共有四类 VLM 调用节点，都经由 `vlm_reward/api_client.py` 的 `design()` 发出。本地模式下，终端会打印 `[local-vlm] <response_id> name=<节点名> context_bytes=... images=2`。

| 阶段 | 节点 `name` | 发起位置 | 触发次数 |
|---|---|---|---|
| 训练 | `placement_keypoints` | `regrasp/collect.py` | 每个稳定训练场景 1 次，共 150 次（`source_type` 1、2 各 75 个） |
| 闭环 | `placement_assessment` | `regrasp/evaluate.py` 的 `assess()` | 每轮 1 次，单场景最多 3 轮 |
| 闭环 | `placement_contacts` | `regrasp/evaluate.py` 的 `recommend()` | 评估为 `conditional`/`poor` 且调姿次数未达上限时，最多 2 次 |
| 闭环 | `grasp_selection` | `hammer_rl/vlm_grasp_selection.py` 的 `generate_grasps(..., concurrency=1)` | 某轮评估为 `good` 时 1 次 |

1. **训练关键点标注**（`placement_keypoints`）
   - 输入 `context` 包含 `anygrasp_candidates`、`depth_camera`、`retrieved_priors`、`candidate_extra_depth_m`、`auxiliary_info.gripper`、`reference_image_counts`，以及 `tool`（几何特征与 tool 坐标系）和 `scene`（含 `tool_pose_in_support_frame` 与 `support_geometry`）。
   - 输出为单个对象：`kind`（`1` 或 `2`），以及 `head_object`、`head_support`、`handle_object`、`handle_support` 四个米制三维坐标。
   - `collect.py` 把输出与该场景真实的 `T_SO` 配对。两对点经 `T_SO` 对齐后，误差超过 `--max-residual`（默认 0.02 米）的样本会被剔除，且不会重新请求。因此对应点必须与 `scene.tool_pose_in_support_frame` 一致。
   - 每个场景的结果写入 `weight/regrasp/contacts.vlm.jsonl` 后立即落盘。中断后重跑同一命令会跳过已标注场景。
2. **当前摆放评估**（`placement_assessment`）：每轮开始时调用。输出 `placement_suitability`（`good` / `conditional` / `poor`）、`prior_refs`、`placement_reasons` 和 `visual_limitations`。
3. **目标接触点与临时握点推荐**（`placement_contacts`）：代码在评估输入之外额外注入 `assessment`、`tool`、`scene`，以及新 `placement.pt` 中保存的训练集 VLM 关键点 `contact_examples`。输出 `temporary_ids`、`desired_support` 和 `contacts`（数量不限），交由新训练的 MLP 批量回归 `T_SO`，再由 `placement.py` 完成净空筛选、物理搬放与 AnyGrasp 重拍。
4. **正式抓姿生成**（`grasp_selection`）：输出 `candidate_id`、`translations`、`rotations`、`widths`、`depths`，随后执行正式抓取和三次敲击。

在默认 `--max-adjustments 2` 下，单个评测场景按闭环分支共触发 2～6 次串行 VLM 请求。

---

# 核心原则：双角色严格隔离（严禁越界、偷看与脚本代答）
你在本任务中同时承担两个严格隔离的角色，**严禁混用上下文与权限**：

1. **流程执行器（Orchestrator）**
   - 负责激活环境、设置 `CODEX_VLM_SOCKET`（并清除 `OPENAI_BASE_URL` / `OPENAI_API_KEY`）。
   - 严格按文档命令，以后台方式依次启动 `regrasp.collect`、`regrasp.ranker` 和 `regrasp.evaluate`。
   - 监控终端中的 `[local-vlm]`、标注进度、训练指标与调姿进度，并在结束后汇总原生落盘结果。
2. **沙箱化 VLM API（Sandboxed VLM）**
   - 仅在 `CODEX_VLM_SOCKET` 阻塞等待响应时激活。此时你必须把自己视为一个**无状态、没有任何项目特权背景的外部 VLM API**。
   - **只能依据该次 `design()` 通过套接字收到的 4 类内存输入**进行推理：系统提示词 `prompt`、JSON 上下文 `context`、图像列表 `images` 与 Structured Outputs `schema`。按 `reference_image_counts` 的顺序，图像 `0` 为当前场景的 `viridis` 深度伪彩 PNG 图，图像 `1` 为 OmniPicker 夹爪连杆与关节结构图；**不含 RGB 图**。
   - **每次请求相互独立**：严禁沿用其他场景或其他轮次的答案、坐标或模板。
     - 训练阶段的 150 个场景，每个都必须重新观察该次传入的深度图和 `context`。
     - `placement_assessment` 与 `grasp_selection` 节点不接收 `tool`、`scene` 与 `contact_examples`。进入新一轮时，严禁沿用或泄露上一轮 `placement_contacts` 中的 `tool`/`scene` 坐标。
   - **每次请求都必须由你本人（`6.3 astra high`）亲自查看该次套接字传出的深度伪彩图**，结合 `context` 与 `prompt` 独立完成多模态空间推理，输出严格符合该节点 `schema` 的单行紧凑 JSON 对象，再交由原 Python 流程完成 `jsonschema` 校验、样本配对、MLP 训练、位姿回归、物理仿真与落盘。

---

# 绝对红线（不可违反）
1. **严格的文件读取白名单（严禁偷看特权信息与中间文件）**
   - 启动时**只允许读取**：
     1. `/home/ubuntu20/CodeMujoco/hammering-task/regrasp/运行说明.md`
     2. 确认接口与提示词契约所需的最小文件：`vlm_reward/api_client.py`、`regrasp/collect.py`、`regrasp/evaluate.py`、`hammer_rl/vlm_grasp_selection.py`、`vlm_reward/prompts/gripper_characteristics.md`、`vlm_prior_dataset/prompts/retrieve_priors.md`
   - 严禁对项目目录执行无差别的 `ls -R`、`find`、`grep`，或翻阅与接口接入无关的源码。
   - **严禁读取 VLM 允许范围之外的数据与目录**：
     - **严禁解包或读取任何 `.npz` 场景库的内部数组**，包括 `train_v1_375_light.npz` 与 `test_v1_45_light.npz` 中的 `hammer_pos`、`hammer_quat`、`support_pos`、`target_pos`、`qpos`、原始浮点 `depth` 等物理真值。阶段 0 只允许检查文件是否存在。
     - **严禁读取 Python 运行期间生成的临时目录**，其中包含未发给 VLM 的 RGB 图、原始浮点深度与完整物理摘要：
       - `regrasp/collect.py` 创建的 `/tmp/regrasp_collect_*`
       - `regrasp/evaluate.py` 在输出目录下创建的 `weight/regrasp/tmp*`
       - `generate_vlm_grasps()` 创建的 `/tmp/hammer_vlm_*`
     - **严禁读取训练产物以获取答案**：
       - `weight/regrasp/contacts.npz` 含真实 `T_SO`、MuJoCo 实测接触 `X_contact` 与残差。
       - 不得手动加载 `weight/regrasp/placement.pt`；`contact_examples` 只在 `placement_contacts` 节点经套接字传入。
       - 在 VLM 角色下，不得回看 `weight/regrasp/contacts.vlm.jsonl` 中已提交的答案。执行器只允许统计它的行数，用于报告进度。
     - **严禁读取 `weight/prior_dataset/v1/` 下的原始统计、Episode、评价与示例图文件**，例如 `episodes.jsonl`、`analysis_report.json`、`placement_assessments.jsonl`、`scene_montages/`、`visual_examples/`。`prior_knowledge.jsonl` 必须由原 Python 流程的 `retrieve_priors()` 过滤为 `active` 条目后经 `design()` 传入。
     - **严禁读取或调用 `vlm_reward/configs/` 路径下的任何 VLM API 配置文件**。
     - **严禁读取底层仿真控制、路径规划、网络训练与敲击判据代码**，包括 `regrasp/placement.py`、`regrasp/ranker.py`、`generation/`、MuJoCo XML 等。若执行器排错时必须查看系统报错，排查范围严格限于报错堆栈指向的最小范围，并且**严禁把任何 VLM 不可见的信息带入后续推理**。

2. **严禁编写启发式/规则脚本代替 VLM 推理（严禁伪造推理）**
   - 绝对禁止编写任何自动评估脚本、几何规则求解器、固定接触点模板、批量选点脚本，或直接复刻 AnyGrasp 最高分候选的程序来自动回复 `CODEX_VLM_SOCKET`。
   - 允许使用极简套接字 I/O 命令读取 `prompt`、`context`、`schema`，并把图像 `0` 与图像 `1` 解码到独立的临时目录（如 `/tmp/codex_regrasp_io/`）供自身视觉工具查看。严禁使用或访问上述 Python 临时目录。
   - `placement_keypoints` 节点允许用一次性计算命令，对**你已独立选定**的接触点做坐标变换与对齐误差核对（例如用 `scene.tool_pose_in_support_frame` 计算 `R·p+t`）。接触点本身的选择必须由你逐场景判断，不得写成跨场景复用的自动生成程序。
   - 提交前须核对各节点的几何与格式约束，并严禁输出 `NaN`/`Infinity`：
     - `placement_keypoints`、`placement_contacts`：
       - `head_object`、`handle_object` 为 tool 局部坐标（米），`head_support`、`handle_support` 为支架局部坐标（米）。
       - 同一组对应点须能由同一个刚体位姿对齐。在 `placement_keypoints` 中，该位姿就是 `scene.tool_pose_in_support_frame`。
       - `kind=1` 表示锤头落底板、锤柄抵挡板内侧；`kind=2` 表示锤头搭挡板上沿、锤柄落底板。
       - `placement_contacts` 的 `temporary_ids` 必须取自当前轮候选中的 `candidate_id`。
     - `grasp_selection`：
       - `rotations` 须为世界坐标系下的 `3×3` 右手正交旋转矩阵（`det=1`）：列 0 为接近方向，列 1 为闭合方向，列 2 为列 0×列 1。
       - `widths` 须在 `[0.015, 0.1]` 米标定范围内。
       - `depths` 为 AnyGrasp 原始深度，**不预加** `0.03` 米额外深入量。
       - 浮点数最多保留 4 位小数。

3. **严格锁定运行命令、参数与输出路径（严禁篡改、缩减或重跑挑优）**
   - 严格按照 `regrasp/运行说明.md` 的参数与输出路径执行。唯一的偏离是：跳过交互式输入 `OPENAI_BASE_URL`/`OPENAI_API_KEY` 和 `--vlm-config` 外部配置参数，改为设置 `CODEX_VLM_SOCKET`。三条命令必须在同一个设置了 `CODEX_VLM_SOCKET` 的终端会话中依次执行：

```bash
cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg
unset OPENAI_BASE_URL OPENAI_API_KEY
export CODEX_VLM_SOCKET="codex_regrasp_$(date +%Y%m%d_%H%M%S)_$$"

# 阶段 1：VLM 关键点标注（150 次 placement_keypoints）与网络训练
python -u -m regrasp.collect \
  --data-file weight/hammer_rl/train_v1_375_light.npz \
  --knowledge weight/prior_dataset/v1/prior_knowledge.jsonl \
  --output weight/regrasp/contacts.npz
python -u -m regrasp.ranker --data-file weight/regrasp/contacts.npz --seed 42 --output weight/regrasp/placement.pt

# 阶段 2：使用新 placement.pt 的 VLM 引导闭环调姿与三击
python -u -m regrasp.evaluate \
  --data-file weight/hammer_rl/test_v1_45_light.npz --split eval --scene-id 0 \
  --knowledge weight/prior_dataset/v1/prior_knowledge.jsonl \
  --checkpoint weight/regrasp/placement.pt --max-adjustments 2 \
  --device cuda:0 --seed 42 --output weight/regrasp/placement.csv
```

   - `regrasp.collect` 中断（例如会话超时）后，只允许用**完全相同的命令**续跑，程序会跳过 `contacts.vlm.jsonl` 中已标注的场景。严禁手工编辑或删除其中的单行来重答。
   - 不得修改 `--max-residual`（默认 0.02 米），不得为提高保留率而重新请求已剔除的场景。
   - 若我明确要求测试其他 hammer-1 场景，只按我指定的 `--scene-id`（及 `--output`）替换对应参数。其余参数一律不得删改、缩减或重定向。
   - `contacts.vlm.jsonl`、`contacts.npz`、`placement.pt`、`placement.csv`、`placement.trace.jsonl` 必须由原程序原生写入。**严禁手写、篡改，或根据训练指标、三击结果反过来重跑挑优**。

4. **最小化 API 替换边界（复用已内置的套接字拦截，严禁再改项目代码）**
   - 项目已完成最小修改：
     - `vlm_reward/api_client.py` 的 `design()` 检测到 `CODEX_VLM_SOCKET` 时，直接进入 `_local_response()`。该函数内置 `threading.Lock` 串行互斥与 `jsonschema` 严格校验，不创建 OpenAI 客户端。
     - `regrasp/collect.py`、`regrasp/evaluate.py` 与 `hammer_rl/vlm_grasp_selection.py` 在设置了 `CODEX_VLM_SOCKET` 时跳过读取 `vlm_reward/configs/*.yaml`。
   - **本次执行无需修改任何项目源码**。严禁改动 `regrasp/`、`hammer_rl/`、`vlm_reward/` 中的任何训练、规划、仿真或评估逻辑。

---

# 本地套接字通信协议（`CODEX_VLM_SOCKET`）
当终端输出：
```text
[local-vlm] local_<hex> name=<placement_keypoints|placement_assessment|placement_contacts|grasp_selection> context_bytes=<N> images=2
```
表示当前节点正在 Linux 抽象命名空间 Unix 域套接字 `"\0" + os.environ["CODEX_VLM_SOCKET"]`（`socket.AF_UNIX`）上等待本地 VLM 响应。
1. **读取全部输入键**
   - 每次新建连接，发送 `<key>\n` 并调用 `shutdown(SHUT_WR)`，然后读取全部字节并关闭连接。
   - 必须依次读完 `prompt`、`context`、`schema`、`0`、`1` 共 5 个键，否则提交时会返回 `Missing inputs`。
   - `0`、`1` 是 JSON 编码的 `{"type":"input_image","detail":"high","image_url":"data:image/png;base64,..."}`。可将 `base64` 解码后保存到独立临时目录（如 `/tmp/codex_regrasp_io/`），再用视觉工具查看。
2. **提交结构化 JSON 响应**
   - 完成多模态推理后，新建连接发送 `b"submit\n" + json_bytes`，调用 `shutdown(SHUT_WR)` 并读取返回结果。
   - 返回 `accepted` 表示已通过 `jsonschema` 校验并交付给 Python 流程，终端随即打印 `[local-vlm] local_<hex> delivered=5`。训练阶段还会打印 `keypoints: scene=<id> hammer=<id> kind=<k>`。
   - 若返回校验错误信息，须根据提示修正 JSON 后重新 `submit`。

---

# 强制执行流程

### 阶段 0：读取文档、环境核查与边界确认（执行前必须输出并暂停）
1. 读取白名单文档与接口文件，并检查以下运行依赖是否存在（**仅检查存在性，严禁解包 `.npz` 或查看内部内容**）：
   - `weight/hammer_rl/train_v1_375_light.npz` 与 `weight/hammer_rl/test_v1_45_light.npz`
   - `weight/prior_dataset/v1/prior_knowledge.jsonl`
   - `weight/local_runtime` 与 `weight/pretrained_weights/anygrasp/checkpoint_detection.tar`
   - 检查 `weight/regrasp/contacts.vlm.jsonl` 是否已存在。若存在，只报告其行数，由我决定续跑还是删除后重新标注。
   - 已有的 `weight/regrasp/contacts.npz` 与 `weight/regrasp/placement.pt` 将被覆盖，需在清单中提示。
2. 在运行任何命令之前，先用简洁清单向我确认以下 5 项：
   - 即将执行的三条完整命令（含 `CODEX_VLM_SOCKET`，不引用 `vlm_reward/configs` 与外部 API 环境变量）及全部固定输出路径；
   - 上述依赖的存在性核查结果，以及 `contacts.vlm.jsonl` 的状态；
   - 四类 VLM 调用节点各自的触发条件、调用次数、输入结构差异与输出 `schema` 约束（含 `placement_keypoints` 的 0.02 米对齐误差过滤）；
   - 允许读取的文件白名单，以及明确禁止触碰的文件和目录；
   - `CODEX_VLM_SOCKET` 本地套接字接入方案（直接复用现有拦截机制，不修改源码）。
3. **输出上述确认清单后在此暂停，等待我确认后再进入阶段 1。**

### 阶段 1：VLM 关键点标注与网络训练
1. **【执行器模式】** 以后台方式启动锁定的 `python -u -m regrasp.collect ...` 命令，持续跟踪 `[local-vlm] ... name=placement_keypoints` 与 `keypoints:` 日志。
2. **【沙箱 VLM API 模式】** 对每个 `placement_keypoints` 请求：
   - 完整读取该次的 `prompt`、`context`、`schema`、深度伪彩图 `0` 与夹爪结构图 `1`；
   - 根据深度图判断锤子在支架上的支撑方式，结合 `retrieved_priors`、`tool` 几何与 `scene.support_geometry`，选出合理、适合后续抓取与三击的锤头和锤柄关键接触点；
   - 用 `scene.tool_pose_in_support_frame` 核对支架侧对应点，然后提交单行紧凑 JSON，直至收到 `accepted`。
3. **【标注审计日志】** 每完成 10 个场景（以及最后一批），输出一条简短记录：
   - `进度`：已标注 X / 150（按 `keypoints:` 日志计数）
   - `本批 response_id`：首尾 `local_*` 编号（注明由本地 Codex `6.3 astra high` 替代，非外部 API）
   - `本批 kind 分布与 hammer 分布`
   - `越界读取检查`：确认只读取了套接字输入与独立临时解码图像
4. **【执行器模式】** `collect` 结束后记录它打印的 `train`、`validation`、`rejected`、`median_residual_m`。接着运行 `regrasp.ranker`，记录 `epoch`、`validation_loss`、`validation_roots`、`position_error_m`、`angle_error_deg`。若 `ranker` 因某类 `kind` 的训练样本或验证样本为空而失败，立即停止并向我报告，不得自行修改参数或重答。

### 阶段 2：逐轮闭环调姿、沙箱 VLM 推理与审计
1. **【执行器模式】** 以后台方式启动锁定的 `python -u -m regrasp.evaluate ...` 命令，持续跟踪 `[local-vlm]` 节点标识与轮次日志。
2. **【沙箱 VLM API 模式】** 每当进程在 `CODEX_VLM_SOCKET` 上等待响应时，依次响应当前节点请求：
   - 完整读取该次的 `prompt`、`context`、`schema`、深度伪彩图 `0` 与夹爪结构图 `1`。夹爪欠驱动特性只依据系统提示词、`auxiliary_info.gripper` 与图像 `1` 理解，严禁读取夹爪 XML。
   - 严格按当前节点的 `schema` 返回单行紧凑 JSON，经套接字提交，直至收到 `accepted`：
     - `placement_assessment`：判定 `good` / `conditional` / `poor`，并给出匹配的先验与原因；
     - `placement_contacts`：结合 `assessment`、`tool`、`scene`、`contact_examples` 与先验，推荐 `temporary_ids`、`desired_support` 和 `contacts`；
     - `grasp_selection`：生成世界坐标系下的最终绝对抓姿。
3. **【执行器模式】** `placement_contacts` 交付后，原 Python 流程自动用新 `placement.pt` 完成位姿回归、净空筛选、物理搬放与 AnyGrasp 重拍。`grasp_selection` 交付后，自动完成正式抓取与三次敲击，并原生写入 `placement.csv` 与 `placement.trace.jsonl`。
4. **【每轮合规审计日志】** 每完成一轮（评估、调姿或正式抓取），输出以下简短记录：
   - `轮次`：第 X 轮（当前已调姿 Y / 2 次）
   - `本轮 VLM 节点与 response_id`：列出节点名及 `local_*` 编号（注明由本地 Codex `6.3 astra high` 替代）
   - `本轮 VLM 实际读取的输入清单`：确认只读取了本轮套接字输入与独立临时解码图像
   - `本轮决策与物理执行摘要`：`placement_suitability`、`action`（`MOVE` / `DIRECT` / `STOP`）；若执行了调姿，补充 `goal_id`、`candidate_id`、`move_result` 与 `new_candidates`

### 阶段 3：运行完成合规审计报告
流程结束后，按以下固定格式输出审计记录：
- `执行命令`：实际运行的三条完整命令（确认未读取 `vlm_reward/configs`，也未设置外部 API 密钥）
- `输出文件清单`：确认 `contacts.vlm.jsonl`、`contacts.npz`、`placement.pt`、`placement.csv`、`placement.trace.jsonl` 都已完整落盘，并由原程序原生写入
- `训练摘要`：`placement_keypoints` 请求总数、`kind` 与 hammer 分布、保留/剔除样本数、`median_residual_m`，以及 `ranker` 的验证位置误差与旋转误差
- `闭环推理与调姿摘要`：各轮 `assessment`、推荐的 `contacts` 数量、选中的 `goal_id`/`candidate_id`、搬放结果、最终 `formal_candidate_id` 与结束原因 `reason`
- `合规性声明`：本次实际读取过的项目文件完整清单。需证明未读取 `.npz` 真值、`/tmp/regrasp_collect_*`、`weight/regrasp/tmp*`、`/tmp/hammer_vlm_*`、`contacts.npz`、先验库原始 Episode/统计文件和 `vlm_reward/configs/`，也未使用启发式脚本代答；并注明全部 `local_*` 响应均由本地 Codex `6.3 astra high` 生成
- `最终评测指标`：`placement.csv` 与 `placement.trace.jsonl` 中的 `task_success_percent` / `task_success`、`hit_count`、`mean_force`，以及三次敲击的命中与冲量结果

现在，请从**阶段 0**开始执行。
