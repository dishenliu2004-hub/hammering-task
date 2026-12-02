# 离线工具抓取先验知识库

本模块只构建、提取和检索离线知识。采集是训练完成后的策略重放，不恢复 PPO 历史轨迹。
不接入在线 RL 推理或 VLM 奖励流程，不增加依赖、数据库或新的 API 客户端。

## 模块与数据流

```text
checkpoint + run_config.json + reset bank + Tool Profile
    → collect.py → adapters/hammer.py → episodes.jsonl + 代表性图像
    → features.py → 分组、归一化与 Python 统计
    → extract.py → 现有 vlm_reward.api_client.design
    → prior_knowledge.jsonl → retrieve.py → 历史先验 Top-K
```

| 文件 | 用途 |
|---|---|
| `collect.py` | 独立采集 CLI，默认 `split=train`、`selection=all` |
| `adapters/hammer.py` | 复用现有环境、Actor、候选批处理和关键帧回放 |
| `features.py` | 工具无关的特征、分组、样本统计和检索摘要 |
| `extract.py` | 有限批次和图片的 VLM 请求，追加知识与更新索引摘要 |
| `schema.py` | Episode、Prior 数据契约及 Structured Outputs Schema |
| `retrieve.py` | 无向量数据库的特征相似度检索接口与 CLI |
| `profiles/` | 当前工具映射和新工具模板 |
| `configs/prior.yaml` | 模型、Prompt、批次及图像数量配置 |
| `prompts/` | 提取约束和后续 Planner 阅读检索结果的说明 |

## Tool Profile 与坐标

`profiles/hammer.json` 映射当前模型名称、bank 字段、夹爪参考和支撑面语义。
`profiles/tool_profile.template.json` 是新工具的映射模板，不是检索查询文件。

Profile 必须定义工具实例与类别、任务族、可抓取区域和功能端、工具坐标系、bank 与模型字段、
支撑坐标系和参考法向、归一化参考尺寸、夹爪接近轴及闭合轴。
工具坐标系的 +X 从功能端沿可抓取区域指向自由端，+Z 为任务载荷方向，+Y=+Z×+X。
`origin_body_local_m` 和两个局部轴给出模型刚体坐标到语义工具坐标的映射，轴应正交。

当前适配器从胶囊体模型及 bank 的半径、半长得到含端帽的完整可抓取段；
归一化深度参考为该区域直径。功能端位置、质量、惯量张量和支撑几何读取现有 MuJoCo 模型。
夹爪最大开度为现有 home 开爪构型的指尖距离，闭合轴复用
`mapping.omnipicker_adapter.home_gripper_reference()` 的实际指尖几何。
支撑法向指水平顶面的参考法向，不表示实际测得的接触法向；完整 L 形支撑几何一并保留。

所有输出位姿四元数均为 **xyzw**；仿真和 bank 中的 wxyz 在适配器出口转换。
位姿使用米，旋转残差使用弧度，力使用牛顿，质量使用千克，惯量使用 kg·m²。
`seed_pos`、`final_pos`、`pregrasp_pos` 是世界坐标的夹爪安装点，`*_pose_tool` 是工具坐标位姿。
工具世界位姿是语义工具坐标系的位姿。

## Episode 与先验结构

`episodes.jsonl` 每行一个完整 Episode：

- `source`：checkpoint、bank 路径、划分、训练阶段、奖励配方引用及采集批次。
- `scene`：场景 ID、工具与支撑世界位姿、工具相对支撑的位姿、支撑几何、相机参数。
- `tool`：通用工具属性、模型几何、惯量、可抓取段和 Profile 快照。
- `grasp`：全局 `candidate_id`、场景内 `candidate_index`、原始 AnyGrasp 数据、seed、
  Actor 原始动作、最终安装位姿、预抓位姿、规划 TCP 中心及工具坐标下的接近和闭合轴。
- `outcome`：独立保留 capture、lift_success、grasp_before_swing、hold_fraction、wrap、
  stability、漂移、drop、hit_progress、三次 strike_force_n 和 task_success。
- `episode_metrics`：现有环境原始指标全集，不改变其判据。
- `features`：无量纲和原单位特征；`visual_evidence`：代表性图像及场景上下文的相对路径。

原始 `anygrasp_depth_m`、转换时的 `candidate_extra_depth_m=0.03`、
`delta_translation_local_m[2]` 分开保存。`depth_adjustment_m` 只等于最后一项。
最终位姿严格调用 `generation.actions.refine_pose()`；残差仍在 seed 安装坐标系中。
规划 TCP 中心使用原缓存候选转换隐含的 TCP 偏移随最终安装位姿变换，不重新进行夹爪标定。
`grasp_region_s` 是该规划中心沿可抓取段的投影并截断到 [0,1]，
`features.grasp_region_s_unclipped` 保留区间外投影。规划位置和闭合轴均不冒充实际接触位置或接触轴。

`prior_knowledge.jsonl` 每行一条先验。VLM 每批只输出 0–3 条最有价值、彼此不同的知识，
合并同批次内的重复规律；没有可提炼规律时输出空数组。精简后的 VLM 字段为：

| 字段 | 内容 |
|---|---|
| `knowledge_level` | 知识层级 |
| `observed_pattern` | 一句话观察，不超过 80 字 |
| `grasp_strategy` | 一句话操作原则及改善目标，不超过 120 字，类型为字符串 |
| `applicability` | 工具特征、场景及适用条件，最多 3 项 |
| `limitations` | 关键例外、证据限制及迁移边界，最多 2 项 |
| `supporting_episode_ids` | 该规律的支持案例 ID |
| `counterexample_episode_ids` | 该规律的反例 ID |

正文默认使用中文，不展开物理机制、迁移论述和固定五项策略，不复述案例编号或统计清单；
证据 ID 保留完整。Python 从支持案例写入 `task_family`，计算逐条统计、证据工具和检索特征，
并写入验证与迁移状态及生成信息。
新先验及知识清单使用版本 `2.0`，Episode 和采集清单仍为 `1.0`；历史先验保持原样，
检索器可以读取新旧格式及混合记录。当前仅合并批内重复，不做跨批次去重。
`stable_grasp_rate` 直接采用现有 `grasp_before_swing`，不定义新的稳定阈值。

层级为 `tool_instance`、`tool_family`、`shared_geometry`。
验证状态按支持案例覆盖范围取 `single_tool_only`、`within_tool_supported` 或 `cross_tool_candidate`。
单工具数据的 family/shared_geometry 知识一律 `transfer_status=hypothesis`。
本模块不执行独立的跨工具验证，因此不会产生 `cross_tool_validated` 或 `transfer_status=validated`。

同一输出目录再次采集时，用新的采集批次 ID 追加 Episode 和图像，不覆盖历史经验。
再次提取时，在所选场景内，以 `knowledge_manifest.json` 中尚未分析的 Episode 为新数据，
加入同组历史代表案例作对照，追加先验；历史对照最多占半个批次，覆盖不同工具和结果类别。
`manifest.json` 汇总采集历史，`knowledge_manifest.json` 汇总知识来源和覆盖范围。
生成的数据放在 `weight/hammer_rl/vlm_prior_dataset/<run_id>/`，不放入本代码目录。

## 运行命令

从项目根目录，在现有 `hammer` 环境中运行。使用当前实际存在的 bank 和 checkpoint：

```bash
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg

python -m vlm_prior_dataset.collect \
  --data-file weight/hammer_rl/reset_bank_v1_256.npz \
  --checkpoint weight/hammer_rl/runs/teacher/teacher_01_human/model_best.pt \
  --split train --selection all --episodes 0 --num-envs 256 --device cuda:0 \
  --output-dir data/prior_dataset/test_001
```

采集沿用 checkpoint 旁 `run_config.json` 中的实际训练阶段、增重和奖励配方；
物理参数采用现有评估流程的名义设置，不加视觉噪声。
每个候选均由 Actor 输出动作，执行完整抓取、抬升、搬运、三次挥击、恢复和卸载。
每个存在的结果类别复用 `save_feedback()` 选择进展最低和最高案例，
保存 closure_end、lift_end、swing_start、swing_end 四阶段图像；
复用 `export_scene_context()` 保存初始 RGB、米单位深度和物理上下文。
不存在的结果类别不生成案例。

配置API KEY

```bash
cd /home/ubuntu20/CodeMujoco/hammering-task
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg
```

```bash
{
  read -r -p '请输入 VLM API 基地址：' OPENAI_BASE_URL
  read -r -s -p '请输入 VLM API Key：' OPENAI_API_KEY
  printf '\n'
  export OPENAI_BASE_URL OPENAI_API_KEY
}
```

```bash
python -m vlm_prior_dataset.extract \
  --input-dir data/prior_dataset/test_001 \
  --config vlm_prior_dataset/configs/prior.yaml
```

使用与现有 `vlm_reward` 相同的 OpenAI 环境变量及模型服务配置。
默认每次最多 64 个 Episode、8 张图；不发送 reset bank 或点云。
按任务族、夹爪、可抓取区域类型、工具类别、归一化几何及场景角度分组，工具实例 ID 不参与分组。
每组复用代表案例排序，按 `(source.data_file, scene.scene_id)` 选取前 4 个不同场景，
保留所选场景的全部候选记录。当前训练数据分为六组，共提炼 24 个场景、768 条记录。
JSONL 沿用完整读取与分组方式；发送给 VLM 的记录、统计及知识清单覆盖信息使用抽样结果。
深度伪彩图复用现有 RGBD 工具，并随图片传入真实色标范围。VLM 请求使用严格 JSON Schema。

发送前仅精简请求副本，本地 Episode 和知识输出格式保持不变：

- `profiles` 按 Profile ID 共享工具身份、部位类型、夹爪、工具轴、抓取段端点语义和候选额外深度，
  不发送模型名称、文件路径和 bank 映射。
- `scenes` 按 `(collection_id, data_file, scene_id, profile_id)` 区分，共享阶段、划分、几何与三个归一化
  几何特征、工具相对支撑位姿和支撑几何；请求不包含上述来源键、世界位姿或相机参数。
- 每条记录保留完整 `episode_id` 和 `scene_ref`（`scenes` 的零起始索引），以及 AnyGrasp 深度、宽度、分数，
  抓取区域及未截断投影、工具系接近与闭合轴、平移与旋转残差、归一化深度修正、功能端距离。
  不发送候选矩阵、seed／最终／预抓完整位姿、Actor 原始动作和规划 TCP 坐标。
- `outcome` 完整保留一次；请求统计删除与平铺字段重复的深度和区域汇总对象；图像证据省略文件路径，
  保留案例、序号、类型、阶段和深度色标。
- 请求中的浮点数统一为 6 位有效数字，保留小量级惯量的数量级；本地统计、检索和落盘仍使用原始精度。

检索查询示例，保存为 `weight/hammer_rl/vlm_prior_dataset/wrench_query.json`：

```json
{
  "task_family": "impact",
  "tool": {
    "tool_id": "wrench",
    "tool_family": "hand_tool",
    "graspable_part_type": "elongated_handle",
    "geometry_features": {
      "graspable_length_m": 0.15,
      "graspable_aspect_ratio": 3.0,
      "width_to_gripper_aperture": 0.4,
      "functional_end_offset_normalized": 1.1
    }
  },
  "scene": {
    "tool_pose_in_support_frame": {
      "position_m": [0.2, 0.0, 0.15],
      "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]
    },
    "support_geometry": {"normal_local": [0, 0, 1]}
  },
  "gripper_profile": "omnipicker_underactuated_two_finger",
  "anygrasp_candidates": []
}
```

示例中的尺寸和姿态仅展示格式，实际查询使用待抓取工具的真实场景数据。
也可在 `scene` 提供 `approach_axis_support` 等标准特征；未提供的特征不参与比较。

```bash
python -m vlm_prior_dataset.retrieve \
  --knowledge weight/hammer_rl/vlm_prior_dataset/hammer_run_001/prior_knowledge.jsonl \
  --query-json weight/hammer_rl/vlm_prior_dataset/wrench_query.json --top-k 3
```

Python 接口为 `from vlm_prior_dataset.retrieve import retrieve_priors`，
调用 `retrieve_priors(query, knowledge_file, top_k=3)`。
返回查询工具 ID、Top-K 先验及相似度、证据索引和验证状态。
检索先匹配任务与夹爪，比较区域类型、工具类别、归一化尺寸、功能端偏置、场景姿态和证据数量。
实例专属知识只用于该实例；family/shared_geometry 可以跨工具检索。
对证据中未出现的工具，另标 `query_transfer_status=hypothesis`，保留历史知识本身的验证状态。
检索不调用 VLM，查询中的 AnyGrasp 候选留给未来 Planner；本次不选择最终抓姿或执行控制。

## 接入新工具

复制 Profile 模板，填写模型映射、工具正交坐标轴、可抓取边界、尺寸参考和夹爪几何。
增加对应任务 Adapter，复用该任务已有的仿真和推理接口，输出相同的通用 Episode 字段与 Profile 快照，
由 Adapter 提供真实几何、质量及惯量。当前 hammer 适配器只处理现有胶囊体模型。
通用 `features.py`、VLM Prompt、知识 Schema 和检索接口无需随具体工具修改。
将新工具的 Episode 追加到目标数据集，再运行提取；本次不创建新仿真模型。
