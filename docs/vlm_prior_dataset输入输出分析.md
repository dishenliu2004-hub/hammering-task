# VLM 先验知识库输入输出分析

结合当前源码和已经生成的数据，`vlm_prior_dataset` 的完整流程是：

```text
训练后的策略权重 + 训练配置 + reset bank + 工具描述 + MuJoCo 模型
    ↓ collect.py：重新执行抓取与锤击仿真
Episode 经验记录 + 代表性图像 + 采集清单
    ↓ features.py / extract.py：特征计算、分组、统计、VLM 分析
结构化先验知识 + 知识清单
    ↓ retrieve.py：根据新工具和场景进行匹配
Top-K 历史先验 + 相似度 + 迁移状态
```

**经验来源是训练后策略的仿真重放。当前模块没有接入在线 RL 决策或在线 VLM 奖励流程。** 下面按各阶段列出实际读取、生成和返回的信息。

**一、采集阶段读取的信息**

入口是 [collect.py](../vlm_prior_dataset/collect.py#L7)，具体实现位于 [adapters/hammer.py](../vlm_prior_dataset/adapters/hammer.py#L179)。

| 输入来源 | 读取内容 | 用途 |
|---|---|---|
| 策略 checkpoint，`.pt` | Actor 权重及随权重保存的观测归一化参数 | 为每个抓取候选生成 6 维抓姿修正 |
| checkpoint 旁的 `run_config.json` | `stage`、`hammer_head_extra_mass`、`reward_recipe`、`rl` 网络与观测配置 | 恢复策略结构和对应的评估环境 |
| reset bank，`.npz` | 场景初态、工具和支撑位姿、相机、深度、抓取候选等 | 恢复场景并逐候选回放 |
| Tool Profile | 默认 `profiles/hammer.json` | 定义工具语义、坐标轴、模型和 bank 字段映射、夹爪参考 |
| MuJoCo 场景模型 | `assets/scenes/scene.xml` 及其引用资产 | 获得工具物理属性、几何、支撑结构及接触结果 |
| 夹爪模型 | `assets/grippers/omnipicker/ominipicker.xml` | 从 home 构型获得指尖距离和规划闭合轴 |
| 可选奖励配方 JSON | `run_config.json` 中 `reward_recipe` 指向的文件 | 沿用该策略训练时对应的奖励配置 |

采集命令还接受以下参数：

`data-file`、`checkpoint`、`split`、`selection`、`num-envs`、`episodes`、`output-dir`、`device`、`seed`、`tool-profile`。

其中默认 `split=train`、`selection=all`，`episodes=0` 表示遍历当前划分的全部候选。采集时关闭物理随机化和视觉噪声。

当前 `reset_bank_v1_256.npz` 包含以下字段。环境会整体加载 bank，各字段按用途分为：

| 类别 | 字段 |
|---|---|
| 仿真初态 | `qpos`、`qvel`、`act`、`ctrl`、`mocap_pos`、`mocap_quat`、`eq_active`、`qfrc_applied`、`xfrc_applied`、`qacc_warmstart` |
| 场景模型恢复与抓取几何 | `handle_size`、`handle_convex_planes`、`reference_pos`、`reference_quat` |
| 工具、目标和支撑位姿 | `hammer_pos`、`hammer_quat`、`target_pos`、`target_quat`、`support_pos`、`support_quat` |
| 视觉数据 | `depth`、`camera_pos`、`camera_quat`、`intrinsics` |
| 已转换的候选缓存 | `local_pos`、`local_quat`、`open_ctrl`、`mount_pos`、`mount_quat` |
| 原始 AnyGrasp 候选 | `translations`、`rotations`、`depths`、`widths`、`scores` |
| 数据组织与元数据 | `offsets`、`split`、`source_type`、`hammer_head_extra_mass` |

实际恢复 seed 抓姿时，使用工具世界位姿与候选的 `local_pos`、`local_quat` 合成。加载 bank 的代码见 [generation/resets.py](../generation/resets.py#L20)。

Tool Profile 提供的语义信息包括：

| Profile 部分 | 包含的信息 |
|---|---|
| 工具身份 | `profile_id`、`tool_id`、`tool_family`、`tool_subfamily`、`task_family` |
| `graspable_part` | 可抓取部位名称、类型、模型几何名称、局部主轴、起止端语义、边界规则、深度归一化参考 |
| `functional_part` | 功能部位名称、类型、模型几何名称、任务载荷轴 |
| `tool_frame` | 语义工具坐标原点、抓取主轴、载荷轴、Y 轴定义 |
| `bank_fields` | 工具位置与姿态、支撑位置与姿态、可抓取尺寸对应的 bank 字段 |
| `model_fields` | 工具刚体、可抓取几何、功能端几何对应的模型名称 |
| `support_frame` | 支撑刚体、支撑几何列表、参考法向及其语义 |
| `gripper_profile` | 夹爪 ID、XML 路径、指尖 site、接近轴、闭合轴参考、开度来源、候选额外深度 |

当前具体配置是：`hammer` 工具、`hand_tool` 工具族、`impact` 任务、`elongated_handle` 可抓取区域、`impact_head` 功能端，以及 `omnipicker_underactuated_two_finger` 夹爪。见 [hammer.json](../vlm_prior_dataset/profiles/hammer.json#L1)。

策略回放还会使用原项目的观测接口：

| 观测 | 内容 |
|---|---|
| `public_seed`，50 维 | seed 位姿、候选宽度、开爪控制量、预抓位姿、手指关节位置与速度、相机位姿与内参、任务目标位姿 |
| `privileged`，87 维 | 公开观测，以及工具真实位姿、工具相对 seed 的位姿、功能端位置、支撑位姿和尺寸、质量、惯量、摩擦参数 |
| `depth` | `1×120×160` 深度图 |

Actor 实际使用哪些观测组，由保存的训练配置决定。采集器只加载 Actor，逐个候选执行，不使用 Critic 对候选进行筛选。

**二、采集阶段输出的信息：`episodes.jsonl`**

每行对应一次候选的完整尝试，执行抓取、抬升、搬运、三次挥击、恢复和卸载。字段契约见 [schema.py](../vlm_prior_dataset/schema.py#L33)。

| 顶层字段 | 内容 |
|---|---|
| `schema_version` | 数据结构版本，当前 `1.0` |
| `episode_id` | 本次尝试的唯一 ID |
| `source` | 数据来源与采集配置 |
| `scene` | 工具、支撑和相机的场景信息 |
| `tool` | 工具身份、几何、物理属性及 Profile 快照 |
| `grasp` | AnyGrasp 原始候选、Actor 修正及最终规划抓姿 |
| `outcome` | 统一后的抓取和任务结果 |
| `episode_metrics` | 原环境的原始指标全集 |
| `features` | Python 计算的通用特征 |
| `visual_evidence` | 代表性图像和场景上下文的相对路径 |

`source` 保存：

| 字段 | 含义 |
|---|---|
| `collection_id`、`run_id` | 采集批次与数据集标识 |
| `checkpoint`、`data_file` | 策略权重和 bank 的绝对路径 |
| `split`、`stage` | 数据划分、策略训练阶段 |
| `reward_recipe` | 奖励配方路径引用，可为空 |
| `episode_index` | 本次采集中的序号 |
| `source_type` | 当前为 `mujoco_sim` |
| `trajectory_type` | 当前为 `post_training_policy_replay` |
| `tool_id`、`tool_family`、`task_family` | 工具与任务标识 |

`scene` 保存：

| 字段 | 含义 |
|---|---|
| `scene_id` | bank 中的场景编号 |
| `tool_pose_world` | 语义工具坐标系的世界位姿 |
| `support_pose_world` | 支撑物世界位姿 |
| `tool_pose_in_support_frame` | 工具相对支撑物的位姿 |
| `support_geometry.normal_local` | 支撑面的参考法向 |
| `support_geometry.normal_semantic` | 参考法向的语义 |
| `support_geometry.parts` | 各支撑几何的 `type`、`size_m`、`pose_support` |
| `camera_intrinsics` | 相机内参 |
| `camera_pose_world` | 相机世界位姿 |

`tool` 保存身份字段：

`tool_id`、`tool_family`、`tool_subfamily`、`task_family`、`profile_id`、`graspable_part_type`、`functional_part_type`、`gripper_profile`。

另外保存以下三组信息：

| 字段组 | 全部内容 |
|---|---|
| `geometry_features` | `graspable_length_m`、`graspable_width_m`、`depth_reference_m`、`functional_end_center_tool_m`、`tool_mass_kg`、`tool_inertia_kg_m2`、`center_of_mass_tool_m`、`gripper_max_aperture_m` |
| `tool_frame` | `graspable_segment_start`、`graspable_segment_end`、`graspable_axis_tool`、`task_load_axis_tool`、`origin_body_local_m`、`quaternion_body_xyzw` |
| `profile` | 本次采集使用的完整 Tool Profile 快照 |

这些信息分别描述完整可抓取段、功能端位置、质量与惯量、质心、夹爪最大参考开度及语义坐标系。

`grasp` 是候选与修正信息最集中的部分：

| 信息类别 | 全部字段 |
|---|---|
| 原始候选 `anygrasp` | `candidate_id`、`candidate_index`、`translations`、`rotations`、`depths`、`widths`、`scores`、`frame`、`extra_depth_m` |
| 世界坐标安装位姿 | `seed_pos`、`seed_quat`、`final_pos`、`final_quat`、`pregrasp_pos`、`world_quaternion_order` |
| 工具坐标位姿 | `seed_pose_tool`、`final_pose_tool`、`pregrasp_pose_tool` |
| Actor 动作与修正 | `action_raw`、`delta_translation_local_m`、`delta_rotation_axis_angle_local_rad` |
| 深度相关 | `anygrasp_depth_m`、`candidate_extra_depth_m`、`depth_adjustment_m`、`depth_adjustment_normalized` |
| 规划方向 | `approach_axis_tool`、`closing_axis_tool`、`closing_axis_source` |
| 规划 TCP 中心 | `planned_seed_grasp_center_tool_m`、`planned_grasp_center_tool_m`、`planned_center_semantics` |
| 归一化抓取位置 | `grasp_region_s` |

这里需要区分三个深度量：

- `anygrasp_depth_m`：AnyGrasp 原始深度。
- `candidate_extra_depth_m`：候选转换使用的额外深度，当前为 `0.03 m`。
- `depth_adjustment_m`：Actor 在 seed 安装坐标系局部 Z 方向上的修正量。

`grasp_region_s` 是最终**规划 TCP 中心**沿可抓取段的投影，截断到 `[0,1]`。TCP 中心和闭合轴都属于规划几何，未保存为实际接触位置或实际接触轴。实现见 [adapters/hammer.py](../vlm_prior_dataset/adapters/hammer.py#L72)。

`outcome` 保存以下结果：

| 字段 | 含义 |
|---|---|
| `capture` | 闭合末端双侧接触情况，可能为 `0`、`0.5`、`1` |
| `lift_success` | 有效抬升是否成功 |
| `grasp_before_swing` | 挥击前是否仍有效抓持 |
| `hold_fraction` | 抬升后至挥击前的有效持有比例 |
| `wrap` | 包覆相关评分 |
| `stability` | 稳定性评分 |
| `translation_drift_m` | 相对平移漂移 |
| `rotation_drift_rad` | 相对旋转漂移 |
| `drop` | 环境记录的掉落／失败标志 |
| `hit_progress` | 命中进展指标 |
| `strike_force_n` | 三次敲击力组成的数组 |
| `task_success` | 完整任务是否成功 |

这些结果沿用现有环境判据。例如，人工奖励模式下抬升失败也会将 `drop` 置为 1，因此它并非仅表示“成功抬升后的动态掉落”。

`episode_metrics` 额外保留以下原始指标全集：

```text
capture
lift_progress
lift_success
wrap
orientation
distance
stability
force
impact_impulse
task_success
drop
translation_drift
rotation_drift
mean_force
valid_strike
lift_height
grasp_before_swing
hold_fraction
seat_closure
seat_lift
seat_before_swing
peak_force
hit_progress
recovery_hold
hit_count
strike_force_1
strike_force_2
strike_force_3
```

使用奖励配方时，还增加：

```text
prior_region
prior_axis
grasp_u_rl
grasp_axis_cos2
```

采集过程中会获得总 reward，但当前没有将总 reward 单独写入 Episode。

`features` 保存 Python 计算的以下特征，见 [features.py](../vlm_prior_dataset/features.py#L19)：

| 类别 | 全部字段 |
|---|---|
| 尺寸与归一化几何 | `graspable_length_m`、`graspable_width_m`、`graspable_aspect_ratio`、`width_to_gripper_aperture`、`functional_end_offset_normalized` |
| 场景相对姿态 | `tool_pose_in_support_frame`、`graspable_axis_support_angle_deg`、`task_load_axis_support_angle_deg`、`support_normal_tool`、`approach_axis_support`、`graspable_axis_support`、`task_load_axis_support`、`tool_position_support_normalized` |
| 抓取位置与方向 | `grasp_region_s`、`grasp_region_s_unclipped`、`approach_axis_tool`、`closing_axis_tool` |
| 抓姿修正 | `depth_adjustment_m`、`depth_adjustment_normalized`、`translation_delta_local_m`、`rotation_delta_local_rad` |
| 物理与功能端关系 | `tool_mass_kg`、`tool_inertia`、`load_direction_tool`、`grasp_to_functional_end_distance` |
| 结果 | `outcome` |

**三、采集阶段输出的图像和辅助文件**

图像只为代表性案例生成。当前按以下结果类别选择案例：

`task_success`、`lift_failure`、`post_lift_drop`、`stable_no_hit`。

每个存在的类别选择进展最低和最高案例；`other` 类别当前不生成代表图像。每个入选 Episode 保存：

| 产物 | 内容 |
|---|---|
| `closure_end` 图像 | 闭合结束 |
| `lift_end` 图像 | 抬升结束 |
| `swing_start` 图像 | 挥击开始前 |
| `swing_end` 图像 | 挥击结束 |
| 初始 RGB | 重建初态后渲染的 RGB |
| 初始深度 `.npy` | 米单位深度 |
| `scene_context` JSON | 相机、图像尺度及物理上下文 |
| `index.json` | 图像对应的 Episode、场景、候选、阶段、文件名及回放结果 |

`visual_evidence` 为上述证据保存 `kind`、`path`，阶段图像还包含 `stage`。

附带的 `scene_context` 保存：

| 类别 | 字段 |
|---|---|
| 标识与来源 | `task_id`、`profile_id`、`scene_id`、`data_file` |
| 图像文件 | `rgb`、`depth` |
| 深度和分辨率 | `depth_unit`、`depth_invalid`、`width`、`height`、`rgb_width`、`rgb_height` |
| 相机 | `camera_pos`、`camera_quat`、`intrinsics`、`rgb_intrinsics`、`camera_frame` |
| `physics` | `handle_size`、`tool_mass_kg`、`tool_inertia_kg_m2`、`handle_friction`、`tool_pos`、`tool_quat_wxyz`、`target_pos`、`trajectory` |

Episode 中的位姿四元数统一为 `xyzw`；附带的原项目 `scene_context` 保留上游格式，其中 `tool_quat_wxyz` 和 `camera_quat` 使用 `wxyz`。辅助导出代码见 [prepare.py](../hammer_rl/prepare.py#L225)。

**四、先验提取阶段读取什么，实际发送给 VLM 什么**

[extract.py](../vlm_prior_dataset/extract.py#L69) 读取：

- `episodes.jsonl`。
- Episode 内保存的 Tool Profile，并重新计算 `features`。
- `visual_evidence` 指向的图片、深度和场景上下文。
- `knowledge_manifest.json` 中的 `analyzed_episode_ids`，用于识别尚未分析的新数据。
- `configs/prior.yaml`。
- 配置指定的 `prompts/extract_priors.md`。
- 已有 `prior_knowledge.jsonl`，用于追加知识及最终更新数量。

默认配置为：

| 配置 | 当前值 |
|---|---|
| `model` | `qwen4-max` |
| `max_output_tokens` | `16384` |
| `batch_size` | `48` |
| `max_images` | `8` |
| `prompt` | `prompts/extract_priors.md` |

模型服务复用现有 API 客户端及 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 配置。

进入 VLM 的文本上下文只有以下五部分：

| 输入项 | 内容 |
|---|---|
| `group_statistics` | 整个分组的统计 |
| `batch_statistics` | 本次请求批次的统计 |
| `profiles` | 本批次去重后的完整 Tool Profile |
| `episodes` | 每条案例的 `episode_id`、`source`、`tool_id`、`geometry`、`features`、`grasp`、`scene`、`outcome` |
| `image_evidence` | 图像对应的 Episode ID、图片序号、类型、路径、阶段；深度图还包含色标说明 |

此外发送最多 8 张图像。深度数组转换为 `viridis` 伪彩图，并附带 `min_m`、`max_m`、无效值和超范围显示规则。

**VLM 不直接接收 checkpoint、整个 reset bank、点云、完整逐步仿真轨迹或 `episode_metrics` 原始全集。** `scene_context.physics` 的完整内容也没有整体加入请求；深度处理中主要使用它关联图像并生成深度显示元数据。

Episode 按任务族、夹爪、可抓取区域类型、工具类别、归一化几何和场景角度分组。增量提取时，可加入同组历史代表案例，历史案例最多占半个批次；已有先验正文没有作为历史知识整体发送给 VLM。

**五、提取阶段输出的信息：`prior_knowledge.jsonl`**

每行是一条先验。它由“VLM 生成的解释与规则”和“Python 补充的统计与状态”组成。

VLM 输出的字段如下：

| 字段 | 含义 |
|---|---|
| `knowledge_level` | 知识层级：`tool_instance`、`tool_family`、`shared_geometry` |
| `task_family` | 任务族；落盘时由 Python 按支持案例确定 |
| `required_tool_features` | 适用工具需要具有的特征 |
| `scene_conditions` | 适用的场景条件 |
| `grasp_strategy` | 抓取策略 |
| `observed_pattern` | 数据支持的观察规律 |
| `physical_mechanism` | 对规律的物理解释 |
| `transfer_hypothesis` | 向其他工具迁移的假设 |
| `applicability` | 适用条件 |
| `limitations` | 限制和不适用条件 |
| `supporting_episode_ids` | 支持该规律的案例 ID |
| `counterexample_episode_ids` | 反例 ID |

其中 `grasp_strategy` 包含五条规则：

```text
approach_direction_rule     接近方向规则
grasp_region_rule          抓取区域规则
depth_adjustment_rule      深度修正规则
rotation_adjustment_rule   旋转修正规则
candidate_selection_rule   候选选择规则
```

没有可提炼规律时，VLM 可以返回空的 `priors` 数组。输出结构见 [schema.py](../vlm_prior_dataset/schema.py#L68)。

Python 为每条先验补充：

| 字段 | 内容 |
|---|---|
| `schema_version` | 结构版本 |
| `prior_id` | 唯一先验 ID |
| `statistics` | 该条先验的支持案例统计 |
| `evidence_tool_ids` | 支持案例覆盖的工具 ID |
| `validation_status` | 证据覆盖范围 |
| `transfer_status` | 支持／迁移假设状态 |
| `retrieval_features` | 用于检索的特征摘要 |
| `generation` | 生成模型与来源追踪信息 |

`statistics` 的全部内容为：

| 类别 | 字段 |
|---|---|
| 样本覆盖 | `episode_count`、`unique_scene_count`、`unique_tool_count`、`supporting_count`、`counterexample_count` |
| 结果统计 | `lift_success_rate`、`stable_grasp_rate`、`drop_rate`、`task_success_rate`、`hit_progress_mean` |
| 抓取位置 | `grasp_region_s_median`、`grasp_region_s_iqr` |
| 原单位深度修正 | `depth_adjustment_m_median`、`depth_adjustment_m_iqr` |
| 归一化深度修正 | `depth_adjustment_normalized_median`、`depth_adjustment_normalized_iqr` |
| 平移修正 | `translation_delta_median`、`translation_delta_iqr` |
| 旋转修正 | `rotation_delta_median`、`rotation_delta_iqr` |
| 接近方向分布 | `approach_axis_distribution`，每项含 `axis_bin_center`、`count` |
| 汇总对象 | `depth_adjustment_statistics`、`grasp_region_statistics`，分别重复组织上述对应统计 |

其中：

- `stable_grasp_rate` 直接取 `grasp_before_swing` 的均值。
- 每条先验的统计按其**支持案例**计算；反例另记数量。
- `iqr` 表示第 75 百分位减第 25 百分位。
- 这些数值由 Python 计算，VLM 不生成统计数值。

`retrieval_features` 保存：

```text
task_family
gripper_profile
tool_family
graspable_part_type

geometry_features:
  graspable_aspect_ratio
  width_to_gripper_aperture
  functional_end_offset_normalized

scene_geometry_features:
  support_normal_tool
  approach_axis_support
  graspable_axis_support
  task_load_axis_support
  tool_position_support_normalized
```

几何和场景摘要取支持案例的均值。

`generation` 保存：

`model`、`response_id`、`extraction_id`、`analyzed_episode_ids`。

验证与迁移状态的实际规则为：

| 字段 | 值及含义 |
|---|---|
| `validation_status=single_tool_only` | 支持案例只覆盖一个工具、一个场景 |
| `validation_status=within_tool_supported` | 同一工具覆盖多个场景 |
| `validation_status=cross_tool_candidate` | 支持案例覆盖多个工具 |
| `transfer_status=hypothesis` | family/shared_geometry 知识只有一种工具提供证据 |
| `transfer_status=supported` | 实例知识，或已有多工具支持案例 |

当前代码不会生成 `cross_tool_validated` 或 `transfer_status=validated`。组装逻辑见 [extract.py](../vlm_prior_dataset/extract.py#L46)。

**六、检索阶段读取什么、返回什么**

检索入口是 [retrieve_priors()](../vlm_prior_dataset/retrieve.py#L31)。

| 输入 | 内容 |
|---|---|
| `knowledge_file` | 已生成的 `prior_knowledge.jsonl` |
| `top_k` | 返回数量，默认 3 |
| `query.task_family` | 查询任务族 |
| `query.gripper_profile` | 查询夹爪类型 |
| `query.tool.tool_id` | 查询工具实例 ID |
| `query.tool.tool_family` | 工具类别 |
| `query.tool.graspable_part_type` | 可抓取区域类型 |
| `query.tool.geometry_features` | 查询工具的几何特征 |
| `query.scene` | 工具相对支撑姿态、支撑参考法向及可选场景特征 |
| `query.anygrasp_candidates` | 查询格式允许携带，但当前检索代码未使用 |

参与几何比较的字段只有：

`graspable_aspect_ratio`、`width_to_gripper_aperture`、`functional_end_offset_normalized`。

参与场景比较的字段只有：

`support_normal_tool`、`approach_axis_support`、`graspable_axis_support`、`task_load_axis_support`、`tool_position_support_normalized`。

其中，部分场景特征可由 `tool_pose_in_support_frame`、支撑 `normal_local` 和 `graspable_length_m` 自动计算。查询未提供的比较特征不参与评分。

检索过程会：

- 硬性匹配任务族和夹爪。
- 限制实例专属知识只能用于证据中出现过的工具实例。
- 比较可抓取区域类型、工具类别、上述几何与场景特征。
- 将支持案例数量纳入相似度。

质量、惯量和策略文本目前不直接进入相似度计算。

返回结构为：

| 输出字段 | 内容 |
|---|---|
| `query_tool_id` | 查询工具 ID |
| `retrieved_priors` | 按相似度排序的 Top-K 先验列表 |
| 每条结果的原始字段 | 保留该条先验的完整内容，包括规则、统计、证据 ID 和验证状态 |
| `similarity` | 检索相似度 |
| `query_transfer_status` | 针对本次查询工具的迁移状态 |

查询工具没有出现在该先验的支持工具中时，`query_transfer_status` 被设为 `hypothesis`。

**检索结果提供历史经验与规则；当前代码不会选择最终 AnyGrasp 候选、生成最终抓取位姿或执行控制。** CLI 将结果以 JSON 打印到标准输出，未自动保存结果文件。`prompts/retrieve_priors.md` 是后续 Planner 的阅读说明，当前检索函数没有调用它或调用 VLM。

**七、最终生成的文件及当前实际数据情况**

生成数据放在：

```text
weight/hammer_rl/vlm_prior_dataset/<run_id>/
├── episodes.jsonl
├── manifest.json
├── prior_knowledge.jsonl
├── knowledge_manifest.json
└── visual_examples/
    └── <结果类别>/<collection_id>/
        ├── index.json
        ├── episode_*_<阶段>.png
        ├── episode_*_scene.rgb.png
        ├── episode_*_scene.depth.npy
        └── episode_*_scene.json
```

两个清单文件还保存：

| 文件 | 全部字段 |
|---|---|
| `manifest.json` | `schema_version`、`run_id`、`checkpoint`、`data_file`、`split`、`tool_profile_id`、`tool_id`、`tool_family`、`task_family`、`episode_count`、`scene_count`、`candidate_count`、`visual_example_count`、`collections` |
| `collections` 每项 | `collection_id`、`checkpoint`、`data_file`、`split` |
| `knowledge_manifest.json` | `schema_version`、`source_dataset`、`source_checkpoint`、`tool_ids`、`tool_families`、`task_families`、`episode_count`、`prior_count`、`unique_tool_count`、`validation_status`、`analyzed_episode_ids` |

同一目录再次采集会追加 Episode，并使用新批次 ID 保存图像；再次提取会追加先验、更新知识清单。

本次检查到的实际产物是：

| 数据目录 | 当前内容 |
|---|---|
| `implementation_smoke` | 5 条 Episode，1 个场景，3 个不同候选，4 条 Episode 关联视觉证据 |
| `implementation_extract_smoke` | 3 条 Episode，2 条先验，证据工具仅有 `hammer` |

需要特别区分：现有两条先验的正文是 `mock_contract_only`，响应 ID 也带有 `mock` 标记，属于结构与增量流程测试产物。目前这些文件能证明数据链路已经生成对应结构，不能据此认定已经提炼出有效的抓取规律。可直接查看 [现有先验文件](../weight/hammer_rl/vlm_prior_dataset/implementation_extract_smoke/prior_knowledge.jsonl#L1)。
