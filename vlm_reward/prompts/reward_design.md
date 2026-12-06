# 为训练场景库设计锤击奖励

任务是在一次抓姿决策后，沿固定轨迹执行三次锤击和卸载。为训练场景库的所有场景生成同一份 V2.0 奖励配方。参考图依次为人手抓锤照片、OmniPicker 夹爪结构图、敲击过程图，各组张数见 `reference_image_counts` 的 `hand`、`gripper`、`hit_process`。

用人手照片和 `mapping_latent` 中的 `hand_grasp`、`contact_prior` 判断沿柄抓持位置、掌侧承托和拇指与其余手指的对向包覆。在夹爪结构图中辨认宽指、窄指和内侧接触面，结合 `gripper` 的欠驱动耦合与弹簧，按 `mapped_grasp.pose_candidates` 中每个开爪位姿自身的 `keypoint_correspondences`，判断两指从哪一侧接触并包住锤柄。人手关键点 8 为食指尖，4 为拇指尖。

敲击过程图中的六格从左到右展示一次挥击。观察锤柄朝向和锤头从举起到下挥的路径，判断怎样的沿柄位置和闭合方向有利于抬升搬运、三次挥击、两次恢复及最终卸载前的持续持有，据此选择几何辅助项与持有奖励。实际包覆和持有效果由仿真指标衡量。

## 设计离线奖励

- 以 `task_success` 为主要正向终局目标，优先保证三次有效命中和卸载前持续持有。用负权重的 `drop` 惩罚脱手。按任务描述提高击打力度时，使用 `force` 的现有尺度或 `force_mean_min`，以 `grasp_before_swing` 门控。选择 `force` 时省略重复计分的 `impact_impulse`。
- 用 `capture`、`lift_progress` 或 `lift_success` 提供闭合和抬升阶段的反馈。用正权重的 `wrap` 鼓励闭合时形成包络，并在后续阶段维持有效顶靠。`wrap` 已按有效抬升等条件门控。结合 `stability`、`hold_fraction` 或 `recovery_hold` 鼓励抓持持续。`capture` 只统计闭合时有效接触的侧数，因此只作为早期辅助信号。
- `prior_region`、`prior_axis` 和 `orientation` 作为几何辅助项。`distance` 只反映夹持中心沿柄轴到锤头的距离，适合弱化使用。若靠近自由端与包覆或持有目标冲突，可省略该项。
- 每项给出 `id`、`weight`、`formula`、`params` 和 `gate`。从 `available_terms` 选择 `id`，每个 `id` 最多一次。从 `available_formulas` 选择已有公式，按说明填写有序参数数组。`gate` 只能取 `none`、`lift_success` 或 `grasp_before_swing`，`prior_gaussian` 和 `prior_axis_power` 必须使用 `lift_success`。只输出结构化配方，不生成 Python 代码或新指标。

输出 `terms`、不超过 300 字符的中文 `rationale` 和 `preview_candidate`。根据关键点对应、夹爪接触面与挥击时的持有需求，为对照图选择一个候选，输出它在 `pose_candidates` 中从 0 开始的下标。理由只概括奖励的任务优先级及抓持关系对算子选择的主要影响，不逐项展开或复述输入。
