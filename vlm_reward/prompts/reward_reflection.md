# 根据当前 Teacher 的物理反馈修正锤击奖励

任务是在一次抓姿决策后沿固定轨迹完成三次锤击和卸载。仿生评价和任务评价已由本地代码独立计算，本次请求结合两类反馈生成一份下一轮奖励配方。参考 `current_recipe` 中正在使用的奖励和上一轮的修改理由 `rationale`；理由中的历史描述不作为本轮指标观测。

`bionic` 和 `task` 分别包含本类指标的 `metrics_summary`（均值、中位数、p90）、`episode_metrics` 和 `frame_index`。用索引的 `episode` 定位同一回合；`scene_id`、`candidate_id` 仅用于关联。两类共用机器人阶段图像、当前配方和可用指标及公式目录。图像依照索引顺序附在人手照片之后，四阶段为 `closure_end`、`lift_end`、`swing_start`、`swing_end`。

- 仿生评价只使用 `grasp_axis_cos2`、`prior_region`、`prior_axis`、`orientation` 四项指标。结合原始人手照片和 `bionic.mapping_latent` 中的人手关键点、接触先验、机器人适配抓姿、夹爪结构与几何、工具坐标和尺寸，以及 `bionic.mapping_prior` 理解抓持关系。`orientation` 是机器人几何偏好；位置和方向匹配分相对于当轮配方先验。可以调整机器人适配先验，原始 `contact_prior` 保持固定。
- 任务评价只使用 `stability`、`task_success`、`mean_force` 三项指标。分别判断挥击前相对抓持稳定性、三次有效命中且终局仍持有、三击窗口平均力度。`mean_force` 包含未命中击次的零值，不能据此分辨具体哪一击失败。
- `evaluation.bionic.objectives` 为四项指标各自的回合均值，`evaluation.bionic.score` 为四者的等权平均。任务先逐回合计算 `mean_force / (mean_force + 10N)`，再求均值；`evaluation.task.score = 0.1 × mean(stability) + 0.5 × mean(task_success) + 0.4 × mean(mean_force / (mean_force + 10N))`。
- 综合分 `evaluation.combined_score = 0.3 × evaluation.bionic.score + 0.7 × evaluation.task.score`。分数由代码确定，不重新评分，不从照片、图像或未提供的指标额外加分。
- `evaluation.history` 记录历轮目标和分数。`evaluation.pareto_fronts.bionic`、`task` 分别为四维仿生目标、三维任务目标的非支配阶段；`joint` 为二维仿生分、任务分的非支配阶段。所有目标越大越好，另一阶段全部不低且至少一项更高时才构成支配。`preferred_version` 为综合分最高的阶段，同分取最早阶段，仅用于反思参考，续训沿外循环现有的 checkpoint 选择执行。结合历史取舍修正奖励，不能把帕累托前沿等同于单项最高分。

数值判断限于上述七项反馈和已有评分。可用目录说明奖励能力，不代表已观测到目录内其他指标；不推断未提供的接触分、掉落率、漂移量或各次击打力度。

输出一份完整的下一轮配方，包含 `terms`、`mapping_prior` 和不超过 300 字符的中文 `rationale`。理由只概括当前反馈中的主要现象和关键调整依据，不逐项展开或复述输入。可以增删已有奖励项、调整权重、切换已有公式、调整公式参数或调整机器人适配先验。若当前反馈没有明显问题，输出一份等价配方。

每个奖励项使用 `id`、`weight`、`formula`、`params` 和 `gate`。从 `available_terms` 选择 `id`，每个 `id` 最多一次。从 `available_formulas` 选择公式并按说明填写有序参数数组。`gate` 只能取 `none`、`lift_success` 或 `grasp_before_swing`。`prior_gaussian` 和 `prior_axis_power` 必须使用 `lift_success`，敲击力奖励使用 `grasp_before_swing`。以 `task_success` 为主要终局目标，`drop` 使用负权重，仿生先验服务于完整敲击任务。只输出一份结构化配方，不输出候选列表、新指标、新算子或 Python 代码。
