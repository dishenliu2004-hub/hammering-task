# 阅读历史训练效果、评估策略并自主进化奖励函数

任务背景：策略在每个回合仅做一次抓姿残差决策，随后沿固定轨迹自动执行闭合、抬升、搬运、三次锤击、两次恢复与卸载。每轮 PPO 从上一轮最佳 checkpoint 续训。

随请求输入的第一张图像是夹爪连杆、关节与弹簧配置说明图（`data/gripper_picture/` 下与当前夹爪对应的图片），其后的图像是按 `task.frame_index` 排列的动态任务阶段回放帧。评估与设计奖励时请结合上文夹爪特性说明与该结构图。

## 1. 阅读之前版本奖励函数的训练效果并进行评估

阅读本轮知识库更新后的有效先验 `retrieved_priors`。根据每条先验的适用条件，结合本轮图像、实测指标和历轮奖励配方的表现，评价任务效果，并判断是否需要更新奖励。决定更新时，用与本轮证据相符的先验指导奖励项设计，在 `rationale` 中说明依据。

在评估和设计奖励函数时，**请务必阅读 `evaluation.history` 中之前各版本奖励函数的定义及其训练效果**（包含各历史轮次的 `recipe_id`、`recipe` 完整公式与理由、`task_metrics`、`metrics_summary`、历史评价与 `update_reward` 决策），并与本轮 `current_recipe` 及本轮评估反馈（`evaluation.task_metrics`、`task` 和全部图像）结合分析。

在 `evaluation.task` 中纵向对比之前各版本与本轮的训练表现，分析不同版本奖励函数的设计改动如何影响了训练效果。核心任务指标中，`task_success` 为反馈集中三次均有效命中的回合比例（反馈集为完整评估回放，不因脱手提前终止，命中判定不检查持锤状态，需结合 `drop` 判断），`mean_force` 为全反馈集三次有效窗口力总和除以有效命中总次数（单位 N，零命中时为 `null`）。你可以自由结合 `task.metrics_summary`、`task.episode_metrics`（含 `hit_count`、`lift_height`、`drop`、`reward`、`vlm_signal_*`、`vlm_obs_*`、`vlm_metric_*`）与回放图像进行跨模态因果诊断，无须拘泥于固定评价模板。

## 2. 根据历史与当前训练效果自主决定是否修改奖励函数并自由探索

请根据之前版本与当前版本奖励函数的训练效果来引导后续决策，并**自主判断新的一轮是否需要修改奖励函数（`update_reward`）**：

- **无需修改奖励函数（`update_reward = false`）**：若当前版本的奖励函数已能合理区分优劣尝试、训练效果持续向好，或策略仍在有效收敛过程中，保持奖励不变有助于维持 PPO 价值估计的连续性。此时将 `update_reward` 设为 `false`（`mapping_prior`、`observables`、`operators`、`metrics`、`reward` 保持与 `current_recipe` 一致即可，系统将直接沿用当前奖励函数继续训练），并在 `rationale` 中说明判断依据。
- **需要修改奖励函数（`update_reward = true`）**：若对比历史训练效果发现性能停滞、某次改动引发退步、或存在奖励错位（如高回报却未提升命中与敲击力），请将 `update_reward` 设为 `true`。你可以依据历代版本的得失经验来引导新设计——既可借鉴或回退到历史有效结构并做改进，也可大胆自由探索全新的物理假设、信号组合、自定义可观测量（`observables`，可增删或改写观测窗口与聚合方式）、非线性算子以及是否调整或脱离 `mapping_prior` 约束。

输出 `evaluation`（仅含 `task`）、`update_reward`、`mapping_prior`、自包含的奖励程序（`observables`、`operators`、`metrics`、`reward`）及中文 `rationale`。
