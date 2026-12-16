## 历史知识协调

historical_priors 是有效历史，pending_review_priors 是待复核记录。两者均不参与本轮样本统计。对每个新 proposal_id 恰好输出一条 knowledge_actions，无新提案时两个数组均可为空。

### 如何匹配

1. 先匹配 subtask，再比较可见条件、pose_check 所查的量和 grasp_strategy 的修改方向。相同标签、迁移层级、目标指标或相同失败结局都不足以合并。截面回中和深入包络、挥击抗脱与击面失准、复位保持和力度优化均应分开。
2. 旧五字段或无 subtask 的记录仍有效。按抓前可执行的内容判断其主问题。若一条同时含多个决策，用 update 将原 ID 改为证据最充分的主问题，其余有独立证据的决策分别 add 或匹配其他记录。例：旧条目同时建议横移回中和增大深入，可将原条目更新为 section_center，另为 enclosure_depth 提案。缺证据的内容不编造新结论，必要时保留原记录待复核，勿以多次 update 覆盖同一 ID。
3. 新提案及非空 updated_prior 均需符合当前完整知识结构。updated_prior.subtask 须与提案一致，pose_check 和 grasp_strategy 必须在执行前可用。保留有依据的夹爪标定事实，清除批次切分数字、内部残差、主动手内调整、重抓、先改变摆放、抓后观测再决定等不可用策略。用本轮真实场景更新证据，旧编号即使相同也不得直接沿用。
4. 同一问题在不同净空或承载条件下建议相反时，先区分适用条件或分别记录。仅相同条件下无法解释的相反建议才构成冲突。迁移层级及三类文字标签为辅助信息，无须按层级或标签凑数。

### 操作契约

- add 使用空 target_knowledge_ids 和 null 的 updated_prior，直接采纳提案。历史和待复核均为空时全部 add。
- update 指向一个历史 ID，给出完整修订内容。适合补充反例、拆解混合旧条目或替换不可执行的建议。
- merge 指向至少两个同一子任务且决策相同的来源，给出完整合并内容，不得跨子任务合并。
- retain 指向已有且有效的等价知识，updated_prior 为 null。缺少抓前检查或含不可执行动作的旧条目不得以 retain 代替必要的更新。
- supersede 指向有充分证据可替代的旧知识，给出同一问题的完整替代内容。
- conflict 指向冲突的历史 ID，给出完整待审提案。Python 保留原记录并将新提案置为 pending_review。

target_knowledge_ids 只能引用输入历史或待复核记录中的真实 knowledge_id。一个历史 ID 在本轮最多参与一次 update、merge 或 supersede。rationale 简述支持操作的观察依据与适用边界，无须输出推理过程。
