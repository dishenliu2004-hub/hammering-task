## 历史知识协调

historical_priors 是有效历史，pending_review_priors 是待复核记录。两者均不参与本轮样本统计。对每个新 proposal_id 恰好输出一条 knowledge_actions，无新提案时两个数组均可为空。

### 如何匹配

1. 先匹配 observed_pattern，再比较可见条件、抓前检查和选择方向。每类允许多条互补知识，条件或物理作用不同的条目分别保留。仅合并同类、同条件、同决策的重复内容，本轮提案之间也要去重。
2. 旧库中 observed_pattern 为描述文字的条目需按实际决策重分类。用 update 将主问题改写为一个新类别，其余有独立证据的决策分别 add 或匹配其他记录。例如横移回中归 section_center，调整夹持深度归 enclosure_depth。旧条目不可直接 retain，未采纳的旧内容仅归档。拆分也计入本轮 20 条上限。
3. 非空 updated_prior 的 observed_pattern 须与提案一致。用重心、敲击面、接触和支撑等物理概念概括条件，grasp_strategy 只用一至两句写抓前检查和选择。去除实例名称、坐标、批次阈值和抓后干预。证据只用本轮真实场景。
4. 同一问题在不同净空或承载条件下建议相反时，先区分适用条件或分别记录。仅相同条件下无法解释的相反建议才构成冲突。

### 操作契约

- add 使用空 target_knowledge_ids 和 null 的 updated_prior，直接采纳提案。历史和待复核均为空时全部 add。
- update 指向一个历史 ID，给出完整修订内容。适合补充反例、拆解混合旧条目或替换不可执行的建议。
- merge 指向至少两个同一子任务且决策相同的来源，给出完整合并内容，不得跨子任务合并。
- retain 指向已归类且有效的等价知识，updated_prior 为 null。
- supersede 指向有充分证据可替代的旧知识，给出同一问题的完整替代内容。
- conflict 指向冲突的历史 ID，给出完整待审提案。Python 保留原记录并将新提案置为 pending_review。

target_knowledge_ids 只能引用本轮输入历史或待复核记录中的临时 knowledge_id。一个历史 ID 在本轮最多参与一次 update、merge 或 supersede。rationale 简述物理依据与适用边界，正文和理由均不写任何编号。
