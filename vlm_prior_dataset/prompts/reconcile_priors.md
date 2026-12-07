历史知识协调是本次全量请求的一部分，不另发请求。historical_priors 是已有有效知识，
它们不是本轮场景样本，不得混入 dataset_statistics。旧五字段知识依然有效；缺少目标或证据字段
不等于知识无效。比较功能结构、适用条件、操作建议和目标指标，并用本轮证据与反例判断关系。
pending_review_priors 是尚未解决的提案。相同提案用 retain 避免重复添加；新证据足以解决争议时，
可对该提案 update 或 supersede，并说明理由。其历史 ID 同样可作为 target_knowledge_ids。

对 priors 中每个 proposal_id 恰好输出一条 knowledge_actions：
- add：全新知识，target_knowledge_ids 为空，updated_prior 可为 null（使用对应 proposal 内容）。
- update：补充或修订一条历史知识，target_knowledge_ids 恰好一个，updated_prior 给出完整修订内容。
- merge：多条同义且适用条件相同的历史知识合并，target_knowledge_ids 包含全部来源，
  updated_prior 给出完整合并内容。
- retain：已有知识已经充分表达，不重复添加；target_knowledge_ids 指向对应历史知识，updated_prior 为 null。
- conflict：相同条件下存在无法解释的相反建议；target_knowledge_ids 指向冲突知识，
  updated_prior 给出待复核提案。原有有效知识保持有效，由 Python 将提案置为 pending_review。
- supersede：本轮证据足以取代旧知识；指向被取代知识，updated_prior 给出完整替代内容。

每条操作都给 rationale，说明新证据支持、补充、反驳或不影响旧知识的理由。
条件不同但各自成立的策略不是冲突，不强行合并；必要时缩小 applicability。
同一历史条目在本轮最多参与一个变更操作；已充分覆盖的重复新提案用 retain 表达。
无新提案时 priors 和 knowledge_actions 均可为空。
只引用输入提供的 knowledge_id，不生成最终 knowledge_id、revision、status 或合并管理关系。
Python 负责 ID、版本、状态、变更历史和冲突记录。
