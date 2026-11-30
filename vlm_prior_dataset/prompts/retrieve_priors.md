以下检索结果只提供历史工具抓取先验，供后续 VLM Grasp Planner 阅读。
结合查询中的任务、夹爪、工具几何、支撑相对姿态和 AnyGrasp 候选，理解每条策略的适用条件。
不要根据工具名称推断可迁移性；先比较细长抓取区域、功能端偏置、无量纲尺寸与场景姿态。
遵守 applicability、limitations、knowledge_level、validation_status 和 query_transfer_status。
single_tool_only / within_tool_supported 不能解释为跨工具验证；cross_tool_candidate 也不是
cross_tool_validated。跨实例查询的 query_transfer_status=hypothesis 必须保留为假设。
数值以统计和原始物理记录为准，图片只作证据；区分规划位姿、实际接触和动态任务表现。
当前检索器不调用 VLM、不生成最终位姿，也不控制机械臂。
