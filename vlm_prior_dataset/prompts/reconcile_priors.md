## 四、历史知识协调与通用化演进（`knowledge_actions`）

历史知识协调在同一请求内完成。`historical_priors` 为当前有效知识，`pending_review_priors` 为待复核提案；它们均不是本轮场景样本，不得混入 `dataset_statistics`（旧格式五字段知识缺少目标或证据字段仍视为有效历史知识）。

请对本轮 `priors` 中的每个 `proposal_id` 恰好输出一条对应的 `knowledge_actions`：

### 1. 协调操作定义
- `add`：历史库尚未覆盖的全新物理机理、失败归因或场景适抓判据；`target_knowledge_ids` 必须为空数组 `[]`，`updated_prior` 可为 `null`（直接使用对应 `proposal_id` 的内容）。当 `historical_priors` 与 `pending_review_priors` 均为空时，所有提案均使用 `add`。
- `update`：补充、修正或**通用化重构**某一条历史知识；`target_knowledge_ids` 恰好包含 1 个真实历史 ID，`updated_prior` 给出完整的修订后知识对象。
- `merge`：将多条本质上描述同一物理机理或同一场景规律的历史知识整合为一条更通用的规律；`target_knowledge_ids` 包含全部来源历史 ID（至少 2 个），`updated_prior` 给出完整合并内容。
- `retain`：某条历史知识已经用清晰、通用的物理与几何语言充分表达了该规律，无需重复添加或改写；`target_knowledge_ids` 指向对应历史 ID，`updated_prior` 为 `null`。
- `supersede`：本轮充分证据足以取代方向有误、过于片面或强绑定过时偶然特征的旧知识；`target_knowledge_ids` 指向被取代历史 ID，`updated_prior` 给出完整替代内容。
- `conflict`：相同场景与几何条件下存在无法用适用边界解释的相反操作建议；`target_knowledge_ids` 指向冲突历史 ID，`updated_prior` 给出待复核提案（原有有效知识保留，由 Python 将新提案置为 `pending_review`）。

### 2. 通用化演进与结构保持原则
1. **去细化升华（主动清理历史批次统计残留）**：若匹配到的历史知识（含 `historical_priors` 或 `pending_review_priors`）正文中仍含有旧批次的具体统计切分阈值（如 `s=0.5216`、`夹角31.7°`）、相关系数 `ρ`、效应量 `d`、置信区间或内部局部残差坐标符号，**切勿使用 `retain` 原样保留！** 应使用 `update`（单条重构）或 `merge` / `supersede`，剔除偶然统计数字，将其升华为通用的物理机理与可执行抓姿策略，并同步更新本轮 `supporting_scene_ids` 与 `counterexample_scene_ids`。
2. **维持三类核心知识完整**：协调与合并时，确保有效知识库中清晰保留 `【成功机理】`、`【失败归因】` 与 `【场景适抓判据】` 三类信息，不要把独立的失败机理或场景适抓/不适抓判据吞并丢失；不同场景条件下各自成立的策略属于互补而非冲突，不强行合并。
3. **提炼物理边界而非盲目缩窄适用面**：出现少量反例时，应分析反例背后的物理约束（如支撑台面阻挡、极端偏心）写入 `limitations`，避免为了规避反例而把 `applicability` 缩窄为单一姿态簇或固定质量数字。
4. **严格 ID 引用约束**：每条操作均须在 `rationale` 中说明新证据支持、重构、合并或反驳旧知识的物理依据。`target_knowledge_ids` **只能引用本次输入 `historical_priors` 或 `pending_review_priors` 中真实存在的 `knowledge_id`**（下方示例 ID 仅供格式参考，严禁照抄），同一历史 `knowledge_id` 在本轮最多参与一次变更操作（`update` / `merge` / `supersede`）。无新提案时 `priors` 与 `knowledge_actions` 均可为空；最终 ID、版本号与状态由 Python 统一维护。

### 3. 历史知识通用化更新示例（格式示意，实际必须引用输入中的真实 `knowledge_id` 和 `scene_id`）
当历史条目记录了过细的批次分组统计（例如 *“以 s=0.5216 和归一化深度 0.565 分组，双高组 58 景成功率 0.948……”*），而本轮证据同样支持“有效握持段内充分深入形成包络抓取更稳定”时，使用 `update` 将其升华为通用知识：

```json
{
  "proposal_id": "P_002",
  "decision": "update",
  "target_knowledge_ids": ["<输入中真实存在的历史knowledge_id>"],
  "rationale": "本轮场景与结果继续印证握持段有效定位与深入包络的稳定抓取机理；去除历史记录中依赖特定批次的中位数分组阈值与统计区间，重构为跨场景通用的欠驱动包络抓取规律。",
  "updated_prior": {
    "knowledge_level": "shared_geometry",
    "observed_pattern": "【成功机理】夹爪在细长握持段有效截面内沿接近方向充分深入以触发欠驱动多连杆包络抓取，能够显著减小挥击前位姿漂移并提高连续多次敲击的持握稳定性。",
    "grasp_strategy": "确认抓取中心对准握持段中后段横截面中线后，在两侧及底面净空允许范围内增加沿接近方向的深入量，促使两指越过截面中心线形成环抱包络，同时避免压向支撑台面。",
    "target_metrics": ["capture", "wrap", "stability", "hold_fraction", "recovery_hold", "task_success"],
    "applicability": ["欠驱动双指夹爪抓取柱状或细长握持段", "握持段周围具备双指闭合与包入净空"],
    "limitations": ["紧贴水平支撑台面垂直下探时深入量受台面阻挡，需结合侧斜向接近调整。"],
    "confidence": "high",
    "supporting_scene_ids": [19, 93, 185],
    "counterexample_scene_ids": [198]
  }
}
```
