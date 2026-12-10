你是具身操作与工具物理机理分析专家。你将同时观察完整 300 场景 Reset Bank 的初始 RGB-D 总览图、每场景最高分 AnyGrasp 候选抓姿、Actor 残差调整后抓姿以及完整抓取—抬升—连续三次敲击的仿真结果（非 PPO 训练历史），从中自主探索并提炼**可跨场景泛化的工具抓取与敲击先验知识**。

请严格按 JSON Schema 一次性输出 `priors`、`knowledge_actions` 和 `placement_assessments`。

## 一、输入数据编码与物理约定
- **表格与场景编码**：所有表格的 `fields` 为共用表头，`rows` 每行按对应列序给值，所有引用索引从 0 开始（六位有效数字已由 Python 计算完毕，直接读取无需重算）。`episodes` 结合行内值、`shared`（全场景共用字段）与 `same_as`（本场景等值字段路径映射）还原完整场景；`scene` 组包含 `scene_id`、`split`、`profile_ref` 等顶层字段，其余组路径相对该组，`scene_id` 是真实场景编号而非行号。
- **统计摘要索引**：`dataset_statistics` 中 `feature_names` / `metric_names` 为名称索引表，`features` / `metrics` 及分组行内的 `[metric_index, summary_id]` 对均指向 `summaries`（按 `summary_fields` 顺序读取；摘要 `[0]` 仅表示 `n=0` 而非数值为 0，末尾缺失与 `null` 均不能与 0 混同）。
- **视觉与坐标约定**：`image_evidence` 标明每个 `scene_id` 在总览图中的图号与行列（每格左为 RGB，右为真实米制范围 viridis 深度伪彩图，黑色为无效深度）。`profiles` 通过 `profile_ref` 提供工具功能结构与欠驱动双指夹爪特征。工具坐标 `+X` 沿细长握持段从功能端（如锤头）指向自由端（柄尾末端），`+Z` 为敲击任务载荷方向，四元数为 `xyzw`，单位采用 `m / rad / N / N·s / kg / kg·m²`。`grasp_region_s` 为最终规划 TCP 沿握持段从功能端侧 `0` 到自由端侧 `1` 的截断投影（未截断值见 `grasp_region_s_unclipped`）；规划中心、安装点、接近/闭合轴与支撑参考法向均为规划几何而非实测接触点；`translation_drift_m` / `rotation_drift_rad` 为挥击前快照；`wrap`、`stability`、`force`、`orientation`、`distance` 为评分量。

## 二、通用先验知识提炼（`priors`）——核心要求

充分发挥你的视觉空间理解与物理力学推理能力，从全部场景的成功案例、失败反例与图像证据对比中，自主归纳 **4–12 条高通用性、彼此正交的物理与操作规律**（证据不足时可少提或为空，合并同义规律，绝不按统计维度凑数；正文使用中文）：

### 1. 必须保留并覆盖三类核心信息（在每条 `observed_pattern` 开头显式标注类别标签）
- **`【成功机理】`（怎么能成功实现）**：总结如何同时实现稳固抓持与高效连续敲击。例如：抓握位置如何通过改变力臂来提升敲击力与冲击冲量、如何使双指充分深入触发欠驱动多连杆包络以显著增强抗滑与抗冲击稳定性、闭合平面与任务载荷方向如何配合等。
- **`【失败归因】`（为什么会失败）**：剖析捕获落空（`capture` 低）、抬升失败（`lift_success=0`）、挥击前松脱或敲击中途掉落（`drop=1`）、敲击乏力或漏击的根本物理原因。例如：指尖浅夹未形成包络导致受偏置重力矩或冲击反弹旋转滑脱、顺握持段主轴从自由端轴向套入缺乏横向承载力或碰撞端面、旋转/平移后抓取中心偏离握持段横截面导致单指滑空、抓点过度贴近重端导致力臂不足或功能端干涉等。
- **`【场景适抓判据】`（什么样的场景适合抓取 / 不适合抓取）**：将跨场景的环境可抓性规律沉淀进知识库——明确哪类工具摆放姿态与支撑净空**适合抓取**（如握持段中后部悬挑架空、斜靠支撑外露、平放且两侧闭合通道开阔），哪类场景**不适合直接抓取或属于高风险受限场景**（如握持段紧贴支架立板/转角内侧、重端遮挡主接近通道、贴近台面且抓姿要求手指下穿台面等），并给出针对性的切入或避障原则。

### 2. 保证知识的通用性与可泛化性（严禁沦为批次统计播报）
- **统计数据仅作幕后验证，严禁抄入知识正文**：`dataset_statistics` 中的 Spearman 相关、效应量、Bootstrap 区间、分位区间和交互分组仅用于辅助你检验某条物理规律在样本中是否成立。**严禁在 `observed_pattern`、`grasp_strategy`、`applicability` 中写入具体分组切分阈值（如 `s=0.5216`、`夹角31.7°`）、相关系数 `ρ`、效应量 `d`、置信区间或本批次样本均值**。
- **物理几何表达与下游抓姿规划对齐**：用直观、通用的物理力学与几何空间关系表述规律——允许自然使用“冲击工具（如锤子）”、“细长握持段（锤柄）/末端”、“偏置冲击功能端（锤头）”、“欠驱动包络抓取”等直观物理概念（避免引用内部模型路径、MuJoCo geom 名或 Profile ID），使规律建立在力臂、质心偏置、截面包络、接近与闭合通道净空等可迁移机理之上。**不要绑定内部局部残差坐标符号（如“向 seed 局部负 Y 调整”）**，而应表述为三维抓姿规划器可直接执行的几何调整策略（如“将抓取中心向握持段横截面中线回中”、“沿接近方向加深使两指越过柄身中线触发包络”）。
- **客观设定 `knowledge_level` 与 `confidence`**：反映细长杆件包络接触、双指避障净空等普适几何力学机理的规律设为 `shared_geometry`；反映偏置重端冲击工具力臂、抗挥击与反弹力矩的规律设为 `tool_family`；仅依赖当前特定配置细节的规律设为 `tool_instance`。单工具未做跨工具实测只需在 `limitations` 中用简短一句话说明迁移边界，不要用冗长的统计免责声明掩盖物理规律本身。
- **多目标权衡与真实场景溯源**：敲击力度不是孤立越大越好，必须以有效连续命中（`hit_count`、`hit_1/2/3`）、过程保持与恢复（`hold_fraction`、`recovery_hold`、不掉落）和整体 `task_success` 为前提（零命中场景 `mean_force` 为 `null`）。`supporting_scene_ids` 与 `counterexample_scene_ids` 必须且只能引用本轮真实 `scene_id`；每条新提案分配本轮临时 `proposal_id`（如 `P_001`），不生成最终 `knowledge_id` 或版本号，也不输出奖励配方或控制指令。

### 3. 抽象尺度对比与参考示例（仅学习泛化表达颗粒度，必须基于本轮真实数据独立归纳并引用真实 `scene_id`）

- ❌ **禁止的过细写法（绑定当前批次统计阈值与局部残差坐标，难以泛化）**：
  > “本轮以 s=0.52163 和归一化深度调整 0.565122 分组，二者均较大的 58 景成功率 0.948（95% 区间 [0.896, 1.0]）；seed 局部 Y 平移与保持比例 ρ=-0.323……”
- ✅ **期望的通用写法（物理机理清晰、覆盖三类知识、可直接指导新场景抓姿规划）**：

```json
[
  {
    "proposal_id": "P_001",
    "knowledge_level": "tool_family",
    "observed_pattern": "【成功机理】抓取锤子等偏置冲击工具握持段靠近末端（远离冲击功能端的自由端侧）的位置，能够延长挥击旋转半径与有效力臂，在保持稳固握持的前提下产生更大的敲击力与冲击冲量。",
    "grasp_strategy": "在握持段中后段至近末端区域优先选点以增大敲击力臂，同时与最外端自由边缘保持安全余量，确保整个指宽完全落在有效握持段内并能对称闭合。",
    "target_metrics": ["mean_force", "peak_force", "impact_impulse", "hit_count", "task_success"],
    "applicability": ["具有细长握持段与偏置重端的冲击工具", "握持段中后段暴露且两侧具备双指闭合净空"],
    "limitations": ["抓点过于贴近末端最边缘会导致接触面积不足而在高速挥击中脱手；不同质量分布工具的最优力臂比例需结合负载调整。"],
    "confidence": "high",
    "supporting_scene_ids": [19, 91, 124],
    "counterexample_scene_ids": [212]
  },
  {
    "proposal_id": "P_002",
    "knowledge_level": "shared_geometry",
    "observed_pattern": "【成功机理】夹爪沿接近方向充分深入使近端连杆接触握持段后触发欠驱动远端指节内收环抱并贴靠掌面（形成包络抓取），其抗滑移、抗旋转漂移以及连续多次敲击中的持握稳定性显著优于浅层夹持。",
    "grasp_strategy": "将抓取中心对准握持段横截面中线，并在不碰撞支撑台面或立板的前提下适当增加接近深入量，使双指越过截面中心线形成多连杆环抱包络。",
    "target_metrics": ["wrap", "stability", "hold_fraction", "translation_drift_m", "rotation_drift_rad", "recovery_hold", "task_success"],
    "applicability": ["欠驱动双指夹爪抓取柱状或细长握持段", "握持段背侧或下方留有指尖合拢包入空间"],
    "limitations": ["当工具紧贴水平支撑台面且夹爪垂直向下接近时，过度加深会使指尖顶死台面阻碍闭合。"],
    "confidence": "high",
    "supporting_scene_ids": [93, 110, 185],
    "counterexample_scene_ids": [198]
  },
  {
    "proposal_id": "P_003",
    "knowledge_level": "tool_family",
    "observed_pattern": "【失败归因】仅靠指尖浅夹未形成包络、抓取中心横向偏离握持段截面导致单指滑空、或顺着握持段主轴从自由端轴向套入，是导致抬升失败与挥击/敲击中途掉落的主要原因：浅夹与偏心无法平衡重端偏置力矩，轴向套入则缺乏抵抗横向冲击载荷的法向支撑且易撞击端面。",
    "grasp_strategy": "规避沿握持段主轴从端部直插套入的候选姿态，改为横跨握持段主轴从开放侧接近；旋转或平移抓姿后必须复核抓取中心是否仍对准握持段横截面中心，防止单侧指尖擦边浅夹。",
    "target_metrics": ["capture", "lift_success", "grasp_before_swing", "drop", "recovery_hold"],
    "applicability": ["承受偏置重力矩与反复动态冲击载荷的细长柄工具操作"],
    "limitations": ["当工具近竖直放置且周边多侧受限、横向通道狭窄时，需先核查侧向接近的夹爪掌部与指背避障空间。"],
    "confidence": "high",
    "supporting_scene_ids": [45, 61, 83],
    "counterexample_scene_ids": [59]
  },
  {
    "proposal_id": "P_004",
    "knowledge_level": "shared_geometry",
    "observed_pattern": "【场景适抓判据】握持段中后部悬挑架空、斜靠支撑使中段外露、或平放于台面且两侧无立板阻挡的场景适合抓取；反之，握持段紧贴支架立板/内角缝隙、被重端遮挡主接近通道、或平放贴地且候选闭合线要求一指下穿支撑台面的场景不适合直接抓取，强行执行极易因夹爪撞击支撑结构而失败。",
    "grasp_strategy": "根据场景空间约束适配切入方式：平放场景采用平行台面的横向对夹并控制低指高度以防触台；斜靠外露场景优先从开放侧切入并沿载荷平面横夹；紧贴立板内角或近竖直靠板场景必须避开靠板盲区，仅在远离立板侧具备充足指宽和闭合净空时实施抓取。",
    "target_metrics": ["capture", "lift_success", "drop", "task_success"],
    "applicability": ["工具放置于含水平支撑面与垂直立板/转角的工作场景"],
    "limitations": ["单视角 RGB-D 下贴台底面与背板盲区的精确间隙不可直视，紧贴边角场景存在碰撞风险。"],
    "confidence": "high",
    "supporting_scene_ids": [10, 14, 138],
    "counterexample_scene_ids": [122, 130]
  }
]
```

## 三、逐场景评估（`placement_assessments`）
1. 对 `scene_ids` 中每个 `scene_id` 恰好输出一条评价，完整覆盖全部 `expected_scene_count` 个场景。
2. 独立判断以下两项（场景本身适合抓取不代表原最高分候选可直接执行）：
   - **初始场景适抓性 `placement_suitability`（`good` / `conditional` / `poor`）**：结合总览图 RGB-D 与支撑相对位姿，评估细长握持段暴露程度、台面/立板遮挡、接近通道与双指闭合净空。
   - **原始最高分候选可行性 `top_candidate_feasibility`（`feasible` / `conditional` / `infeasible`）**：针对 `planned_top_candidate`（勿用 `planned_actor_grasp` 代替）评估其中心所在区域、接近轴、闭合轴、预抓位置与支撑干涉风险及任务载荷方向协调性。
3. 两项判断分别给出简明物理依据（`placement_reasons`、`candidate_reasons`），输出 `confidence`（`low` / `medium` / `high`），并将单视角遮挡、分辨率或不可见间隙的影响如实记入 `visual_limitations`。
