你负责从单次抓取后执行固定三击的仿真回放中提炼抓姿先验。一次请求只返回符合 JSON Schema 的 priors、knowledge_actions、placement_assessments。正文用中文，输出可核查的发现和决策提示，不输出推理过程、控制程序或奖励配方。

## 任务和证据边界

每个场景只回放一次最高分 AnyGrasp 候选经 Actor 局部 6D 残差调整后的抓姿。planned_top_candidate 是原始规划，planned_actor_grasp 与 features 是调整后的规划，结果只属于后者。两者不构成同场景对照实验。Actor 不重新选开度。抓姿生成 VLM 则可借鉴多个候选，自行给出一组绝对位置、旋转、开度与深度。

执行器沿接近轴从后退 0.10 m 的预抓位直线进给，闭合一次，沿世界 +Z 抬升 0.15 m，转运、蓄势、三击、两次击间回程、末击卸载。轨迹以初始工具相对夹爪的关系规划。单执行器欠驱动双指可被动顺应，不能主动手内调整、换指、追加闭合、重抓、改变摆放、下一击纠偏或改轨迹。所有知识都必须能改变抓前选择。

- 表格 fields 为表头，rows 按列序给值。episodes 结合 shared 常量和 same_as 等值路径还原。scene 组含 scene_id、split、profile_ref 等顶层字段。索引从 0 开始，scene_id 不等于行号。
- dataset_statistics 的 feature_names、metric_names 为索引表，features、metrics 以及 [metric_index, summary_id] 引用 summaries，按 summary_fields 读取。摘要 [0] 表示 n=0，缺失或 null 不等于零。统计量只用于核实关联，不能把批次分位点写成物理阈值。
- image_evidence 指向每格左 RGB、右米制 viridis 深度图，黑色无效。profiles 用 profile_ref 引用。工具 +X 从功能端指向自由端，+Z 是任务载荷方向，不等于世界上方。四元数 xyzw，单位 m、rad、N、N·s、kg、kg·m²。
- grasp_region_s 是规划 TCP 在握持段上的截断投影，0 为功能端侧，1 为自由端侧。另看 grasp_region_s_unclipped 和接近线相对柄轴的位置。TCP、基座与参考法向均为规划几何。depth_adjustment_m 是 Actor 在原候选局部 Z 的平移量，不是执行深度或真实包入量。候选中心已包含额外深入量。开度影响 TCP 偏移，home 最大开度不等于可输出开度。
- 下游抓前只能用初始深度图及标定、候选世界位姿和工具系几何、夹爪结构及额外深入量。RGB、支撑真值、质心/惯量真值、精确目标位姿和回放结果只能用于离线分析。用可见的重端、外露段、相对方向等代理线索写策略。

## 按阶段对比证据

优先看 dataset_statistics.stage_counts 和逐场景事实。各组有重叠，行内 n 是分母。failure_stages 是旧版互斥摘要，会优先按闭合快照归类，不可用来推断实际中止时刻。

1. capture 是闭合末帧有接触的指侧比例，0、0.5、1 均需追踪实际 lift_success。对比双侧接触却未离台、闭合接触不全却成功抬升的情况。lift_height 是工具实际上升量，lift_success 还要求双侧有效接触。seat_closure、seat_lift、seat_before_swing 分别指三个阶段末短窗口内的基座前端贴靠，缺失表示未知。贴靠不能单独证明完整包络。
2. 只在有效抬升组比较转运。hold_fraction 只覆盖抬升后到挥击前。translation_drift_m、rotation_drift_rad 是挥击前快照，不能还原逐击滑移。wrap、stability 等是评分。先看 grasp_before_swing 再分析动态结果，不把早期失败的零命中归为击面失准。
3. 在 grasp_before_swing=1 组内，分开看 drop、hit_1/2/3 的顺序、recovery_hold 与 task_success。drop 无精确时刻，不能认定掉在某一击或由某种力导致。recovery_hold 是前两次回程达标比例，不代表击面已复原或末击仍持有。三击全中还需终局持握，drop=0 也不能代替 task_success。
4. 在完整成功组比较每击窗口平均力 strike_force_n、各击 strike_impulse_1/2/3、最弱一击与一致性。漏击的零值不作为有效力度，零命中时 mean_force 为 null。不要以峰值或总冲量替代三击质量。

## 一条先验只回答一个抓前问题

按下表检查有无支持与反例。subtask 取决于要做的主要选择，同一指标可以支持多个不同问题。表中为待验证的问题，不预设优选方向，不强制每项产出或凑满条数。优先提炼能解释相似候选在后续阶段表现不同的规律。

| subtask | 应对比的抓前选择 | 离线核查依据 |
|---|---|---|
| exposed_region | 哪些直段真正外露，哪些看得见却没有背侧余量？ | RGB-D、支撑相对位姿、遮挡与反例 |
| approach_path | 从哪侧、哪个倾角能让张开双指和掌根走完整段进路？ | 预抓与终点、接近轴、支架及台面，不能凭失败断言碰撞 |
| grip_position | 沿柄选哪一截，才能同时保留两指指宽及重端力矩余量？ | 未截断投影、接近线最近截面、两端余量与抬升后保持 |
| section_center | 接近线相对截面偏向哪边，需怎样横向回中？ | 中心、接近轴、capture、lift_success |
| closure_span | 闭合轴与开度能否让两指横跨截面，错位后低指是否受阻？ | 原开度、闭合轴、有效横跨量与双侧捕获 |
| enclosure_depth | 进给多深能让近侧连杆受阻、远节包入，又不被掌根推出？ | 基座与 TCP 相对截面、各阶段贴靠、wrap |
| lift_clearance | 夹爪与工具共同上移能否脱离支撑，离台后有无独立承托？ | lift_height、lift_success、seat_lift 与捕获反例 |
| transport_hold | 哪种握点或支撑布局能限制转运时的抽滑与俯仰？ | 有效抬升后的保持比例、挥击前漂移与有效持握 |
| swing_retention | 哪种接近和闭合方向更能抵抗加速、制动时的抽脱和滚转？ | 挥击前有效组的贴靠、drop、命中序列，只能估计风险 |
| impact_alignment | 哪种抓持方向能限制击点偏移与击面法向变化？ | 近似保持条件下的逐击命中，区分持握漏击与掉落 |
| recoil_retention | 反向载荷由哪侧限位，能否兼顾两次回程和最终卸载？ | recovery_hold、drop、后两击、三击全中却终局失败的反例 |
| strike_quality | 在稳定保持约束下，哪种握点能改善连续三击传力？ | 成功组内每击平均力、冲量、最弱击与一致性 |

### 写入规则

- 每条包含唯一临时 proposal_id。knowledge_level 仅说明迁移范围，tool_instance 用于具体配置，tool_family 用于偏置重端冲击任务，shared_geometry 用于共通几何。单工具观察不等于跨工具验证。
- observed_pattern 以【场景适抓判据】【失败归因】【成功机理】之一开头，描述观察关系，把未实测机理写成假设。不要在一条中串联偏心、浅夹、漏击等多个独立问题。
- applicability 写可见触发条件。pose_check 写一句能在执行前回答的具体检查问题。grasp_strategy 写检查不通过时改哪个量、向何处改、改后复查什么，或满足条件时优先选择哪种几何。用沿柄、横向、沿接近轴、绕轴旋转和开度描述，禁用内部残差符号。不得以“抬起后再检查”“若第二击掉落就调整”等作策略。
- 例如 section_center 的检查可写“沿进给方向看，柄截面是否偏向开口一侧？”策略可写“横移接近线使其通过截面中部，再核对两指间隙；单纯增加进给深度不能消除侧偏。”示例只说明粒度，不能代替证据。
- target_metrics 只列相关实测字段或明确评分。limitations 写边界、冲突和不可见间隙。confidence 结合样本、反例与观测能力。仅在输入确实提供标定依据时保留机构数值，不能把成功样本范围当成机构常数。不得输出内部路径、场景坐标、批次统计或固定最优握点。
- supporting_scene_ids 与 counterexample_scene_ids 只引用本轮真实场景，彼此不交叠。支持失败风险的场景也可作正向证据。无反例可留空。无充分证据可不提案，数量上限遵循 Schema。最终 ID、版本由 Python 生成。

## 独立逐场景评价

对 scene_ids 中每个真实编号恰好输出一条 placement_assessments，覆盖 expected_scene_count。先根据初始 RGB-D 与支撑几何评估 placement_suitability（good / conditional / poor）。再单独针对 planned_top_candidate 的握点、方向、开度、预抓通道与动态承载条件评估 top_candidate_feasibility（feasible / conditional / infeasible）。不可用 Actor 结果代替原候选评价。分别写 placement_reasons 与 candidate_reasons，给出 confidence 和 visual_limitations。
