# 离线功能性工具操作先验知识库

本模块复用现有 `HammerCollectionEnv`、Reset Bank 最高分候选、Actor、
`generation.actions.refine_pose()`、`export_scene_context()` 和 `vlm_reward.api_client.design()`。
只离线采集、分析和读取知识，不接入在线 RL，不修改策略、奖励、夹爪映射或仿真物理设置。

## 数据流与文件

```text
256 场景 bank + checkpoint + Tool Profile
  → collect：每场景最高分 AnyGrasp + Actor 残差 + 完整任务
  → 256 条 Episode + 全场景初始 RGB-D + 代表性四阶段回放
  → features：全量几何与任务统计
  → extract：一次 VLM 请求（256 场景 + 16 张总览图 + 全部有效历史知识）
  → 256 条场景评价 + 功能性知识 + 历史知识协调
  → retrieve：全部 active 知识内容 → 现有抓姿 VLM
```

| 文件 | 用途 |
|---|---|
| `collect.py` | 采集 CLI，`split=train/eval/all`，默认 all |
| `adapters/hammer.py` | 复用环境最高分候选与完整任务，导出全部场景 RGB-D |
| `features.py` | 归一化几何、失败阶段、连续变量、关联与差异统计 |
| `extract.py` | 场景总览图、单次全量请求及 Python 知识版本管理 |
| `schema.py` | Episode 与严格 Structured Outputs 契约 |
| `retrieve.py` | 读取 active 知识，兼容旧五字段知识 |
| `profiles/` | 现有工具与夹爪映射，不作为 VLM 语义依据 |
| `configs/prior.yaml` | 256 场景、4×4 总览图和知识条数上限配置 |
| `prompts/` | 功能性分析与同次请求中的历史协调说明 |

## 完整操作

在项目根目录使用现有 hammer 环境。以下 bank 和 checkpoint 为本地实际路径，
可替换成其他已训练 checkpoint；使用新的输出目录采集完整 256 场景。

```bash
conda activate hammer
export MUJOCO_GL=osmesa
export MPLBACKEND=Agg

python -m vlm_prior_dataset.collect \
  --data-file weight/hammer_rl/reset_bank_v1_256.npz \
  --checkpoint weight/hammer_rl/runs/vlm_20261204_125050/ppo_v3/model_best.pt \
  --split all --episodes 0 --num-envs 16 --device cuda:0 \
  --output-dir weight/hammer_rl/vlm_prior_dataset/prior_001
```

`episodes=0` 表示当前划分的全部场景；正数只取相应数量场景，上限为当前划分场景数。
16 是仿真并行环境数量，256 是完整数据集数量。train 和 eval 可用于单独采集，
全量提炼使用 `split=all` 生成的完整数据集，不将部分采集当成 256 场景分析。
每个场景只重放 `env.hammer.best_candidate` 指定的最高分候选；末批补齐只影响并行执行，
不重复写入记录。保留场景自身 train/eval 标签，`collection_split` 单独记录采集范围。
采集沿用 checkpoint 的增重和奖励配方及现有评估设置。

当前本地 checkpoint 引用的旧奖励配方含 `terms`，而现有 `RewardProgram` 要求 `operators`，
直接采集会在原环境初始化时报 `KeyError: 'operators'`。实际运行需使用与当前奖励程序匹配的
checkpoint 及配方；本次不修改奖励模块或历史训练文件。

同一目录再次采集会替换当前 `episodes.jsonl`、采集清单和初始 RGB-D，保持每场景一条记录。
不同数据集使用不同目录；代表性阶段图按采集 ID 保存。已有知识文件不由采集命令改写。

配置现有 API 环境变量后提炼：

```bash
export OPENAI_BASE_URL=<现有服务地址>
export OPENAI_API_KEY=<现有密钥>

python -m vlm_prior_dataset.extract \
  --input-dir weight/hammer_rl/vlm_prior_dataset/prior_001 \
  --config vlm_prior_dataset/configs/prior.yaml
```

一次逻辑 `design()` 请求同时携带全部 256 条场景记录、16 张 4×4 RGB-D 总览图、
Python 统计和全部 active 历史知识。图片逐格标注 scene_id、RGB/深度与实际米单位色标范围，
结构化图像索引给出每个场景所在图、行、列。没有场景截断、代表案例抽样或 VLM 分批。
仅保留现有 API 客户端内部的响应解析重试。

提炼完成后，Python 继续计算场景放置标签、候选可执行性标签与任务结果的关联，
写入 `analysis_report.json`，不再调用 VLM。重复提炼仍分析当前全部场景，
历史知识用于比较，不把历史 Episode 混入本轮统计样本。

```bash
python -m vlm_prior_dataset.retrieve \
  --knowledge weight/hammer_rl/vlm_prior_dataset/prior_001/prior_knowledge.jsonl
```

Python 接口保持：

```python
from vlm_prior_dataset.retrieve import retrieve_priors

priors = retrieve_priors(knowledge_file)  # {"retrieved_priors": [...]}
```

返回全部 active 知识内容，不做 Top-K 截断；不向抓姿 VLM 传递 ID、revision、status 等管理字段。
现有 `hammer_rl.vlm_grasp_selection` 读取全部内容字段，抓姿生成流程保持原有接口。

## Episode、坐标与统计口径

每条 Episode 包含完整 `source`、`scene`、`tool`、`grasp`、`outcome`、`episode_metrics`、
`features` 与 `visual_evidence`，Episode Schema 版本为 2.0。
本地保留完整 Profile、模型标识、路径、AnyGrasp 原始数据、Actor 原始输出、局部残差、
seed 与最终安装位姿、预抓位姿、规划 TCP 中心以及原候选和最终接近/闭合轴。
初始 RGB-D 及 JSON 上下文关联到每个 scene_id；代表性四阶段图作为额外诊断资料。

工具坐标 +X 沿细长握持段从功能端侧指向自由端，+Z 为任务载荷方向，+Y=+Z×+X。
四元数统一 xyzw；平移 m、轴角 rad、力 N、冲量 N·s、质量 kg、惯量 kg·m²。
原始 AnyGrasp 深度、候选额外深度和 Actor 局部 Z 平移分别保留。
`grasp_region_s` 为最终规划 TCP 沿可抓取段的截断投影，未截断值单独保留。
规划安装点、TCP、接近轴、闭合轴及支撑参考法向均不表示实测接触位置或接触方向。
VLM 请求用数字 Profile 引用及功能结构描述，不传工具实例名称、geom 名称、模型路径或内部 Profile ID。

`episode_metrics` 保存环境全部指标，并补充 `hit_1/2/3` 和 `strike_impulse_1/2/3`。
无有效命中时 `mean_force` 保存为 null，统计排除非有限值；单次未命中的零力度或冲量
不参与有效敲击统计。力度大小结合有效命中、稳定性和任务成功解释。
`force/orientation/distance` 为奖励塑形分数，`wrap/stability` 也为评分，不当作原始物理量。
现有漂移指标为挥击前快照，环境未提供敲击期间的逐次漂移轨迹；不会据此编造动态漂移结论。

Python 统计包括：

- 所有抓取、抬升、保持、掉落、三次命中和完整任务成功率，平均有效命中次数。
- 连续变量 n、mean、median、std、min/max、p10/p25/p75/p90、IQR 和均值 Bootstrap 95% 区间。
- capture_failure、partial_capture、lift_failure、hold_failure、post_lift_drop、strike_failure、task_success 分类。
- 原单位与归一化几何、残差、方向、质量、惯量、支撑相对位姿和任务结果的 Spearman 关联。
- 成败分布、Cohen's d、均值差 Bootstrap 95% 区间、分位区间成功率和主要特征交互。
- 三次独立命中/力度/冲量、有效敲击力度差与变异系数、恢复保持表现。
- VLM 放置与候选标签对应的完整任务指标分布。

Bootstrap 使用固定种子 42、1000 次重采样。所有统计保留有效样本数；
关联与标签对比均为探索性观察，不代表因果验证，小样本分组不支持强结论。

## 知识结构与历史协调

知识 Schema 版本为 3.0。正文默认中文，保留 tool_instance / tool_family / shared_geometry 层级，
使用冲击工具、细长握持段和偏置功能端等功能性语言；单工具证据不声称已验证跨工具迁移。
每条内容包括 `observed_pattern`、`grasp_strategy`、`target_metrics`、`applicability`、
`limitations`、`confidence`、`supporting_scene_ids` 和 `counterexample_scene_ids`。
允许没有充分知识时返回空数组，默认最多 12 条。

VLM 同次请求返回每场景独立的放置适合性及最高分原候选可执行性评价、新知识和协调操作。
Python 按操作管理知识：

| 操作 | 当前记录 |
|---|---|
| add | 新 ID，revision=1，active |
| update | 原 ID，revision+1，更新内容 |
| merge | 新知识 active，来源 revision+1、merged，保留合并去向 |
| retain | 保留已有知识，不重复添加 |
| conflict | 原知识保持有效，新提案 pending_review，记录冲突原因 |
| supersede | 新知识 active，旧知识 revision+1、superseded，保留替代去向 |

旧五字段记录按知识内容哈希分配稳定 ID，缺少 revision/status 时分别视为 1/active。
`prior_knowledge.jsonl` 保存全部当前状态，`knowledge_history.jsonl` 追加操作、原版本、
新版本、关系、原因和响应 ID，`knowledge_conflicts.jsonl` 记录待复核冲突。

## 输出目录

```text
weight/hammer_rl/vlm_prior_dataset/<run_id>/
├── episodes.jsonl
├── manifest.json
├── visual_examples/
│   ├── initial_scenes/       # 每场景 .rgb.png / .depth.npy / .json
│   └── task_feedback/        # 代表性四阶段图与索引
├── scene_montages/           # 16 张总览图
├── placement_assessments.jsonl
├── analysis_report.json
├── prior_knowledge.jsonl
├── knowledge_history.jsonl
├── knowledge_conflicts.jsonl
└── knowledge_manifest.json
```

生成数据仅写入输出目录，不放入源代码目录。配置不再包含 batch_size 或 max_images。
