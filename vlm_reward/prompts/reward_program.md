## 奖励程序接口

`signals` 给出可读取的物理测量、阶段和单位。每个符号代表当前回合的一个数值（0/1 信号同样可参与算术运算）。输入中的 `math_functions` 为逐元素基础数学函数，可用于自由构建任意数学算子与回报结构。

- `operators`：自定义函数数组，每项含 `name`、`parameters`（形参名数组）和 `expression`（数学表达式字符串）。可引用形参、数值常量及已定义的其他函数（不可递归，须可展开为有限计算），也可为空数组。
- `metrics`：自定义中间诊断指标数组，每项含 `name` 和 `expression`，按定义顺序可引用 `signals`、前序 `metrics` 与 `operators`，评估时会自动逐回合记录以便后续轮次分析，也可为空数组。按定义顺序还可引用 `observables` 定义的可观测量及其 `*_observed`。自定义算子与指标名须为合法独立标识符，不与 `signals`、`primitives`、`observables`、`math_functions` 或 `reward` 重名。
- `reward`：最终逐回合标量回报表达式。语法采用标准 Python 数学表达式：括号、`+ - * / % **`、单次比较、位置参数函数调用以及条件表达式 `x if condition else y`。布尔组合使用 `logical_and`、`logical_or`、`logical_not`；`where(cond, a, b)` 条件使用比较或布尔表达式；`min(a, b)` 与 `max(a, b)` 均接受两个参数（多元可嵌套）；`clamp(x, low, high)` 接受三个位置参数。
- 在满足上述语法且对零命中、抬升失败、提前脱手、未到达阶段（对应阶段 `*_observed` 为 0）及分母趋零等边界情况始终输出有限数值的前提下，奖励函数的数学形式、阶段取舍、非线性关系与权重尺度完全开放，鼓励自由探索。

## 自定义可观测量 `observables`

`signals` 是系统预先汇总的回合级测量。如果它们不足以刻画你的物理假设，可以基于 `primitives`（逐物理子步读数，子步长见 `observable_limits.physics_dt_s`）自定义新的回合级可观测量，数量不超过 `observable_limits.max_observables`。每项包含：

- `name`：合法独立标识符，不与 `signals`、`primitives`、`math_functions`、`operators`、`metrics`、`reward` 或其他可观测量重名。系统会同时生成 `<name>_observed`：窗口内至少累计到一个有效子步时为 1，否则为 0。
- `expression`：逐子步数学表达式，语法与 `reward` 相同，只能引用 `primitives`、数值常量、`math_functions` 和 `operators`，不能引用 `signals`、`metrics` 或其他可观测量。语法节点数不超过 `observable_limits.max_expression_nodes`。
- `window_start` / `window_end`：取自 `events`，窗口为左开右闭区间 `(start, end]`，起点必须早于终点。
- `reduce`：取自 `reduces`，表示如何在窗口内把逐子步值聚合成一个回合级数值。时间类聚合以窗口起点为零点。
- `default`：窗口内没有累计到有效子步时的取值，例如训练中抬升失败或脱手导致回合提前结束，或者 `first_true_time` 的条件从未成立。

只有 `alive = 1` 的子步会被累计，口径与 `*_observed` 一致；非有限的子步值会被截断为有限数。定义后，`metrics` 与 `reward` 可以像引用 `signals` 一样引用 `<name>` 和 `<name>_observed`；评估反馈中记录为 `vlm_obs_<name>`。不需要时提交空数组。

系统收到程序后，会用零值、正负极值和跨数量级的随机输入，对每个逐子步表达式和整份奖励程序进行试算，出现 NaN 或 Inf 的程序会被拒绝。
