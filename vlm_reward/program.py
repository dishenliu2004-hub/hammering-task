"""把 VLM 自定义的数学表达式编译成逐环境 Torch 计算图。"""

import ast
from dataclasses import dataclass
import keyword
import math
import operator

import torch
from torch import fx

from .observables import (EVENT_TICKS, MAX_EXPRESSION_NODES, MAX_OBSERVABLES, PHYSICS_DT, PRIMITIVE_RANGES,
                          PRIMITIVES, REDUCES, TIME_REDUCES, finalize, reduce_step)
from .signals import SIGNALS

# 这些函数只做逐元素数值运算。模型定义的算子和指标在每份配方内有各自的名字空间。
MATH = {name: getattr(torch, name) for name in (
    "abs", "sign", "square", "sqrt", "exp", "expm1", "log", "log1p", "log2", "log10",
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
    "sigmoid", "relu", "erf", "erfc", "floor", "ceil", "round", "pow", "hypot",
    "minimum", "maximum", "clamp", "where", "logical_and", "logical_or", "logical_not",
)}
MATH.update(min=torch.minimum, max=torch.maximum)
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
           ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}
BUILTIN_NAMES = set(SIGNALS) | set(PRIMITIVES) | set(MATH) | {"reward"}


def _identifier(name):
    if not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"无效的数学符号 {name!r}")
    return name


def expression_nodes(expression):
    """语法节点数：变量、常量、运算、比较、调用与条件表达式各计 1 个，不计运算符记号与上下文标记。"""
    return sum(isinstance(node, ast.expr) for node in ast.walk(ast.parse(expression, mode="eval").body))


class _Compiler:
    """把同一份配方的若干表达式编译进一张 fx 图；inputs 是图可读取的外部符号。"""

    def __init__(self, recipe, inputs, reserved, device):
        self.graph = fx.Graph()
        self.source = self.graph.placeholder("inputs")
        self.constants = torch.nn.Module()
        self.literals, self.read, self.operators = {}, {}, {}
        self.inputs, self.reserved, self.device = inputs, set(reserved), device
        for op in recipe["operators"]:
            name, params = op["name"], op["parameters"]
            self.define(name)
            if len(set(params)) != len(params):
                raise ValueError(f"{name} 的形参重名")
            self.operators[name] = ([_identifier(p) for p in params], ast.parse(op["expression"], mode="eval").body)

    def define(self, name):
        if _identifier(name) in self.reserved:
            raise ValueError(f"重复定义 {name}")
        self.reserved.add(name)

    def lower(self, node, scope, calls=()):
        graph = self.graph
        if isinstance(node, ast.Name):
            if node.id in scope:
                return scope[node.id]
            if not calls and node.id in self.inputs:
                if node.id not in self.read:
                    self.read[node.id] = graph.call_function(operator.getitem, (self.source, node.id))
                return self.read[node.id]
            raise ValueError(f"未知变量 {node.id}")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            key = (type(node.value), node.value)
            if key not in self.literals:
                attr = f"literal_{len(self.literals)}"
                dtype = torch.bool if isinstance(node.value, bool) else torch.float32
                self.constants.register_buffer(attr, torch.tensor(node.value, dtype=dtype, device=self.device))
                self.literals[key] = graph.get_attr(attr)
            return self.literals[key]
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            func, args = BINARY[type(node.op)], (node.left, node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            func = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: torch.logical_not}[type(node.op)]
            args = (node.operand,)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            func, args = COMPARE[type(node.ops[0])], (node.left, node.comparators[0])
        elif isinstance(node, ast.IfExp):
            func, args = torch.where, (node.test, node.body, node.orelse)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in self.operators:
                params, body = self.operators[name]
                if name in calls or len(params) != len(node.args):
                    raise ValueError(f"算子 {name} 存在递归或实参数量与定义不符")
                local = {p: self.lower(arg, scope, calls) for p, arg in zip(params, node.args)}
                return self.lower(body, local, (*calls, name))
            if name not in MATH:
                raise ValueError(f"未定义算子 {name}")
            func, args = MATH[name], node.args
        else:
            raise ValueError(f"无法计算数学表达式 {ast.unparse(node)}")
        return graph.call_function(func, tuple(self.lower(arg, scope, calls) for arg in args))

    def compile(self, expression, scope):
        return self.lower(ast.parse(expression, mode="eval").body, scope)

    def build(self, output):
        self.graph.output(output)
        return fx.GraphModule(self.constants, self.graph), tuple(self.read)


@dataclass(frozen=True)
class ObservableGroup:
    start: str
    end: str
    indices: tuple
    reduces: tuple
    module: fx.GraphModule
    inputs: tuple


class ObservableProgram:
    """把配方中的 observables 按事件窗口分组，每组编译成一张逐子步计算图。"""

    def __init__(self, recipe, device):
        self.specs = list(recipe.get("observables", []))
        if len(self.specs) > MAX_OBSERVABLES:
            raise ValueError(f"observables 最多 {MAX_OBSERVABLES} 个，当前 {len(self.specs)} 个")
        outputs = set()
        windows = {}
        for index, spec in enumerate(self.specs):
            name = _identifier(spec["name"])
            for symbol in (name, f"{name}_observed"):
                if symbol in BUILTIN_NAMES or symbol in outputs:
                    raise ValueError(f"可观测量 {symbol} 与已有符号重名")
                outputs.add(symbol)
            if spec["reduce"] not in REDUCES:
                raise ValueError(f"{name} 的聚合 {spec['reduce']!r} 不在 reduces 中")
            for key in ("window_start", "window_end"):
                if spec[key] not in EVENT_TICKS:
                    raise ValueError(f"{name} 的 {key} {spec[key]!r} 不在 events 中")
            if EVENT_TICKS[spec["window_start"]] >= EVENT_TICKS[spec["window_end"]]:
                raise ValueError(f"{name} 的窗口 ({spec['window_start']}, {spec['window_end']}] 为空，起点必须早于终点")
            if not math.isfinite(float(spec["default"])):
                raise ValueError(f"{name} 的 default 必须为有限数值")
            nodes = expression_nodes(spec["expression"])
            if nodes > MAX_EXPRESSION_NODES:
                raise ValueError(f"{name} 的表达式有 {nodes} 个语法节点，超过上限 {MAX_EXPRESSION_NODES}")
            windows.setdefault((spec["window_start"], spec["window_end"]), []).append(index)
        self.outputs = outputs
        self.names = tuple(spec["name"] for spec in self.specs)
        self.groups = []
        for (start, end), indices in windows.items():
            compiler = _Compiler(recipe, set(PRIMITIVES), BUILTIN_NAMES | outputs, device)
            values = tuple(compiler.compile(self.specs[i]["expression"], {}) for i in indices)
            module, inputs = compiler.build(values)
            self.groups.append(ObservableGroup(start, end, tuple(indices),
                                               tuple(self.specs[i]["reduce"] for i in indices), module, inputs))


class RewardProgram:
    def __init__(self, recipe, device):
        self.observables = ObservableProgram(recipe, device)
        outputs = self.observables.outputs
        compiler = _Compiler(recipe, set(SIGNALS) | outputs, BUILTIN_NAMES | outputs, device)
        metrics = {}
        for metric in recipe["metrics"]:
            name = metric["name"]
            compiler.define(name)
            metrics[name] = compiler.compile(metric["expression"], metrics)
        total = compiler.compile(recipe["reward"], metrics)
        self.compute, self.input_names = compiler.build((total, metrics))

    def __call__(self, signals):
        total, metrics = self.compute(signals)
        shape = signals["task_success"].shape
        return total.float().expand(shape), {name: value.float().expand(shape) for name, value in metrics.items()}


# ---------------------------------------------------------------------------
# 提交前试算：零值、极值与随机值下，逐子步表达式和整份奖励程序都必须输出有限值。

FLAG_SIGNALS = {"seat_closure", "seat_lift", "lift_success", "task_success", "drop", "hit_1", "hit_2", "hit_3"}


def _signal_range(name, prior):
    if name.endswith("_observed") or name in FLAG_SIGNALS:
        return "flag", 1
    if name == "hit_count":
        return "int", 3
    if name == "max_penetration":
        return "nonneg", 0.1
    if name == "executed_width_m":
        return "between", (0.015, 0.100)
    if name == "handle_radius":
        return "between", (0.008, 0.03)
    if name == "handle_half_length":
        return "between", (0.05, 0.2)
    if name in ("prior_u", "prior_sigma"):
        return "const", prior["u_mean_RL" if name == "prior_u" else "u_sigma_RL"]
    if name.startswith("prior_axis_"):
        return "const", prior["closing_axis_O"]["xyz".index(name[-1])]
    if name.endswith(("_palm_gap", "_center_offset_y")):
        return "nonneg", 0.5
    if name.endswith("_slot_depth_score"):
        return "between", (0.0, 1.0)
    if name.endswith(("_x", "_y", "_z")) or name == "lift_height":
        return "signed", 0.5
    if name.startswith(("hit_time_", "hold_time")):
        return "nonneg", 10.0
    if name.startswith("impulse_"):
        return "nonneg", 100.0
    return "nonneg", 2000.0


def _draw(kind, bound, rows, generator):
    """第 0 行为零（或下界），第 1、2 行为正负极值，其余为跨 4 个数量级的随机值。"""
    if kind == "const":
        return torch.full((rows,), float(bound))
    if kind == "between":
        low, high = bound
        value = low + (high - low) * torch.rand(rows, generator=generator)
        value[0], value[1] = low, high
        return value
    if kind == "flag":
        value = (torch.rand(rows, generator=generator) < 0.5).float()
        value[0], value[1] = 0, 1
        return value
    if kind == "int":
        value = torch.randint(0, int(bound) + 1, (rows,), generator=generator).float()
        value[0], value[1] = 0, bound
        return value
    value = bound * 10 ** (-4 * torch.rand(rows, generator=generator))
    if kind == "signed":
        value = value * torch.where(torch.rand(rows, generator=generator) < 0.5, -1.0, 1.0)
        value[2] = -bound
    value[0], value[1] = 0, bound
    return value


def _primitive_samples(names, rows, generator):
    samples, units = {}, {}
    for name in names:
        kind, bound = PRIMITIVE_RANGES[name]
        if kind == "unit":
            if bound not in units:
                vector = torch.randn((rows, 3), generator=generator)
                units[bound] = vector / vector.norm(dim=-1, keepdim=True)
            samples[name] = units[bound][:, "xyz".index(name[-1])]
        else:
            samples[name] = _draw(kind, bound, rows, generator)
    return samples


def _check_finite(label, value):
    if not torch.isfinite(value).all():
        raise ValueError(f"{label} 在零值、极值或随机输入试算中出现非有限值（NaN/Inf），请对分母、log/sqrt 定义域、"
                         f"指数溢出与未到达阶段做保护")


@torch.no_grad()
def check_recipe(recipe, rows=512, seed=0):
    """构建奖励程序并试算；任何非有限输出都会以 ValueError 拒绝配方。"""
    if recipe["mapping_prior"]["u_sigma_RL"] <= 0:
        raise ValueError("u_sigma_RL 必须为正数")
    program = RewardProgram(recipe, "cpu")
    generator = torch.Generator().manual_seed(seed)
    observables = program.observables
    signals = {name: _draw(*_signal_range(name, recipe["mapping_prior"]), rows, generator) for name in SIGNALS}
    for group in observables.groups:
        window = (EVENT_TICKS[group.end] - EVENT_TICKS[group.start]) * PHYSICS_DT
        values = group.module(_primitive_samples(group.inputs, rows, generator))
        for index, reduce, v in zip(group.indices, group.reduces, values, strict=True):
            spec = observables.specs[index]
            v = v.float().expand(rows)
            _check_finite(f"可观测量 {spec['name']} 的逐子步表达式", v)
            # 按聚合语义构造回合级读数：先用两条子步样本走一遍真实的累加逻辑，再按窗口长度放大累计型聚合。
            if reduce in TIME_REDUCES:
                result = window * torch.rand(rows, generator=generator)
            else:
                zero = torch.zeros(rows)
                value, aux = reduce_step(reduce, zero, zero, zero, v, zero, PHYSICS_DT)
                value, aux = reduce_step(reduce, value, aux, torch.ones(rows), v.roll(1), zero, PHYSICS_DT)
                scale = {"sum": window / PHYSICS_DT / 2, "integral": window / PHYSICS_DT / 2}.get(reduce, 1.0)
                result, _ = finalize(reduce, value * scale, aux, torch.ones(rows), float(spec["default"]))
            observed = (torch.rand(rows, generator=generator) < 0.8)
            observed[0] = False
            signals[spec["name"]] = torch.where(observed, result, float(spec["default"]))
            signals[f"{spec['name']}_observed"] = observed.float()
    total, metrics = program(signals)
    for name, value in metrics.items():
        _check_finite(f"指标 {name}", value)
    _check_finite("reward", total)
    return program


def program_reward(env):
    grasp = env.action_manager.get_term("grasp")
    vlm = grasp.vlm_signals
    signals = vlm.read(grasp)
    total, metrics = vlm.program(signals)
    vlm.total = total
    if not env.cfg.curriculum:
        vlm.diagnostics = {
            **{f"vlm_signal_{k}": signals[k] for k in vlm.program.input_names if k in SIGNALS},
            **{f"vlm_obs_{k}": signals[k] for k in vlm.program.observables.names},
            **{f"vlm_metric_{k}": value for k, value in metrics.items()},
        }
    return total


def last_reward(env):
    return env.action_manager.get_term("grasp").vlm_signals.total
