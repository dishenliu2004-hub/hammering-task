"""把 VLM 自定义的数学表达式编译成逐环境 Torch 计算图。"""

import ast
import keyword
import operator

import torch
from torch import fx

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


class RewardProgram:
    def __init__(self, recipe, device):
        graph = fx.Graph()
        inputs = graph.placeholder("signals")
        constants = torch.nn.Module()
        literals = {}
        signals = {}
        operators = {}
        metrics = {}
        reserved = set(SIGNALS) | set(MATH) | {"reward"}

        def identifier(name):
            if not name.isidentifier() or keyword.iskeyword(name):
                raise ValueError(f"无效的数学符号 {name!r}")
            return name

        def define(name):
            if identifier(name) in reserved:
                raise ValueError(f"重复定义 {name}")
            reserved.add(name)

        for op in recipe["operators"]:
            name, params = op["name"], op["parameters"]
            define(name)
            if len(set(params)) != len(params):
                raise ValueError(f"{name} 的形参重名")
            operators[name] = ([identifier(p) for p in params], ast.parse(op["expression"], mode="eval").body)

        def lower(node, scope, calls=()):
            if isinstance(node, ast.Name):
                if node.id in scope:
                    return scope[node.id]
                if not calls and node.id in SIGNALS:
                    if node.id not in signals:
                        signals[node.id] = graph.call_function(operator.getitem, (inputs, node.id))
                    return signals[node.id]
                raise ValueError(f"未知变量 {node.id}")
            if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
                key = (type(node.value), node.value)
                if key not in literals:
                    attr = f"literal_{len(literals)}"
                    dtype = torch.bool if isinstance(node.value, bool) else torch.float32
                    constants.register_buffer(attr, torch.tensor(node.value, dtype=dtype, device=device))
                    literals[key] = graph.get_attr(attr)
                return literals[key]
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
                if name in operators:
                    params, body = operators[name]
                    if name in calls or len(params) != len(node.args):
                        raise ValueError(f"算子 {name} 存在递归或实参数量与定义不符")
                    local = {p: lower(arg, scope, calls) for p, arg in zip(params, node.args)}
                    return lower(body, local, (*calls, name))
                if name not in MATH:
                    raise ValueError(f"未定义算子 {name}")
                func, args = MATH[name], node.args
            else:
                raise ValueError(f"无法计算数学表达式 {ast.unparse(node)}")
            return graph.call_function(func, tuple(lower(arg, scope, calls) for arg in args))

        for metric in recipe["metrics"]:
            name = metric["name"]
            define(name)
            metrics[name] = lower(ast.parse(metric["expression"], mode="eval").body, metrics)
        total = lower(ast.parse(recipe["reward"], mode="eval").body, metrics)
        graph.output((total, metrics))
        self.compute = fx.GraphModule(constants, graph)
        self.input_names = tuple(signals)

    def __call__(self, signals):
        total, metrics = self.compute(signals)
        shape = signals["task_success"].shape
        return total.float().expand(shape), {name: value.float().expand(shape) for name, value in metrics.items()}


def program_reward(env):
    grasp = env.action_manager.get_term("grasp")
    signals = grasp.vlm_signals.read(grasp)
    total, metrics = grasp.vlm_signals.program(signals)
    grasp.vlm_signals.total = total
    if not env.cfg.curriculum:
        grasp.vlm_signals.diagnostics = {
            **{f"vlm_signal_{k}": signals[k] for k in grasp.vlm_signals.program.input_names},
            **{f"vlm_metric_{k}": value for k, value in metrics.items()},
        }
    return total


def last_reward(env):
    return env.action_manager.get_term("grasp").vlm_signals.total
