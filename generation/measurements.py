"""训练日志和评估共用的物理测量。"""


def measured_value(env, name):
    return env.action_manager.get_term("grasp").values[name]


def mean_strike_force(values):
    """三次窗口力之和除以成功敲击总数；零次成功时为 NaN。"""
    return sum(values[f"strike_force_{i}"].sum() for i in (1, 2, 3)) / values["hit_count"].sum()
