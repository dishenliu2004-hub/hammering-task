"""训练和评估共用的物理测量与评估汇总。"""

import csv

EVALUATION_RATES = ("lift_success", "grasp_before_swing", "valid_strike", "task_success")


def measured_value(env, name):
    return env.action_manager.get_term("grasp").values[name]


def mean_strike_force(values):
    """三次窗口力之和除以成功敲击总数；零次成功时为 NaN。"""
    return sum(values[f"strike_force_{i}"].sum() for i in (1, 2, 3)) / values["hit_count"].sum()


def evaluation_summary(mode, values):
    rates = {f"{name}_percent": values[name].mean() * 100.0 for name in EVALUATION_RATES}
    return {
        "mode": mode,
        "scenes": len(values["scene_id"]),
        **rates,
        "mean_force_N": mean_strike_force(values),
    }


def write_evaluation_csv(path, summaries):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
