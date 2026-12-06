"""读取训练 TensorBoard 日志，绘制单组或双组任务指标及 20 轮移动平均线。"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load_metrics(directory):
    metrics = {"task_success": [], "mean_force": []}
    log_dirs = sorted({path.parent for path in directory.rglob("events.out.tfevents.*")})
    for log_dir in log_dirs:
        events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0},
                                  purge_orphaned_data=False).Reload()
        for name in metrics:
            metrics[name].extend(events.Scalars(f"Episode_Metrics/{name}"))
    # 续训产生的重复轮次保留写入时间较晚的记录。
    return {name: {event.step: event.value for event in sorted(records, key=lambda event: event.wall_time)}
            for name, records in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True, help="单阶段日志目录或完整实验目录")
    parser.add_argument("--compare-log-dir", type=Path, help="第二组日志目录；指定后生成两张对比图")
    args = parser.parse_args()

    runs = [(args.log_dir, load_metrics(args.log_dir))]
    if args.compare_log_dir:
        runs.append((args.compare_log_dir, load_metrics(args.compare_log_dir)))
    suffix = "comparison" if args.compare_log_dir else "per_iteration"

    window = 20
    for name, scale, label, metric_color in (
        ("task_success", 100.0, "Task success rate (%)", "tab:blue"),
        ("mean_force", 1.0, "Mean successful strike force (N)", "tab:orange"),
    ):
        figure, axes = plt.subplots()
        for index, (directory, metrics) in enumerate(runs):
            values = metrics[name]
            steps = sorted(values)
            raw = [values[step] * scale for step in steps]
            color = ("tab:blue", "tab:orange")[index] if args.compare_log_dir else metric_color
            prefix = f"Run {index + 1}: {directory.name} / " if args.compare_log_dir else ""
            axes.plot(steps, raw, color=color, alpha=0.25, linewidth=0.8, label=f"{prefix}Raw")
            axes.plot(steps[window - 1:], np.convolve(raw, np.ones(window) / window, mode="valid"),
                      color=color, linewidth=1.8, label=f"{prefix}{window}-iteration moving average")
        axes.set(xlabel="Training iteration", ylabel=label, title=label)
        axes.legend()
        figure.tight_layout()
        figure.savefig(args.log_dir / f"{name}_{suffix}.png")
        plt.close(figure)


if __name__ == "__main__":
    main()
