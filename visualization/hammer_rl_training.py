"""绘制 TensorBoard 中的 SGS 分配、总体及分放置类型的训练指标。"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


METRICS = (
    ("lift_success", 100.0, "Lift success rate (%)"),
    ("valid_strike", 100.0, "At least one successful strike (%)"),
    ("two_hit_success", 100.0, "At least two successful strikes (%)"),
    ("three_hit_completion", 100.0, "Three successful strikes (%)"),
    ("mean_force", 1.0, "Mean successful strike force (N)"),
)
SOURCE_TYPES = {index: f"Source type {index}" for index in range(5)}


def load_metrics(directory, tags):
    metrics = {tag: [] for tag in tags}
    log_dirs = sorted({path.parent for path in directory.rglob("events.out.tfevents.*")})
    for log_dir in log_dirs:
        events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0},
                                  purge_orphaned_data=False).Reload()
        for tag in metrics.keys() & events.Tags()["scalars"]:
            metrics[tag].extend(events.Scalars(tag))
    # 续训产生的重复轮次保留写入时间较晚的记录。
    return {tag: {event.step: event.value for event in sorted(records, key=lambda event: event.wall_time)}
            for tag, records in metrics.items() if records}


def plot_series(axes, values, scale, color, label, smooth):
    steps = sorted(values)
    raw = [values[step] * scale for step in steps]
    if smooth:
        window = 20
        axes.plot(steps, raw, color=color, alpha=0.25, linewidth=0.8, marker=".", markersize=2,
                  label=f"{label} / Raw")
        if len(raw) >= window:
            axes.plot(steps[window - 1:], np.convolve(raw, np.ones(window) / window, mode="valid"),
                      color=color, linewidth=1.8, label=f"{label} / {window}-iteration mean")
    else:
        axes.plot(steps, raw, color=color, marker=".", markersize=2, label=label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True, help="单阶段日志目录或完整实验目录")
    parser.add_argument("--compare-log-dir", type=Path, help="第二组日志目录，用于生成对比图")
    args = parser.parse_args()

    plots = [("sgs_allocation", 100.0, "SGS sampling probability (%)",
              {f"Curriculum/scene_sgs/source_type_{index}_probability": label
               for index, label in SOURCE_TYPES.items()}, False)]
    for name, scale, label in METRICS:
        plots.append((name, scale, label, {f"Episode_Metrics/{name}": "Overall"}, True))
        plots.append((f"{name}_by_source_type", scale, label,
                      {f"Episode_Metrics/source_type_{index}/{name}": source
                       for index, source in SOURCE_TYPES.items()}, True))
    tags = {tag for _, _, _, series, _ in plots for tag in series}
    runs = [(args.log_dir, load_metrics(args.log_dir, tags))]
    if args.compare_log_dir:
        runs.append((args.compare_log_dir, load_metrics(args.compare_log_dir, tags)))
    suffix = "comparison" if args.compare_log_dir else "per_iteration"

    for name, scale, label, series, smooth in plots:
        visible_runs = [(index, directory, metrics) for index, (directory, metrics) in enumerate(runs)
                        if series.keys() & metrics.keys()]
        if not visible_runs:
            continue
        grouped = len(series) > 1
        columns = len(visible_runs) if grouped else 1
        figure, panels = plt.subplots(1, columns, squeeze=False, sharey=True, figsize=(6.4 * columns, 4.8))
        for column, (index, directory, metrics) in enumerate(visible_runs):
            axes = panels[0, column if grouped else 0]
            run_label = f"Run {index + 1}: {directory.name}"
            if grouped and args.compare_log_dir:
                axes.set_title(run_label)
            for series_index, (tag, series_label) in enumerate(series.items()):
                if tag in metrics:
                    color = f"C{series_index if grouped else index}"
                    line_label = run_label if args.compare_log_dir and not grouped else series_label
                    plot_series(axes, metrics[tag], scale, color, line_label, smooth)
        for axes in panels[0]:
            axes.set(xlabel="Training iteration", ylabel=label)
            axes.legend()
        figure.suptitle(label)
        figure.tight_layout()
        figure.savefig(args.log_dir / f"{name}_{suffix}.png")
        plt.close(figure)


if __name__ == "__main__":
    main()
