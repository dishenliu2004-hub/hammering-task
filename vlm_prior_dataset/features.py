"""通用几何特征与完整任务的离线统计；成功判据沿用环境。"""

from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from vlm_reward.rgbd_context import PC_FEATURE_FIELDS


def pose(position, rotation):
    return dict(position_m=np.asarray(position).tolist(), quaternion_xyzw=rotation.as_quat().tolist())


def relative_pose(reference, target):
    rotation = Rotation.from_quat(reference["quaternion_xyzw"])
    return pose(rotation.inv().apply(np.subtract(target["position_m"], reference["position_m"])),
                rotation.inv() * Rotation.from_quat(target["quaternion_xyzw"]))


def extract_features(episode, profile):
    geometry = episode["tool"]["geometry_features"]
    frame = episode["tool"]["tool_frame"]
    grasp, scene = episode["grasp"], episode["scene"]
    tool_in_support = scene["tool_pose_in_support_frame"]
    rotation = Rotation.from_quat(tool_in_support["quaternion_xyzw"])
    normal = np.asarray(profile["support_frame"]["normal_local"], dtype=float)
    normal /= np.linalg.norm(normal)
    axis = np.asarray(frame["graspable_axis_tool"])
    load = np.asarray(frame["task_load_axis_tool"])
    length, width = geometry["graspable_length_m"], geometry["graspable_width_m"]
    start = np.asarray(frame["graspable_segment_start"])
    end = np.asarray(frame["graspable_segment_end"])
    segment = end - start
    center = np.asarray(grasp["planned_grasp_center_tool_m"])
    s = float(np.dot(center - start, segment) / np.dot(segment, segment))
    depth = grasp["delta_translation_local_m"][2]
    functional = np.asarray(geometry["functional_end_center_tool_m"])

    def support_angle(direction):
        return float(np.degrees(np.arccos(np.clip(abs(np.dot(rotation.apply(direction), normal)), 0, 1))))

    axis_angle = support_angle(axis)
    axis_support = rotation.apply(axis)
    approach = rotation.apply(grasp["approach_axis_tool"])
    side = np.cross(normal, axis_support)
    # 近竖直时底板法向与柄轴无法确定稳定的侧向。
    side_alignment = None if axis_angle < 10 else float((approach @ side) ** 2 / (side @ side))

    return dict(
        graspable_length_m=length, graspable_width_m=width,
        graspable_aspect_ratio=length / width,
        width_to_gripper_aperture=width / geometry["gripper_max_aperture_m"],
        functional_end_offset_normalized=float(np.linalg.norm(functional - start) / length),
        tool_pose_in_support_frame=tool_in_support,
        graspable_axis_support_angle_deg=axis_angle,
        task_load_axis_support_angle_deg=support_angle(load),
        support_normal_tool=rotation.inv().apply(normal).tolist(),
        approach_axis_support=approach.tolist(), approach_side_alignment=side_alignment,
        graspable_axis_support=axis_support.tolist(),
        task_load_axis_support=rotation.apply(load).tolist(),
        tool_position_support_normalized=(np.asarray(tool_in_support["position_m"]) / length).tolist(),
        grasp_region_s=float(np.clip(s, 0, 1)), grasp_region_s_unclipped=s,
        approach_axis_tool=grasp["approach_axis_tool"], closing_axis_tool=grasp["closing_axis_tool"],
        depth_adjustment_m=depth,
        depth_adjustment_normalized=depth / geometry["depth_reference_m"],
        translation_delta_local_m=grasp["delta_translation_local_m"],
        rotation_delta_local_rad=grasp["delta_rotation_axis_angle_local_rad"],
        tool_mass_kg=geometry["tool_mass_kg"], tool_inertia=geometry["tool_inertia_kg_m2"],
        load_direction_tool=load.tolist(),
        grasp_to_functional_end_distance=float(np.linalg.norm(center - functional)),
        grasp_to_functional_end_distance_normalized=float(np.linalg.norm(center - functional) / length),
        grasp_to_center_of_mass_distance_normalized=float(
            np.linalg.norm(center - geometry["center_of_mass_tool_m"]) / length),
    )


def outcome_category(episode):
    result = episode["outcome"]
    if result["task_success"]:
        return "task_success"
    if result["capture"] == 0:
        return "capture_failure"
    if result["capture"] < 1:
        return "partial_capture"
    if not result["lift_success"]:
        return "lift_failure"
    if result["drop"]:
        return "post_lift_drop"
    if not result["grasp_before_swing"]:
        return "hold_failure"
    return "strike_failure"


NORMALIZED_GEOMETRY = ("graspable_aspect_ratio", "width_to_gripper_aperture",
                       "functional_end_offset_normalized")
GRASP_METRICS = ("capture", "lift_success", "grasp_before_swing", "hold_fraction", "wrap", "stability",
                 "translation_drift_m", "rotation_drift_rad", "drop", "max_penetration")
STRIKE_METRICS = ("hit_progress", "hit_count", "mean_force", "peak_force", "impact_impulse",
                  "recovery_hold", "task_success")
FEATURE_FIELDS = (*NORMALIZED_GEOMETRY, "grasp_region_s", "grasp_region_s_unclipped",
                  "approach_axis_tool", "closing_axis_tool", "depth_adjustment_normalized",
                  "translation_delta_local_m", "rotation_delta_local_rad",
                  "grasp_to_functional_end_distance", "grasp_to_functional_end_distance_normalized",
                  "grasp_to_center_of_mass_distance_normalized", "tool_mass_kg", "tool_inertia",
                  "tool_position_support_normalized", "graspable_axis_support_angle_deg",
                  "task_load_axis_support_angle_deg", "approach_side_alignment", *PC_FEATURE_FIELDS)


def _summary(values, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return dict(n=0)
    p10, p25, median, p75, p90 = np.quantile(values, [.1, .25, .5, .75, .9])
    means = rng.choice(values, size=(1000, n)).mean(axis=1)
    return dict(n=n, mean=float(values.mean()), median=float(median), std=float(values.std()),
                min=float(values.min()), max=float(values.max()), p10=float(p10), p25=float(p25),
                p75=float(p75), p90=float(p90), iqr=float(p75 - p25),
                mean_ci95=np.quantile(means, [.025, .975]).tolist())


def _metric_columns(episodes):
    columns = {key: np.asarray([episode["outcome"][key] if key in episode["outcome"] else
                               episode["episode_metrics"][key] for episode in episodes], dtype=float)
               for key in (*GRASP_METRICS, *STRIKE_METRICS)}
    columns["capture_success"] = (columns["capture"] == 1).astype(float)
    columns["three_hit_completion"] = (columns["hit_count"] == 3).astype(float)
    for strike in (1, 2, 3):
        hit = np.asarray([episode["episode_metrics"][f"hit_{strike}"] for episode in episodes], dtype=float)
        columns[f"hit_{strike}"] = hit
        for field in (f"strike_force_{strike}", f"strike_impulse_{strike}"):
            values = np.asarray([episode["episode_metrics"][field] for episode in episodes], dtype=float)
            columns[field] = np.where(hit == 1, values, np.nan)
    for field in ("mean_force", "peak_force", "impact_impulse"):
        columns[field] = np.where(columns["hit_count"] > 0, columns[field], np.nan)
    forces = np.stack([columns[f"strike_force_{i}"] for i in (1, 2, 3)], axis=1)
    for first, second in ((1, 2), (2, 3), (1, 3)):
        columns[f"force_difference_{second}_minus_{first}"] = forces[:, second - 1] - forces[:, first - 1]
    consistency = np.full(len(episodes), np.nan)
    for index, row in enumerate(forces):
        valid = row[np.isfinite(row)]
        if len(valid) >= 2 and valid.mean() > 0:
            consistency[index] = valid.std() / valid.mean()
    columns["valid_strike_force_cv"] = consistency
    return columns


def _feature_columns(episodes):
    columns = {"executed_width_m": np.asarray([e["episode_metrics"]["executed_width_m"] for e in episodes])}
    for field in FEATURE_FIELDS:
        values = np.asarray([episode["features"][field] for episode in episodes], dtype=float)
        if values.ndim == 1:
            columns[field] = values
        else:
            for index in np.ndindex(values.shape[1:]):
                columns[field + "_" + "_".join(map(str, index))] = values[(slice(None), *index)]
    for component in range(4):
        columns[f"tool_support_quaternion_xyzw_{component}"] = np.asarray([
            episode["scene"]["tool_pose_in_support_frame"]["quaternion_xyzw"][component]
            for episode in episodes])
    return columns


def statistics(episodes):
    """Python 计算数值；bootstrap 为固定种子的 1000 次重采样，关联不代表因果。"""
    rng = np.random.default_rng(42)
    metrics, features = _metric_columns(episodes), _feature_columns(episodes)
    categories = defaultdict(int)
    for episode in episodes:
        categories[outcome_category(episode)] += 1
    result = dict(
        episode_count=len(episodes),
        unique_scene_count=len({(e["source"]["data_file"], e["scene"]["scene_id"]) for e in episodes}),
        unique_tool_count=len({e["tool"]["tool_id"] for e in episodes}),
        failure_stages=dict(categories),
        metrics={key: _summary(values, rng) for key, values in metrics.items()},
        features={key: _summary(values, rng) for key, values in features.items()},
        bootstrap=dict(resamples=1000, confidence=.95, seed=42),
        interpretation="场景间观察关联，不代表因果；小样本分组仅作描述。力 N、冲量 N·s、漂移 m/rad。",
        shaping_metrics=["wrap", "stability", "force", "orientation", "distance"],
    )
    result["strike_performance_by_hit_count"] = {}
    for count in range(4):
        mask = metrics["hit_count"] == count
        result["strike_performance_by_hit_count"][str(count)] = dict(
            n=int(mask.sum()), metrics={key: _summary(metrics[key][mask], rng) for key in (
                *STRIKE_METRICS, "stability", "drop", "strike_force_1", "strike_force_2", "strike_force_3")})
    correlations, comparisons, quantiles = [], {}, {}
    targets = ("capture_success", "lift_success", "grasp_before_swing", "drop", "task_success")
    for name, values in features.items():
        finite = np.isfinite(values)
        if finite.sum() < 3 or np.ptp(values[finite]) == 0:
            continue
        for metric, outcomes in metrics.items():
            paired = finite & np.isfinite(outcomes)
            n = int(paired.sum())
            if n >= 3 and np.ptp(values[paired]) > 0 and np.ptp(outcomes[paired]) > 0:
                rho, pvalue = spearmanr(values[paired], outcomes[paired])
                correlations.append(dict(feature=name, metric=metric, n=n, rho=float(rho), p_value=float(pvalue)))
        comparisons[name] = {}
        for target in targets:
            positive = values[finite & (metrics[target] == 1)]
            negative = values[finite & (metrics[target] == 0)]
            comparison = dict(positive=_summary(positive, rng), negative=_summary(negative, rng))
            if len(positive) >= 2 and len(negative) >= 2:
                pooled = np.sqrt(((len(positive) - 1) * positive.var(ddof=1) +
                                  (len(negative) - 1) * negative.var(ddof=1)) /
                                 (len(positive) + len(negative) - 2))
                comparison["cohens_d"] = float((positive.mean() - negative.mean()) / pooled) if pooled > 0 else None
                difference = (rng.choice(positive, (1000, len(positive))).mean(axis=1) -
                              rng.choice(negative, (1000, len(negative))).mean(axis=1))
                comparison["mean_difference_ci95"] = np.quantile(difference, [.025, .975]).tolist()
            comparisons[name][target] = comparison
        edges = np.unique(np.quantile(values[finite], [0, .25, .5, .75, 1]))
        quantiles[name] = []
        for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
            mask = finite & (values >= lower) & ((values <= upper) if index == len(edges) - 2 else (values < upper))
            quantiles[name].append(dict(lower=float(lower), upper=float(upper), upper_inclusive=index == len(edges) - 2,
                n=int(mask.sum()), outcomes={key: _summary(metrics[key][mask], rng) for key in targets}))
    result.update(spearman=sorted(correlations, key=lambda item: abs(item["rho"]), reverse=True),
                  outcome_feature_comparisons=comparisons, feature_quantiles=quantiles)
    interactions = []
    for first, second in (("grasp_region_s", "depth_adjustment_normalized"),
                          ("grasp_to_functional_end_distance_normalized", "tool_mass_kg"),
                          ("width_to_gripper_aperture", "graspable_axis_support_angle_deg"),
                          ("graspable_axis_support_angle_deg", "approach_side_alignment"),
                          ("executed_width_m", "approach_side_alignment")):
        x, y = features[first], features[second]
        paired = np.isfinite(x) & np.isfinite(y)
        if not paired.any():
            continue
        xmid, ymid = np.median(x[paired]), np.median(y[paired])
        for xhigh in (False, True):
            for yhigh in (False, True):
                mask = paired & ((x > xmid) == xhigh) & ((y > ymid) == yhigh)
                interactions.append(dict(features=[first, second], median_thresholds=[float(xmid), float(ymid)],
                    above_median=[xhigh, yhigh], n=int(mask.sum()),
                    outcomes={key: _summary(metrics[key][mask], rng) for key in (
                        *targets, "hit_count", "mean_force", "max_penetration")}))
    result["feature_interactions"] = interactions
    return result


def placement_statistics(episodes, assessments):
    """场景标签与仿真结果的关联，仅按标签汇总，不做因果解释。"""
    rng = np.random.default_rng(42)
    metrics = _metric_columns(episodes)
    by_scene = {item["scene_id"]: item for item in assessments}
    return {field: {label: dict(n=sum(mask), metrics={key: _summary(values[mask], rng)
                                                    for key, values in metrics.items()})
                    for label in labels
                    for mask in [[by_scene[e["scene"]["scene_id"]][field] == label for e in episodes]]}
            for field, labels in (("placement_suitability", ("good", "conditional", "poor")),
                                  ("top_candidate_feasibility", ("feasible", "conditional", "infeasible")))}
