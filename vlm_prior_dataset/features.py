"""只使用通用 Episode 和 Tool Profile 的几何归一化、分组与物理统计。"""

from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation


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

    return dict(
        graspable_length_m=length, graspable_width_m=width,
        graspable_aspect_ratio=length / width,
        width_to_gripper_aperture=width / geometry["gripper_max_aperture_m"],
        functional_end_offset_normalized=float(np.linalg.norm(functional - start) / length),
        tool_pose_in_support_frame=tool_in_support,
        graspable_axis_support_angle_deg=support_angle(axis),
        task_load_axis_support_angle_deg=support_angle(load),
        support_normal_tool=rotation.inv().apply(normal).tolist(),
        approach_axis_support=rotation.apply(grasp["approach_axis_tool"]).tolist(),
        graspable_axis_support=rotation.apply(axis).tolist(),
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
        outcome=episode["outcome"],
    )


def group_episodes(episodes):
    """按功能、夹爪和粗粒度无量纲/场景几何分组，允许不同工具进入同组。"""
    groups = defaultdict(list)
    for episode in episodes:
        tool, feature = episode["tool"], episode["features"]
        geometry = tuple(round(feature[key] / step) for key, step in (
            ("graspable_aspect_ratio", 2.0), ("width_to_gripper_aperture", 0.25),
            ("functional_end_offset_normalized", 1.0),
            ("graspable_axis_support_angle_deg", 30.0), ("task_load_axis_support_angle_deg", 30.0)))
        key = (episode["source"]["task_family"], tool["gripper_profile"],
               tool["graspable_part_type"], tool["tool_family"], *geometry)
        groups[key].append(episode)
    return list(groups.values())


def outcome_category(episode):
    result = episode["outcome"]
    if result["task_success"]:
        return "task_success"
    if not result["lift_success"]:
        return "lift_failure"
    if result["drop"]:
        return "post_lift_drop"
    if result["grasp_before_swing"] and result["hit_progress"] == 0:
        return "stable_no_hit"
    return "other"


def representative_episodes(episodes, count):
    """交错覆盖结果类别和工具实例，优先取有视觉证据的样本。"""
    categories = defaultdict(list)
    for episode in sorted(episodes, key=lambda item: not bool(item["visual_evidence"])):
        categories[outcome_category(episode), episode["tool"]["tool_id"]].append(episode)
    selected = []
    for index in range(max(map(len, categories.values()))):
        for category in categories.values():
            if index < len(category):
                selected.append(category[index])
    return selected[:count]


def statistics(episodes):
    """成功判据沿用环境；stable_grasp_rate 表示已有 grasp_before_swing 指标。"""
    features = [episode["features"] for episode in episodes]
    result = dict(
        episode_count=len(episodes),
        unique_scene_count=len({(episode["source"]["data_file"], episode["scene"]["scene_id"])
                                for episode in episodes}),
        unique_tool_count=len({episode["tool"]["tool_id"] for episode in episodes}),
    )
    for output, metric in (("lift_success_rate", "lift_success"),
                           ("stable_grasp_rate", "grasp_before_swing"),
                           ("drop_rate", "drop"), ("task_success_rate", "task_success"),
                           ("hit_progress_mean", "hit_progress")):
        result[output] = float(np.mean([episode["outcome"][metric] for episode in episodes]))
    for output, field in (("grasp_region_s", "grasp_region_s"),
                          ("depth_adjustment_m", "depth_adjustment_m"),
                          ("depth_adjustment_normalized", "depth_adjustment_normalized"),
                          ("translation_delta", "translation_delta_local_m"),
                          ("rotation_delta", "rotation_delta_local_rad")):
        values = np.asarray([feature[field] for feature in features])
        result[output + "_median"] = np.median(values, axis=0).tolist()
        result[output + "_iqr"] = (np.quantile(values, .75, axis=0) - np.quantile(values, .25, axis=0)).tolist()
    axes = np.asarray([feature["approach_axis_tool"] for feature in features])
    bins, counts = np.unique(np.round(axes / .25).astype(int), axis=0, return_counts=True)
    result["approach_axis_distribution"] = [dict(axis_bin_center=(axis * .25).tolist(), count=int(count))
                                            for axis, count in zip(bins, counts)]
    result["depth_adjustment_statistics"] = {
        key: result[key] for key in ("depth_adjustment_m_median", "depth_adjustment_m_iqr",
                                    "depth_adjustment_normalized_median", "depth_adjustment_normalized_iqr")}
    result["grasp_region_statistics"] = {
        key: result[key] for key in ("grasp_region_s_median", "grasp_region_s_iqr")}
    return result


def validation_status(episodes):
    counts = statistics(episodes)
    if counts["unique_tool_count"] > 1:
        return "cross_tool_candidate"
    if counts["unique_scene_count"] > 1:
        return "within_tool_supported"
    return "single_tool_only"


NORMALIZED_GEOMETRY = ("graspable_aspect_ratio", "width_to_gripper_aperture",
                       "functional_end_offset_normalized")
SCENE_GEOMETRY = ("support_normal_tool", "approach_axis_support", "graspable_axis_support",
                  "task_load_axis_support", "tool_position_support_normalized")


def retrieval_features(episodes):
    return dict(
        task_family=episodes[0]["source"]["task_family"],
        gripper_profile=episodes[0]["tool"]["gripper_profile"],
        tool_family=episodes[0]["tool"]["tool_family"],
        graspable_part_type=episodes[0]["tool"]["graspable_part_type"],
        geometry_features={key: float(np.mean([episode["features"][key] for episode in episodes]))
                           for key in NORMALIZED_GEOMETRY},
        scene_geometry_features={key: np.mean([episode["features"][key] for episode in episodes], axis=0).tolist()
                                 for key in SCENE_GEOMETRY},
    )
