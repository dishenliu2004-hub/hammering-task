"""一次全量 VLM 请求完成场景评价、任务知识提炼和历史知识协调。"""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial.transform import Rotation
import yaml

from vlm_reward.api_client import design
from vlm_reward.rgbd_context import (depth_pointcloud, grasp_pointcloud_summary, image_input,
                                     rgbd_inputs_from_depth, scene_pointcloud_summary)

from .features import extract_features, placement_statistics, statistics
from .retrieve import prior_content, read_priors
from .schema import OBSERVED_PATTERNS, PRIOR_SCHEMA_VERSION, extraction_schema

ROOT = Path(__file__).resolve().parent


def _episode_pointcloud(episode, depth, scene):
    xyz, normals = depth_pointcloud(depth, scene["intrinsics"], scene["camera_pos"], scene["camera_quat"])
    grasp = episode["grasp"]
    raw = grasp["anygrasp"]
    seed_rot = np.asarray(raw["rotations"], dtype=float)
    seed_center = np.asarray(raw["translations"], dtype=float) + (raw["depths"] + raw["extra_depth_m"]) * seed_rot[:, 0]
    tool = episode["scene"]["tool_pose_world"]
    actor_center = np.asarray(tool["position_m"]) + Rotation.from_quat(tool["quaternion_xyzw"]).apply(
        grasp["planned_grasp_center_tool_m"])
    final_mount = Rotation.from_quat(grasp["final_quat"])
    mount_mat = final_mount.as_matrix()
    actor_rot = np.column_stack((mount_mat[:, 2], mount_mat[:, 1], -mount_mat[:, 0]))
    return dict(
        scene=scene_pointcloud_summary(xyz, normals, [seed_center]),
        top=grasp_pointcloud_summary(xyz, normals, seed_center, seed_rot, raw["widths"]),
        actor=grasp_pointcloud_summary(xyz, normals, actor_center, actor_rot,
                                       episode["episode_metrics"]["executed_width_m"]),
    )


def build_scene_montages(episodes, directory, config):
    rows, columns = config["montage_rows"], config["montage_columns"]
    per_image = rows * columns
    images, evidence, pointclouds = [], [], []
    output = directory / "scene_montages"
    output.mkdir(parents=True, exist_ok=True)
    for first in range(0, len(episodes), per_image):
        montage = Image.new("RGB", (columns * 512, rows * 232), "white")
        draw = ImageDraw.Draw(montage)
        for index, episode in enumerate(episodes[first:first + per_image]):
            item = next(item for item in episode["visual_evidence"] if item["kind"] == "scene_context")
            context_path = directory / item["path"]
            scene = json.loads(context_path.read_text())
            depth = np.load(context_path.parent / scene["depth"])
            pointclouds.append(_episode_pointcloud(episode, depth, scene))
            measured = depth[depth > 0]
            depth_range = (float(measured.min()), float(measured.max()))
            metadata, rgbd = rgbd_inputs_from_depth(scene, context_path.parent, depth_range, depth)
            x, y = (index % columns) * 512, (index // columns) * 232
            draw.text((x + 4, y + 3), f"scene_id={episode['scene']['scene_id']} | RGB / depth (m)", fill="black")
            for panel, encoded in enumerate(rgbd):
                with Image.open(BytesIO(base64.b64decode(encoded["image_url"].split(",", 1)[1]))) as photo:
                    montage.paste(ImageOps.contain(photo.convert("RGB"), (256, 192)), (x + panel * 256, y + 20))
            scale = metadata["depth_visualization"]
            draw.text((x + 260, y + 215), f"viridis: {scale['min_m']:.4g} .. {scale['max_m']:.4g} m; black=invalid", fill="black")
            evidence.append(dict(scene_id=episode["scene"]["scene_id"], image_index=len(images),
                                 row=index // columns, column=index % columns, depth_visualization=scale))
        montage.save(output / f"montage_{len(images):02d}.png")
        images.append(image_input(montage))
    return images, evidence, pointclouds


def _round_numbers(value):
    if isinstance(value, float):
        return float(format(value, ".6g"))
    if isinstance(value, dict):
        return {key: _round_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_numbers(item) for item in value]
    return value


def _value_key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _flatten_fields(record, prefix=""):
    fields = {}
    for key, value in record.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            fields.update(_flatten_fields(value, path))
        else:
            fields[path] = value
    return fields


def _compact_episodes(records):
    """共享完整相同的列，逐场景保留各语义组的全部剩余数值。"""
    records = [_flatten_fields(record) for record in records]
    shared, same_as, columns, groups = {}, {}, {}, {}
    for path in records[0]:
        values = tuple(_value_key(record[path]) for record in records)
        if len(set(values)) == 1:
            shared[path] = records[0][path]
        elif values in columns:
            same_as[path] = columns[values]
        else:
            columns[values] = path
            group, separator, _ = path.partition(".")
            groups.setdefault(group if separator else "scene", []).append(path)
    return dict(
        fields={group: [path.split(".", 1)[-1] for path in paths] for group, paths in groups.items()},
        shared=shared, same_as=same_as,
        rows=[{group: [record[path] for path in paths] for group, paths in groups.items()}
              for record in records])


def _compact_statistics(statistics_result):
    """共享指标名、表头和逐值相同的摘要，不改变统计结果。"""
    feature_names, metric_names = list(statistics_result["features"]), list(statistics_result["metrics"])
    feature_indices = {name: index for index, name in enumerate(feature_names)}
    metric_indices = {name: index for index, name in enumerate(metric_names)}
    summary_fields = list(max(statistics_result["metrics"].values(), key=len))
    summaries, summary_indices = [], {}

    def summary_ref(summary):
        key = _value_key(summary)
        if key not in summary_indices:
            summary_indices[key] = len(summaries)
            summaries.append([summary[field] for field in summary_fields if field in summary])
        return summary_indices[key]

    def outcome_refs(outcomes):
        return [[metric_indices[name], summary_ref(summary)] for name, summary in outcomes.items()]

    def table(fields, rows):
        return dict(fields=fields.split(), rows=list(rows))

    packed = dict(statistics_result)
    packed.update(feature_names=feature_names, metric_names=metric_names,
                  summary_fields=summary_fields, summaries=summaries,
                  features=[summary_ref(summary) for summary in statistics_result["features"].values()],
                  metrics=[summary_ref(summary) for summary in statistics_result["metrics"].values()])
    packed["strike_performance_by_hit_count"] = table("hit_count n metrics", (
        [count, item["n"], outcome_refs(item["metrics"])]
        for count, item in statistics_result["strike_performance_by_hit_count"].items()))
    packed["spearman"] = table("feature_index metric_index n rho p_value", (
        [feature_indices[item["feature"]], metric_indices[item["metric"]],
         item["n"], item["rho"], item["p_value"]] for item in statistics_result["spearman"]))
    packed["outcome_feature_comparisons"] = table(
        "feature_index metric_index positive_summary_id negative_summary_id cohens_d mean_difference_ci95", (
            [feature_indices[feature], metric_indices[target], summary_ref(item["positive"]),
             summary_ref(item["negative"]),
             *[item[key] for key in ("cohens_d", "mean_difference_ci95") if key in item]]
            for feature, targets in statistics_result["outcome_feature_comparisons"].items()
            for target, item in targets.items()))
    packed["feature_quantiles"] = table("feature_index lower upper upper_inclusive n outcomes", (
        [feature_indices[feature], item["lower"], item["upper"], item["upper_inclusive"],
         item["n"], outcome_refs(item["outcomes"])]
        for feature, intervals in statistics_result["feature_quantiles"].items() for item in intervals))
    packed["feature_interactions"] = table("feature_indices median_thresholds above_median n outcomes", (
        [[feature_indices[feature] for feature in item["features"]], item["median_thresholds"],
         item["above_median"], item["n"], outcome_refs(item["outcomes"])]
        for item in statistics_result["feature_interactions"]))
    return packed


def _extraction_context(episodes, pointclouds, statistics_result, historical_priors, image_evidence, expected_scene_count):
    """仅精简请求副本；实例名称、模型映射和路径保留在本地。"""
    profiles, records = {}, []
    for episode, pc in zip(episodes, pointclouds):
        tool, scene, grasp = episode["tool"], episode["scene"], episode["grasp"]
        profile_key = tool["profile_id"]
        if profile_key not in profiles:
            gripper_id = tool["profile"]["gripper_profile"]["id"]
            gripper_desc = ("欠驱动双指夹爪" if gripper_id in ("omnipicker", "omnipicker_underactuated_two_finger")
                            else "单自由度对称平行双指夹爪")
            profiles[profile_key] = dict(
                profile_ref=len(profiles), object_function="冲击工具", graspable_region="细长握持段",
                functional_end="偏置冲击功能端", gripper=gripper_desc,
                **{key: tool["tool_frame"][key] for key in ("graspable_axis_tool", "task_load_axis_tool")},
                segment_start_semantic="功能端侧", segment_end_semantic="自由端侧",
                candidate_extra_depth_m=tool["profile"]["gripper_profile"]["candidate_extra_depth_m"])
        candidate = grasp["anygrasp"]
        records.append(dict(
            scene_id=scene["scene_id"], split=episode["source"]["split"],
            profile_ref=profiles[profile_key]["profile_ref"],
            geometry=dict(tool["geometry_features"], **{key: tool["tool_frame"][key] for key in (
                "graspable_segment_start", "graspable_segment_end")}),
            tool_pose_in_support_frame=scene["tool_pose_in_support_frame"],
            support_geometry=scene["support_geometry"],
            pointcloud=pc["scene"],
            planned_top_candidate=dict(
                **pc["top"],
                score=candidate["scores"], depth_m=candidate["depths"], width_m=candidate["widths"],
                center_tool_m=grasp["planned_seed_grasp_center_tool_m"],
                mount_pose_tool=grasp["seed_pose_tool"],
                pregrasp_pose_tool=grasp["seed_pregrasp_pose_tool"],
                approach_axis_tool=grasp["seed_approach_axis_tool"], closing_axis_tool=grasp["seed_closing_axis_tool"]),
            planned_actor_grasp=dict(
                **pc["actor"],
                width_m=episode["episode_metrics"]["executed_width_m"],
                center_tool_m=grasp["planned_grasp_center_tool_m"],
                mount_pose_tool=grasp["final_pose_tool"], pregrasp_pose_tool=grasp["pregrasp_pose_tool"]),
            features=episode["features"], outcome=episode["outcome"],
            episode_metrics={key: episode["episode_metrics"][key] for key in (
                "lift_height", "max_penetration", "seat_closure", "seat_lift", "seat_before_swing",
                "hit_count", "mean_force", "peak_force", "impact_impulse", "recovery_hold",
                "hit_1", "hit_2", "hit_3", "strike_impulse_1", "strike_impulse_2", "strike_impulse_3")},
        ))
    context = _round_numbers(dict(
        expected_scene_count=expected_scene_count, scene_ids=[record["scene_id"] for record in records],
        dataset_statistics=statistics_result, profiles=list(profiles.values()), episodes=records,
        historical_priors=[prior for prior in historical_priors if prior["status"] == "active"],
        pending_review_priors=[prior for prior in historical_priors if prior["status"] == "pending_review"],
        image_evidence=image_evidence,
        measurement_semantics=dict(
            pointcloud="pointcloud 与 pc_* 为仅由初始深度图与相机标定反投影得到的纯观测 3D 几何摘要（不含仿真真值），用于刻画夹持区可见点数/跨度/对中、双指进给与基座扫掠障碍点数以及前方/两侧/下方净空（m）。",
            planning="候选中心、安装位姿、预抓位姿及方向均为规划信息，不是实测接触。",
            shaping_scores=["wrap", "stability", "force", "orientation", "distance"],
            force="strike_force_n、mean_force、peak_force 为 N；strike_impulse 和 impact_impulse 为 N·s。",
            drift="translation_drift_m 和 rotation_drift_rad 仅记录挥击前快照。抬升失败或挥击前已脱手时的零值表示未到达该阶段。",
            units="平移 m，旋转轴角 rad，四元数 xyzw；工具坐标 +X 沿握持段指向自由端，+Z 为任务载荷方向。")))
    context["episodes"] = _compact_episodes(context["episodes"])
    context["dataset_statistics"] = _compact_statistics(context["dataset_statistics"])
    return context


def _read_knowledge(path):
    """旧库的待审内容在主文件，新库的待审内容在冲突文件。编号只在本轮有效。"""
    priors = []
    if path.exists():
        for prior in read_priors(path):
            status = prior.get("status", "active")
            if status in ("active", "pending_review"):
                priors.append(dict(prior_content(prior), status=status))
    conflicts = path.with_name("knowledge_conflicts.jsonl")
    if conflicts.exists():
        for line in conflicts.read_text().splitlines():
            item = json.loads(line)
            if "pending_prior" in item:
                priors.append(dict(item["pending_prior"], status="pending_review", rationale=item["rationale"]))
    for index, prior in enumerate(priors):
        prior["knowledge_id"] = f"K_{index}"
    return priors


def reconcile_knowledge(priors, result, response_id):
    """按单条知识协调，保留同类互补条目，批次结束后只保存内容快照。"""
    proposals = {item["proposal_id"]: item for item in result["priors"]}
    by_id = {prior["knowledge_id"]: prior for prior in priors}
    remaining = by_id.copy()
    history, additions = [], []
    for action in result["knowledge_actions"]:
        decision = action["decision"]
        targets = action["target_knowledge_ids"]
        before = [prior_content(by_id[key]) for key in targets]
        updated = []
        if decision in ("update", "merge", "supersede"):
            for key in targets:
                del remaining[key]
        if decision != "retain":
            content = prior_content(action["updated_prior"] or proposals[action["proposal_id"]])
            updated.append(content)
            if decision == "conflict":
                additions.append(dict(content, status="pending_review", rationale=action["rationale"]))
            else:
                additions.append(dict(content, status="active"))
        history.append(dict(operation=decision, rationale=action["rationale"],
                            previous_priors=before, updated_priors=updated, response_id=response_id))

    groups = {pattern: [] for pattern in OBSERVED_PATTERNS}
    conflicts = []
    for prior in [*remaining.values(), *additions]:
        content = prior_content(prior)
        if content["observed_pattern"] not in groups:
            history.append(dict(operation="archive_legacy", previous_priors=[content],
                                updated_priors=[], response_id=response_id))
        elif prior["status"] == "pending_review":
            conflicts.append(dict(pending_prior=content, rationale=prior["rationale"]))
        else:
            pattern = content.pop("observed_pattern")
            groups[pattern].append(content)
    return [dict(observed_pattern=key, knowledge=items) for key, items in groups.items()], history, conflicts


def extract(input_dir, config_file):
    from .adapters.hammer import read_episodes

    config = yaml.safe_load(config_file.read_text())
    episodes = read_episodes(input_dir / "episodes.jsonl")
    images, image_evidence, pointclouds = build_scene_montages(episodes, input_dir, config)
    for episode, pc in zip(episodes, pointclouds):
        episode["features"] = {**extract_features(episode, episode["tool"]["profile"]), **pc["actor"]}
    statistics_result = statistics(episodes)
    prior_file = input_dir / "prior_knowledge.jsonl"
    historical_priors = _read_knowledge(prior_file)
    context = _extraction_context(episodes, pointclouds, statistics_result, historical_priors, image_evidence,
                                  config["expected_scene_count"])
    prompt = (ROOT / config["prompt"]).read_text() + "\n\n" + (ROOT / config["reconcile_prompt"]).read_text()
    scene_ids = [episode["scene"]["scene_id"] for episode in episodes]
    result, response_id = design(config, prompt, context, images,
        schema=extraction_schema(scene_ids, config["prior_max_items"], config["expected_scene_count"]),
        name="tool_grasp_priors_full_dataset")
    by_scene = {item["scene_id"]: item for item in result["placement_assessments"]}
    assessments = [by_scene[scene_id] for scene_id in scene_ids]
    statistics_result["placement_associations"] = placement_statistics(episodes, assessments)
    groups, history, conflicts = reconcile_knowledge(historical_priors, result, response_id)
    active_count = sum(len(group["knowledge"]) for group in groups)
    for filename, records, mode in (
        ("placement_assessments.jsonl", assessments, "w"), ("prior_knowledge.jsonl", groups, "w"),
        ("knowledge_history.jsonl", history, "a"), ("knowledge_conflicts.jsonl", conflicts, "w")):
        with (input_dir / filename).open(mode) as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    (input_dir / "analysis_report.json").write_text(json.dumps(
        statistics_result, ensure_ascii=False, indent=2) + "\n")
    manifest = dict(
        schema_version=PRIOR_SCHEMA_VERSION, source_dataset=str((input_dir / "episodes.jsonl").resolve()),
        source_checkpoint=sorted({episode["source"]["checkpoint"] for episode in episodes}),
        episode_count=len(episodes), expected_scene_count=config["expected_scene_count"],
        scene_ids=scene_ids, unique_scene_count=statistics_result["unique_scene_count"],
        unique_tool_count=statistics_result["unique_tool_count"], montage_count=len(images),
        prior_count=active_count + len(conflicts), active_prior_count=active_count,
        pending_review_count=len(conflicts),
        logical_vlm_requests=1, response_id=response_id,
    )
    (input_dir / "knowledge_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Analyzed {len(episodes)} scenes in one request; knowledge: {prior_file}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/prior.yaml")
    args = parser.parse_args()
    extract(args.input_dir, args.config)


if __name__ == "__main__":
    main()
