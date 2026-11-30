"""按功能、夹爪、无量纲几何和场景姿态检索 JSONL 先验，不生成控制动作。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .features import NORMALIZED_GEOMETRY, SCENE_GEOMETRY


def _query_features(query):
    tool, scene = query["tool"], query["scene"]
    geometry = tool["geometry_features"]
    values = {key: geometry[key] for key in NORMALIZED_GEOMETRY if key in geometry}
    scene_values = {key: scene[key] for key in SCENE_GEOMETRY if key in scene}
    if scene["tool_pose_in_support_frame"]:
        rotation = Rotation.from_quat(scene["tool_pose_in_support_frame"]["quaternion_xyzw"])
        scene_values["graspable_axis_support"] = rotation.apply([1, 0, 0]).tolist()
        scene_values["task_load_axis_support"] = rotation.apply([0, 0, 1]).tolist()
        if "normal_local" in scene["support_geometry"]:
            normal = np.asarray(scene["support_geometry"]["normal_local"], dtype=float)
            scene_values["support_normal_tool"] = rotation.inv().apply(normal / np.linalg.norm(normal)).tolist()
        if "graspable_length_m" in geometry:
            scene_values["tool_position_support_normalized"] = (
                np.asarray(scene["tool_pose_in_support_frame"]["position_m"]) / geometry["graspable_length_m"]).tolist()
    return values, scene_values


def retrieve_priors(query, knowledge_file, top_k=3):
    """返回可追溯的历史知识；跨实例查询保留原验证状态并标明迁移假设。"""
    geometry, scene_geometry = _query_features(query)
    tool = query["tool"]
    matches = []
    with Path(knowledge_file).open() as stream:
        for line in stream:
            prior = json.loads(line)
            feature = prior["retrieval_features"]
            if feature["task_family"] != query["task_family"] or feature["gripper_profile"] != query["gripper_profile"]:
                continue
            if prior["knowledge_level"] == "tool_instance" and tool["tool_id"] not in prior["evidence_tool_ids"]:
                continue
            scores = [(4, 1), (3, 1),
                      (3, float(feature["graspable_part_type"] == tool["graspable_part_type"])),
                      (1, float(feature["tool_family"] == tool["tool_family"]))]
            for key, value in geometry.items():
                historical = feature["geometry_features"][key]
                scale = 1 + abs(value) + abs(historical)
                scores.append((2, float(np.exp(-abs(value - historical) / scale))))
            for key, value in scene_geometry.items():
                distance = np.linalg.norm(np.asarray(value) - feature["scene_geometry_features"][key])
                scores.append((2, float(np.exp(-distance))))
            evidence = prior["statistics"]
            scores.append((1, float(1 - np.exp(-evidence["supporting_count"] / 10))))
            similarity = sum(weight * value for weight, value in scores) / sum(weight for weight, _ in scores)
            matches.append(dict(
                prior, similarity=similarity,
                query_transfer_status=(prior["transfer_status"] if tool["tool_id"] in prior["evidence_tool_ids"]
                                       else "hypothesis"),
            ))
    matches.sort(key=lambda item: item["similarity"], reverse=True)
    return dict(query_tool_id=tool["tool_id"], retrieved_priors=matches[:top_k])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--query-json", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    result = retrieve_priors(json.loads(args.query_json.read_text()), args.knowledge, args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
