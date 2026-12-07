"""组装关节与接触证据，并将 VLM 抓姿转换为现有奖励先验。"""

import numpy as np

from .contactpose_reader import contact_bone_indices

JOINT_NAMES = ["wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip"] + [
    f"{finger}_{joint}" for finger in ("index", "middle", "ring", "little")
    for joint in ("mcp", "pip", "dip", "tip")
]


def prepare_evidence(record, hand_index, gripper, handle_size, source_frame):
    work, free, transverse = (np.asarray(source_frame[name])
                              for name in ("work_end", "free_end", "transverse_point"))
    # 仅配准物体坐标系；夹爪姿态由 VLM 输出。
    x = (free - work) / np.linalg.norm(free - work)
    y = transverse - work
    y -= np.dot(y, x) * x
    y /= np.linalg.norm(y)
    axes = np.column_stack((x, y, np.cross(x, y)))
    origin = (work + free) / 2
    vertices = (record["vertices"] - origin) @ axes
    hand_points = (record["hands"][hand_index] - origin) @ axes
    indices, distances = contact_bone_indices(record, hand_index)
    measured_vertices = vertices[record["measured"]]
    intensity = record["intensity"][record["measured"]]
    contacts = []
    for bone_index in np.unique(indices):
        selected = indices == bone_index
        weights = intensity[selected]
        contacts.append(dict(
            joint_indices=record["hand_links"][bone_index].tolist(),
            vertex_count=int(selected.sum()),
            intensity_mean=float(weights.mean()), intensity_max=float(weights.max()),
            heat_centroid_O_m=np.average(measured_vertices[selected], axis=0, weights=weights).tolist(),
            distance_mean_m=float(distances[selected].mean()),
            distance_min_m=float(distances[selected].min()),
        ))
    evidence = dict(
        version="3.0", task_id="hammer",
        source=dict(dataset="ContactPose", participant_id=record["participant_id"],
                    object_name=record["object_name"], intent=record["intent"],
                    annotation=record["annotation"], contact_map=record["contact_map"],
                    frame_count=record["frame_count"], aggregation="mean joints over frames"),
        coordinates=dict(frame="tool_canonical", origin="handle_midpoint", length_unit="m",
                         x_axis="working_end_to_free_end", z_axis="toward_striking_face",
                         u_RL="x / target_handle_half_length",
                         canonical_origin_in_source=origin.tolist(),
                         canonical_axes_in_source=axes.tolist(),
                         source_handle_length_m=float(np.linalg.norm(free - work))),
        hand_grasp=dict(source="contactpose", side=record["hand_sides"][hand_index],
                        joint_names=JOINT_NAMES, keypoints_O_m=hand_points.tolist(),
                        links=record["hand_links"].tolist()),
        contact_evidence=dict(
            association="nearest bone using ContactPose closest_linesegment_point",
            intensity="relative contact intensity from ContactPose texture_proc; not force",
            vertex_count=len(vertices), measured_vertex_count=int(record["measured"].sum()),
            bone_contacts=contacts),
        gripper=gripper, handle_size_m=handle_size,
        task_context=dict(tool_working_end="hammer_head", primary_load_type="impact"),
    )
    return evidence, dict(vertices_O_m=vertices, intensity=record["intensity"])


def encode(evidence, bionic_mapping):
    """保留模型原始抓姿，仅提取奖励接口需要的位置和方向。"""
    gripper = evidence["gripper"]
    rotation = np.asarray(bionic_mapping["rotation_OG"])
    center = np.asarray(bionic_mapping["base_pos_O_m"]) + rotation @ gripper["home_tcp_offset_G_m"]
    closing = rotation @ np.asarray(gripper["reference_rotation"])[:, 0]
    mapped = {name: value for name, value in bionic_mapping.items() if name != "load_bearing_joints"}
    mapped.update(grip_center_O_m=center.tolist(),
                  preferred_u_RL=float(center[0] / evidence["handle_size_m"][1]),
                  preferred_closing_axis_O=closing.tolist())
    return dict(evidence, load_bearing_joints=bionic_mapping["load_bearing_joints"], mapped_grasp=mapped)
