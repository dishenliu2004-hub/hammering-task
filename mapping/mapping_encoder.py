"""将 ContactPose 网格与人手骨架配准到工具规范坐标系，并组装仿生参考与机构辅助信息。"""

import numpy as np


def prepare_evidence(record, hand_index, gripper, handle_size, source_frame):
    work, free, transverse = (np.asarray(source_frame[name])
                              for name in ("work_end", "free_end", "transverse_point"))
    # 将物体网格与人手骨架配准到工具规范坐标系。
    x = (free - work) / np.linalg.norm(free - work)
    y = transverse - work
    y -= np.dot(y, x) * x
    y /= np.linalg.norm(y)
    axes = np.column_stack((x, y, np.cross(x, y)))
    origin = (work + free) / 2
    vertices = (record["vertices"] - origin) @ axes
    hand_points = (record["hands"][hand_index] - origin) @ axes
    evidence = dict(
        coordinates=dict(frame="tool_canonical", origin="handle_midpoint", length_unit="m",
                         x_axis="working_end_to_free_end", z_axis="toward_striking_face",
                         u_RL="x / target_handle_half_length",
                         canonical_origin_in_source=origin.tolist(),
                         canonical_axes_in_source=axes.tolist(),
                         source_handle_length_m=float(np.linalg.norm(free - work))),
        hand_grasp=dict(source="contactpose", side=record["hand_sides"][hand_index],
                        keypoints_O_m=hand_points.tolist(),
                        links=record["hand_links"].tolist()),
        gripper=gripper, handle_size_m=handle_size,
        task_context=dict(tool_working_end="hammer_head", primary_load_type="impact"),
    )
    return evidence, dict(vertices_O_m=vertices, intensity=record["intensity"])
