"""复用官方加载器；root 是带 data/ 的 ContactPose 官方代码目录。"""

import sys

import numpy as np
import open3d as o3d


def hand_line_ids(root):
    sys.path.insert(0, str(root))
    from utilities.misc import get_hand_line_ids

    return get_hand_line_ids()


def read_records(root, object_name, participants, intent="use"):
    links = hand_line_ids(root)
    from utilities.dataset import ContactPose
    from utilities.misc import texture_proc

    for participant in participants:
        cp = ContactPose(participant, intent, object_name, load_mano=False)
        mesh = o3d.io.read_triangle_mesh(cp.contactmap_filename)
        raw = np.asarray(mesh.vertex_colors)[:, 0].copy()
        # 有效手是数据的语义分支；每条记录只统计一次，时间帧取均值。
        sides = [side for side, hand in enumerate(cp.hand_joints(0)) if hand is not None]
        hands = [np.mean([cp.hand_joints(i)[side] for i in range(len(cp))], axis=0)
                 for side in sides]
        yield dict(participant_id=participant, object_name=object_name, intent=intent,
            hands=hands, hand_sides=[("left", "right")[side] for side in sides], hand_links=links,
            vertices=np.asarray(mesh.vertices),
            intensity=texture_proc(raw.copy()), measured=raw > 0,
            annotation=cp.annotation_filename, contact_map=cp.contactmap_filename,
            frame_count=len(cp))


def contact_bone_indices(record, hand_index):
    """复用官方 active_areas 的最近骨段关联，不判断承力关节。"""
    from utilities.misc import closest_linesegment_point

    joints = record["hands"][hand_index]
    links = record["hand_links"]
    vertices = record["vertices"][record["measured"]]
    projections = closest_linesegment_point(joints[links[:, 0]], joints[links[:, 1]], vertices)
    distances = np.linalg.norm(projections - vertices[:, None], axis=-1)
    indices = distances.argmin(axis=1)
    return indices, distances[np.arange(len(vertices)), indices]
