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
        yield dict(hands=hands, hand_sides=[("left", "right")[side] for side in sides], hand_links=links,
            vertices=np.asarray(mesh.vertices),
            intensity=texture_proc(raw.copy()))
