"""锤子碰撞网格在工具坐标系中的几何。"""

import numpy as np
from scipy.spatial.transform import Rotation

HANDLE_COLLISION_BODY = "hammer_handle_collision"
HEAD_COLLISION_BODY = "hammer_head_collision"
HANDLE_VISUAL = "hammer_handle_visual"


def geom_ids(model, body_name):
    body = model.body(body_name)
    start, count = int(body.geomadr[0]), int(body.geomnum[0])
    return range(start, start + count)


def mesh_vertices(model, geom_id):
    """将 MuJoCo 居中后的网格顶点还原到锤子局部坐标系。"""
    geom = model.geom(geom_id)
    mesh = geom.dataid[0]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    rotation = Rotation.from_quat(geom.quat, scalar_first=True)
    return rotation.apply(model.mesh_vert[start:start + count]) + geom.pos


def hammer_vertices(model):
    return tuple(np.concatenate([mesh_vertices(model, i) for i in geom_ids(model, name)])
                 for name in (HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY))


def graspable_handle_vertices(handle, head):
    """锤头至柄尾之间露出的柄身。"""
    return handle[handle[:, 0] >= head[:, 0].max()]


def handle_size(model):
    """柄身最大横向半宽与轴向半长，单位为米。"""
    handle, head = hammer_vertices(model)
    vertices = graspable_handle_vertices(handle, head)
    width, thickness = np.ptp(vertices[:, 1:], axis=0)
    length = handle[:, 0].max() - head[:, 0].max()
    return np.array([max(width, thickness), length]) / 2
