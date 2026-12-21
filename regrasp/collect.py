"""从稳定场景提取锤头、锤柄与支架的接触点对和相对位姿。"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from generation.hammer_generate import SCENE, hammer_scene_spec
from generation.hammer_geometry import HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY
from .placement import body_pose


def collect(model, data, qpos):
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    hammer = body_pose(data, "hammer_Object")
    support = body_pose(data, "support_L_support")
    contacts = data.contact
    bodies = model.geom_bodyid[contacts.geom]
    on_support = bodies == model.body("support_L_support").id
    points = []
    for part in (HEAD_COLLISION_BODY, HANDLE_COLLISION_BODY):
        match = ((bodies == model.body(part).id) & on_support[:, ::-1]).any(axis=1)
        center = contacts.pos[match & (contacts.efc_address >= 0)].mean(axis=0)
        for frame in (hammer, support):
            points.append((center - frame[:3, 3]) @ frame[:3, :3])
    return np.concatenate(points), np.linalg.solve(support, hammer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.data_file) as bank:
        model = hammer_scene_spec(SCENE, float(bank["hammer_head_extra_mass"])).compile()
        data = mujoco.MjData(model)
        kinds = bank["source_type"]
        roots = np.flatnonzero(np.isin(kinds, [1, 2]))
        x, poses = zip(*(collect(model, data, qpos) for qpos in bank["qpos"][roots]))
        split = bank["split"][roots]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, X=np.asarray(x, dtype=np.float32), T_SO=np.stack(poses),
             kind=kinds[roots], root_scene_id=roots, split=split)
    print(dict(train=int((split == 0).sum()), validation=int((split == 1).sum())))


if __name__ == "__main__":
    main()
