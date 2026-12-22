"""请求 VLM 结合先验标注稳定场景的关键接触点，并与锤子相对支架的真实位姿配对。"""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import yaml

from generation.hammer_generate import SCENE, hammer_scene_spec
from generation.hammer_geometry import HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY
from hammer_rl.vlm_grasp_selection import ROOT, grasp_request, gripper_geometry, prepare_scene
from mapping.omnipicker_adapter import gripper_description
from vlm_prior_dataset.retrieve import retrieve_priors
from vlm_prior_dataset.schema import VECTOR, object_schema
from vlm_reward.api_client import design
from vlm_reward.rgbd_context import hand_image_inputs
from .placement import body_pose
from .ranker import CONTACT_FIELDS

PROMPT = """该离线场景中锤子已稳定放在支架上。根据深度图、夹爪结构、AnyGrasp 候选、tool 几何、
scene.support_geometry 与 retrieved_priors，判断这类摆放的支撑方式，并给出你认为合理、适合后续抓取与三击的
锤子与支架关键接触点。综合先验的适用条件和局限，让握区下方留空且两端稳定支撑。
kind=1 为锤头落底板、锤柄抵挡板内侧，kind=2 为锤头搭挡板上沿、锤柄落底板。
scene.support_geometry.parts 依次为挡板和底板，size_m 为半尺寸，位姿四元数为 xyzw。
head_object 和 handle_object 分别为锤头和锤柄表面接触点，用 tool 局部坐标表示；
head_support 和 handle_support 为它们在支架上的对应点，用支架局部坐标表示。
所有坐标为米制 [x,y,z]，两对对应点应能由 scene.tool_pose_in_support_frame 对齐。只返回约定的 JSON。"""
PROFILE = json.loads((ROOT / "vlm_prior_dataset/profiles/hammer.json").read_text())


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


def residual(x, pose):
    """两对接触点经 T_SO 对齐后的最大距离（米）。"""
    points = x.reshape(2, 2, 3)
    return float(np.linalg.norm(points[:, 0] @ pose[:3, :3].T + pose[:3, 3] - points[:, 1], axis=1).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, default=Path("weight/prior_dataset/v1/prior_knowledge.jsonl"))
    parser.add_argument("--vlm-config", type=Path, default=Path("vlm_reward/configs/vlm_qwen38_flash.yaml"))
    parser.add_argument("--max-residual", type=float, default=0.02, help="VLM 接触点与真实位姿的最大对齐误差（米）")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = None if os.environ.get("CODEX_VLM_SOCKET") else yaml.safe_load(args.vlm_config.read_text())
    with np.load(args.data_file) as source:
        bank = dict(source)
    roots = np.flatnonzero(np.isin(bank["source_type"], [1, 2]))
    models = {}
    for hammer_id in np.unique(bank["hammer_model_id"][roots]).tolist():
        model = hammer_scene_spec(SCENE, float(bank["hammer_head_extra_mass"]), hammer_id).compile()
        models[hammer_id] = model, mujoco.MjData(model)

    # 每个场景的 VLM 结果即时落盘，中断后重跑会跳过已标注场景。
    cache = args.output.with_suffix(".vlm.jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        done = {item["root_scene_id"]: item for item in map(json.loads, cache.read_text().splitlines())}
    gripper = gripper_geometry(PROFILE)
    hand = hand_image_inputs(ROOT / "data/gripper_picture")
    info = dict(gripper_description(ROOT / PROFILE["gripper_profile"]["model_xml"]),
                max_aperture_m=gripper["max_aperture_m"])
    priors = retrieve_priors(args.knowledge)["retrieved_priors"]
    schema = object_schema(kind=dict(type="integer", enum=[1, 2]), **dict.fromkeys(CONTACT_FIELDS, VECTOR))
    with TemporaryDirectory(prefix="regrasp_collect_") as directory, cache.open("a") as stream:
        for root in roots.tolist():
            if root in done:
                continue
            model = models[int(bank["hammer_model_id"][root])][0]
            context, visual, images = prepare_scene(bank, root, model, PROFILE, gripper, args.data_file,
                                                    Path(directory) / f"scene_{root:04d}.json")
            request, _ = grasp_request(context, visual, priors, info, len(hand))
            inputs = dict(request, tool=context["tool"], scene=context["scene"])
            result, response_id = design(config, PROMPT, inputs, images + hand,
                                         schema=schema, name="placement_keypoints", request_retries=2)
            done[root] = dict(root_scene_id=root, response_id=response_id, **result)
            print(json.dumps(done[root], ensure_ascii=False), file=stream, flush=True)
            print(f"keypoints: scene={root} hammer={int(bank['hammer_model_id'][root])} kind={result['kind']}",
                  flush=True)

    real, poses, x, errors = [], [], [], []
    for root in roots.tolist():
        model, data = models[int(bank["hammer_model_id"][root])]
        contact, pose = collect(model, data, bank["qpos"][root])
        real.append(contact)
        poses.append(pose)
        x.append(np.concatenate([done[root][key] for key in CONTACT_FIELDS]))
        errors.append(residual(x[-1], pose))
    errors = np.asarray(errors)
    keep = errors <= args.max_residual
    split = bank["split"][roots]
    np.savez(args.output, X=np.asarray(x, dtype=np.float32)[keep], T_SO=np.stack(poses)[keep],
             kind=np.array([done[root]["kind"] for root in roots])[keep], root_scene_id=roots[keep],
             split=split[keep], source_type=bank["source_type"][roots][keep],
             hammer_model_id=bank["hammer_model_id"][roots][keep],
             X_contact=np.asarray(real, dtype=np.float32)[keep], residual_m=errors[keep])
    print(dict(train=int((split[keep] == 0).sum()), validation=int((split[keep] == 1).sum()),
               rejected=int((~keep).sum()), median_residual_m=float(np.median(errors))))


if __name__ == "__main__":
    main()
