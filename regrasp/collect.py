"""将 VLM 工具特征、场景接触点云与稳定放置的真实位姿配对。"""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from generation.grippers import GRIPPERS, OMNIPICKER, OP3
from generation.hammer_generate import hammer_scene_spec
from generation.prepare import stratified_split
from hammer_rl.vlm_grasp_selection import ROOT, grasp_request, gripper_geometry, prepare_scene
from mapping.omnipicker_adapter import gripper_description
from vlm_prior_dataset.retrieve import retrieve_priors
from vlm_prior_dataset.schema import NUMBER, VECTOR, array_schema, object_schema
from vlm_reward.api_client import design
from vlm_reward.rgbd_context import hand_image_inputs
from .placement import transform
from .ranker import extract_contact_cloud, pack_tool_features

OP3_PROFILE = json.loads((ROOT / "vlm_prior_dataset/profiles/hammer.json").read_text())
# evaluate.py 仍使用原 OmniPicker 场景和夹爪。
PROFILE = dict(OP3_PROFILE, gripper_profile=dict(
    OP3_PROFILE["gripper_profile"], id="omnipicker_underactuated_two_finger",
    model_xml=str(GRIPPERS[OMNIPICKER].xml.relative_to(ROOT))))
GRIPPER_IMAGE = ROOT / "data/gripper_picture/omnipicker.png"
FEATURE_PROMPT = """结合深度图、夹爪结构、AnyGrasp 候选、tool 几何、scene.support_geometry 与 retrieved_priors，
提取工具功能特征并选择适合稳定放置、使握区下方留空的可见支撑和限位区域。所有长度和位置单位为米。
tool_info 用工具局部系表示：grasp_center 为可抓取区中心，grasp_axis 为其主轴单位向量，
grasp_size 为 [可用长度, 截面半径]；strike_center 为功能区中心，strike_half_extents 为沿工具三轴的包围盒半尺寸，
strike_axis 为载荷主轴单位向量，com 为工具重心。
contact_regions 至少给出一个包含可见支撑表面的区域，排除工具本身。每个区域是支架局部系下的轴对齐盒，
center_m 为中心，half_extents_m 为三轴半尺寸，留出足够厚度以覆盖深度采样点。
role_weight 承重面取 1.0，侧向限位面取 0.5。支架 parts 的 size_m 为半尺寸，位姿四元数为 xyzw。
只返回约定的 JSON。"""
PROMPT = "该离线场景中工具已稳定放置。" + FEATURE_PROMPT
FEATURE_SCHEMA = object_schema(
    tool_info=object_schema(grasp_center=VECTOR, grasp_axis=VECTOR, grasp_size=array_schema(NUMBER, 2),
                            strike_center=VECTOR, strike_half_extents=VECTOR, strike_axis=VECTOR, com=VECTOR),
    contact_regions=array_schema(object_schema(center_m=VECTOR, half_extents_m=VECTOR,
                                              role_weight=dict(NUMBER, enum=[1.0, 0.5]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--gripper", choices=GRIPPERS, default=OMNIPICKER, help="场景库对应的夹爪，默认 %(default)s")
    parser.add_argument("--resplit-seed", type=int, help="按摆放类型和锤子型号分层重划 20%% 验证集的随机种子")
    parser.add_argument("--knowledge", type=Path, default=Path("weight/prior_dataset/v1/prior_knowledge.jsonl"))
    parser.add_argument("--vlm-config", type=Path, default=Path("vlm_reward/configs/vlm_qwen38_flash.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = None if os.environ.get("CODEX_VLM_SOCKET") else yaml.safe_load(args.vlm_config.read_text())
    with np.load(args.data_file) as source:
        bank = dict(source)
    roots = np.flatnonzero(np.isin(bank["source_type"], [1, 2]))
    scene = GRIPPERS[args.gripper].scene
    models = {}
    for hammer_id in np.unique(bank["hammer_model_id"][roots]).tolist():
        models[hammer_id] = hammer_scene_spec(scene, float(bank["hammer_head_extra_mass"]), hammer_id).compile()

    # 每个场景的 VLM 结果即时落盘，中断后重跑会跳过已标注场景。
    cache = args.output.with_suffix(".vlm.jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        done = {item["root_scene_id"]: item for item in map(json.loads, cache.read_text().splitlines())}
    profile, image = PROFILE, GRIPPER_IMAGE
    if args.gripper == OP3:
        profile, image = OP3_PROFILE, ROOT / "data/gripper_picture/omnipicker3.png"
    gripper = gripper_geometry(profile)
    hand = hand_image_inputs(image)
    info = dict(gripper_description(ROOT / profile["gripper_profile"]["model_xml"]),
                max_aperture_m=gripper["max_aperture_m"])
    priors = retrieve_priors(args.knowledge)["retrieved_priors"]
    with TemporaryDirectory(prefix="regrasp_collect_") as directory, cache.open("a") as stream:
        for root in roots.tolist():
            if root in done:
                continue
            model = models[int(bank["hammer_model_id"][root])]
            context, visual, images = prepare_scene(bank, root, model, profile, gripper, args.data_file,
                                                    Path(directory) / f"scene_{root:04d}.json",
                                                    gripper_name=args.gripper)
            request, _ = grasp_request(context, visual, priors, info, len(hand))
            inputs = dict(request, tool=context["tool"], scene=context["scene"])
            result, response_id = design(config, PROMPT, inputs, images + hand,
                                         schema=FEATURE_SCHEMA, name="placement_keypoints", request_retries=2)
            done[root] = dict(root_scene_id=root, response_id=response_id, **result)
            print(json.dumps(done[root], ensure_ascii=False), file=stream, flush=True)
            print(f"keypoints: scene={root} hammer={int(bank['hammer_model_id'][root])} "
                  f"regions={len(result['contact_regions'])}", flush=True)

    tools, clouds, poses = [], [], []
    for root in roots.tolist():
        support_pose = transform(bank["support_pos"][root], bank["support_quat"][root])
        hammer_pose = transform(bank["hammer_pos"][root], bank["hammer_quat"][root])
        poses.append(np.linalg.solve(support_pose, hammer_pose))
        tools.append(pack_tool_features(done[root]["tool_info"], gripper["max_aperture_m"]))
        clouds.append(extract_contact_cloud(bank["depth"][root, 0], bank["intrinsics"][root],
                                            bank["camera_pos"][root], bank["camera_quat"][root],
                                            support_pose, done[root]["contact_regions"]))
    source_type = bank["source_type"][roots]
    hammer_ids = bank["hammer_model_id"][roots]
    split = bank["split"][roots]
    if args.resplit_seed is not None:
        split = stratified_split(source_type * 3 + hammer_ids, args.resplit_seed, validation_fraction=1 / 5)
    np.savez(args.output, tool_feat=np.stack(tools), contact_points=np.stack(clouds), T_SO=np.stack(poses),
             root_scene_id=roots, split=split, source_type=source_type, hammer_model_id=hammer_ids)
    print(dict(train=int((split == 0).sum()), validation=int((split == 1).sum())))


if __name__ == "__main__":
    main()
