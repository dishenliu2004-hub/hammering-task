"""复用项目接口，导出单个缓存初态的完整 VLM 场景输入。"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from generation.actions import NUM_STRIKES
from generation.resets import STATE_FIELDS
from hammer_rl.env_cfg import SCENE, hammer_scene_spec
from hammer_rl.prepare import export_scene_context
from hammer_rl.vlm_grasp_selection import scene_context
from mapping.omnipicker_adapter import gripper_description, home_gripper_reference, load_gripper_home
from vlm_prior_dataset.adapters.hammer import _rotation
from vlm_prior_dataset.extract import _round_numbers
from vlm_prior_dataset.features import pose
from vlm_prior_dataset.retrieve import retrieve_priors
from vlm_reward.rgbd_context import rgbd_inputs


def scene_geometry(model, bank, scene_id):
    """读取同一缓存初态中桌面、目标主体和测力端盖的碰撞几何。"""
    data = mujoco.MjData(model)
    for name in STATE_FIELDS:
        getattr(data, name)[:] = bank[name][scene_id]
    mujoco.mj_forward(model, data)
    objects = []
    for name in ("table", "cylinder_graspable_cylinder", "cylinder_sensing_endcap"):
        body = model.body(name)
        parts = []
        for geom_id in range(int(body.geomadr[0]), int(body.geomadr[0] + body.geomnum[0])):
            if model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]:
                geom = model.geom(geom_id)
                parts.append(dict(
                    geom_id=geom_id, name=geom.name,
                    type=mujoco.mjtGeom(int(model.geom_type[geom_id])).name.removeprefix("mjGEOM_").lower(),
                    size_m=geom.size.tolist(), pose_body=pose(geom.pos, _rotation(geom.quat)),
                    friction=geom.friction.tolist()))
        objects.append(dict(body=name, pose_world=pose(data.xpos[body.id], _rotation(data.xquat[body.id])),
                            parts=parts))
    return objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--scene-id", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path)
    args = parser.parse_args()

    with np.load(args.data_file) as source:
        bank = dict(source)
    profile = json.loads((ROOT / "vlm_prior_dataset/profiles/hammer.json").read_text())
    spec = hammer_scene_spec(SCENE, float(bank["hammer_head_extra_mass"]))
    spec.geom("hammer_handle").size[:2] = bank["handle_size"][args.scene_id]
    spec.body("hammer_Object").pos = bank["reference_pos"][args.scene_id]
    spec.body("hammer_Object").quat = bank["reference_quat"][args.scene_id]
    model = spec.compile()
    gripper_xml = ROOT / profile["gripper_profile"]["model_xml"]
    _, home = load_gripper_home(gripper_xml)
    reference, _ = home_gripper_reference(home)
    tips = np.array([home.site(name).xpos for name in profile["gripper_profile"]["contact_sites"]])
    gripper = dict(closing_axis=reference[:, 0], max_aperture_m=float(np.linalg.norm(tips[1] - tips[0])))
    context = scene_context(bank, args.scene_id, model, profile, gripper)

    scene_file = args.output_dir.resolve() / f"scene_{args.scene_id:04d}.json"
    export_scene_context(args.data_file, args.scene_id, scene_file)
    visual = json.loads(scene_file.read_text())
    np.save(scene_file.parent / visual["depth"], bank["depth"][args.scene_id, 0])
    visual.update(**{key: bank[key][args.scene_id].tolist() for key in
                     ("camera_pos", "camera_quat", "intrinsics")})
    visual["camera_quaternion_order"] = "wxyz"
    visual["rgb_intrinsics"] = (bank["intrinsics"][args.scene_id] * 8).tolist()
    visual, images = rgbd_inputs(visual, scene_file.parent, (0.1, 2.0))
    visual["image_order"] = ["rgb", "depth_visualization"]
    scene_file.write_text(json.dumps(visual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    context.update(
        task=dict(description="一次抓姿决策后执行抓取、抬升、搬运、三次挥击、两次恢复、卸载与撤离。",
                  num_strikes=NUM_STRIKES,
                  success="三个击次均有效命中，且最终卸载阶段仍持有锤子。valid_strike 仅表示至少一击有效命中。",
                  trajectory="沿用 generation/actions.py 的固定轨迹规则；实际敲击位姿依赖抬升后的抓持关系。"),
        conventions=dict(
            source="MuJoCo 缓存初态、模型参数及规划几何；不包含本回合执行后结果。",
            units="位置、距离、尺寸、宽度、深度为 m；质量为 kg；惯量为 kg*m^2；轴角为 rad。",
            camera="camera_quat 为 wxyz，表示光学相机到世界的旋转；x 向右、y 向下、z 向前，不再翻转轴。",
            projection="intrinsics=[fx,fy,cx,cy]；p_camera=[(u-cx)*z/fx,(v-cy)*z/fy,z]；p_world=R_camera*p_camera+camera_pos。",
            poses="pose 中 quaternion_xyzw 为 xyzw；pose_world 位于世界系，pose_body 位于所属 body 系，pose_support 位于支架系。",
            tool="工具 +X 从柄的功能端指向自由端，+Z 指向平敲击面，+Y=+Z×+X；*_tool 字段位于工具系。",
            target="scene.target_pose_world 位于测力端面 site，其局部 +Z 为端面外法向；scene_geometry 中 pose_world 为各 body 的世界位姿。",
            candidates="fields 是共用表头，rows 按表头排列；candidate_id 是 bank 全局编号，candidate_index 是场景内编号。",
            anygrasp="translations 为世界系原始平移参考点；rotations 的列 0/1/2 为接近轴、开口轴及两者叉积。",
            depth="计划中心=translations+(depths+candidate_extra_depth_m)*rotations[:,0]；depths 不预加额外深入量。mount 和计划中心已计入额外深入量一次。",
            planned_geometry="计划抓持中心和 home 闭合轴不是实测接触；grasp_region_s 从功能端 0 到自由端 1，截断前值见 grasp_region_s_unclipped。",
            gripper="gripper 描述独立夹爪 home 构型，坐标位于基座系；gripper_max_aperture_m 是 home 指尖间距参考值。",
            sizes="box 的 size_m 为三轴半尺寸；cylinder 前两项为半径、半长度，第三项未使用；physics.handle_size 为 capsule 半径、圆柱段半长度。",
            inertia="tool.geometry_features.tool_inertia_kg_m2 是工具系下关于质心的惯量矩阵；visual.physics.tool_inertia_kg_m2 是惯性主轴系下的三个主惯量。",
            friction="friction 三分量沿用 MuJoCo 的滑动、扭转、滚动摩擦参数语义。"),
        visual=visual, tool_profile=profile, gripper=gripper_description(gripper_xml),
        scene_geometry=scene_geometry(model, bank, args.scene_id))
    if args.knowledge is not None:
        context.update(retrieve_priors(args.knowledge))
    candidates = context["anygrasp_candidates"]
    fields = list(candidates[0])
    context["anygrasp_candidates"] = dict(fields=fields, rows=[[item[key] for key in fields] for item in candidates])
    output = scene_file.with_suffix(".input.json")
    output.write_text(json.dumps(dict(context=_round_numbers(context), images=images),
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"VLM input: {output}")


if __name__ == "__main__":
    main()
