"""离线评估使用的知识读取、VLM 抓姿生成及执行位姿转换。"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
import yaml

from generation.grasp_hammer import candidate_to_mount
from hammer_rl.prepare import export_scene_context
from mapping.omnipicker_adapter import home_gripper_reference, load_gripper_home
from vlm_prior_dataset.adapters.hammer import _model_geometry, _rotation, _tool_frame
from vlm_prior_dataset.extract import _round_numbers
from vlm_prior_dataset.features import NORMALIZED_GEOMETRY, extract_features, pose, relative_pose
from vlm_prior_dataset.retrieve import retrieve_priors
from vlm_prior_dataset.schema import NUMBER, VECTOR, array_schema, object_schema
from vlm_reward.api_client import design
from vlm_reward.rgbd_context import rgbd_inputs

ROOT = Path(__file__).resolve().parents[1]

PROMPT = """你是本项目 OmniPicker 夹爪的锤子抓姿调整器。
根据唯一一张初始深度伪彩图、depth_camera 相机标定和 anygrasp_candidates 中的全部候选，
选择一个来源 candidate_id，并调整其位置、旋转、宽度或深度，得到适合抓住锤柄、
稳定抬升并完成固定三次敲击轨迹的完整抓姿。场景判断依据相机视野内的深度信息。
anygrasp_candidates 的 fields 是共用表头，rows 每行按 fields 顺序提供一个候选的全部字段值。
candidate_id 使用该列中的全局编号，不是 rows 行号；输入浮点数采用六位有效数字。
所有位置、宽度和深度单位为米。深度色标、无效值和分辨率见 depth_camera。
相机光学坐标为 x 向右、y 向下、z 向前；intrinsics 为 [fx, fy, cx, cy]。
像素 (u,v) 的米制深度 z 对应 p_camera=[(u-cx)*z/fx,(v-cy)*z/fy,z]，
p_world=R_camera*p_camera+camera_pos；R_camera 来自 wxyz 顺序的 camera_quat，
已经是光学相机到世界的旋转，不再翻转坐标轴。
输入与输出的 AnyGrasp translations、rotations 均沿用同一个世界坐标系。
translations 是 AnyGrasp 原始平移参考点，rotations 是右手正交旋转矩阵，
列 0 是接近方向，列 1 是开口方向，列 2 是两者的叉积。
候选 mount_pose_world 是世界坐标下的夹爪基座目标位姿，局部 +Z 为接近轴；
mount_pose_tool、planned_grasp_center_tool_m、approach_axis_tool、closing_axis_tool
仍是工具局部坐标下的辅助信息，位姿四元数采用 xyzw，不得将局部坐标直接当作世界坐标输出。
planned_grasp_center_tool_m 是计划中心而非实测接触点；grasp_region_s 从功能端到自由端。
候选的局部残差字段描述原候选，不限制本次调整。
候选 mount 位姿和计划中心已包含 depths 及额外 0.03 米深入量；
返回的 depths 仅为调整后的 AnyGrasp 原始深度，不预加这 0.03 米。
执行端会统一完成开度标定、TCP 到基座转换，并且只叠加一次额外深入量。
结合深度图中的锤柄、支架空间、接近及闭合方向、持握稳定性和敲击需求判断。
如果输入含 retrieved_priors，读取全部五字段知识，结合 knowledge_level、applicability 和 limitations
判断其对当前场景的适用性，再指导调整；未验证的跨工具迁移只作为假设。
返回来源 candidate_id、最终绝对抓姿 translations、rotations、widths、depths，
以及不超过40字符的中文短句 reason，仅说明主要选择或调整依据，不逐候选比较或展开推导。
返回的浮点数最多保留4位小数，去掉多余尾零；candidate_id 保持整数。
只输出单行紧凑 JSON，不添加说明文字或 Markdown。
"""


def scene_context(bank, scene_id, model, profile, gripper, depth_offset=0.0):
    """用缓存初态和现有几何/特征接口组装决策前信息。"""
    body_rotation = _rotation(bank["hammer_quat"][scene_id])
    tool_rotation = body_rotation * _tool_frame(profile)
    tool_position = (bank["hammer_pos"][scene_id]
                     + body_rotation.apply(profile["tool_frame"]["origin_body_local_m"]))
    tool_world = pose(tool_position, tool_rotation)
    support_world = pose(bank["support_pos"][scene_id], _rotation(bank["support_quat"][scene_id]))
    geometry, frame = _model_geometry(model, bank["handle_size"][scene_id], profile, gripper)
    tool = dict(tool_id=profile["tool_id"], tool_family=profile["tool_family"],
                graspable_part_type=profile["graspable_part"]["type"],
                geometry_features=geometry, tool_frame=frame)
    scene = dict(scene_id=scene_id, tool_pose_world=tool_world, support_pose_world=support_world,
                 tool_pose_in_support_frame=relative_pose(support_world, tool_world),
                 target_pose_world=pose(bank["target_pos"][scene_id], _rotation(bank["target_quat"][scene_id])),
                 support_geometry=dict(normal_local=profile["support_frame"]["normal_local"], parts=[
                     dict(size_m=model.geom(name).size.tolist(),
                          pose_support=pose(model.geom(name).pos, _rotation(model.geom(name).quat)))
                     for name in profile["support_frame"]["model_geoms"]]))
    candidates = []
    start, end = bank["offsets"][scene_id:scene_id + 2]
    for candidate_id in range(int(start), int(end)):
        raw = {key: bank[key][candidate_id].tolist()
               for key in ("translations", "rotations", "depths", "widths", "scores")}
        mount_position = bank["hammer_pos"][scene_id] + body_rotation.apply(bank["local_pos"][candidate_id])
        mount_rotation = body_rotation * _rotation(bank["local_quat"][candidate_id])
        mount_position += mount_rotation.apply([0, 0, depth_offset])
        mount_world = pose(mount_position, mount_rotation)
        center = (bank["translations"][candidate_id]
                  + (bank["depths"][candidate_id] + profile["gripper_profile"]["candidate_extra_depth_m"])
                  * bank["rotations"][candidate_id, :, 0])
        grasp = dict(planned_grasp_center_tool_m=tool_rotation.inv().apply(center - tool_position).tolist(),
                     approach_axis_tool=tool_rotation.inv().apply(mount_rotation.apply([0, 0, 1])).tolist(),
                     closing_axis_tool=tool_rotation.inv().apply(mount_rotation.apply(gripper["closing_axis"])).tolist(),
                     delta_translation_local_m=[0.0] * 3, delta_rotation_axis_angle_local_rad=[0.0] * 3)
        features = extract_features(dict(tool=tool, scene=scene, grasp=grasp, outcome={}), profile)
        candidates.append(dict(candidate_id=candidate_id, candidate_index=candidate_id - int(start),
                               **raw, mount_pose_world=mount_world,
                               mount_pose_tool=relative_pose(tool_world, mount_world),
                               gripper_open_ctrl=float(bank["open_ctrl"][candidate_id]),
                               **grasp, **{key: features[key] for key in (
                                   "grasp_region_s", "grasp_region_s_unclipped", "grasp_to_functional_end_distance")}))
    geometry.update({key: features[key] for key in NORMALIZED_GEOMETRY})
    return dict(task_family=profile["task_family"], tool=tool, scene=scene,
                gripper_profile=profile["gripper_profile"]["id"],
                candidate_extra_depth_m=profile["gripper_profile"]["candidate_extra_depth_m"],
                pose_quaternion_order="xyzw", anygrasp_candidates=candidates)


def gripper_geometry(profile):
    _, home = load_gripper_home(ROOT / profile["gripper_profile"]["model_xml"])
    reference, _ = home_gripper_reference(home)
    tips = np.array([home.site(name).xpos for name in profile["gripper_profile"]["contact_sites"]])
    return dict(closing_axis=reference[:, 0], max_aperture_m=float(np.linalg.norm(tips[1] - tips[0])))


def prepare_scene(bank, scene_id, model, profile, gripper, data_file, scene_file, depth_offset=0.0):
    export_scene_context(data_file, scene_id, scene_file)
    visual = json.loads(scene_file.read_text())
    np.save(scene_file.parent / visual["depth"], bank["depth"][scene_id, 0])
    visual.update(**{key: bank[key][scene_id].tolist() for key in
                     ("camera_pos", "camera_quat", "intrinsics")})
    visual["camera_quaternion_order"] = "wxyz"
    visual["rgb_intrinsics"] = (bank["intrinsics"][scene_id] * 8).tolist()
    visual, images = rgbd_inputs(visual, scene_file.parent, (0.1, 2.0))
    scene_file.write_text(json.dumps(visual, ensure_ascii=False, indent=2) + "\n")
    return scene_context(bank, scene_id, model, profile, gripper, depth_offset), visual, images[1:]


def grasp_request(context, visual, priors=None):
    candidates = context["anygrasp_candidates"]
    fields = list(candidates[0])
    depth_camera = {key: visual[key] for key in (
        "width", "height", "intrinsics", "camera_pos", "camera_quat",
        "camera_quaternion_order", "camera_frame", "depth_unit", "depth_invalid", "depth_visualization")}
    request = _round_numbers(dict(anygrasp_candidates=dict(
        fields=fields, rows=[[item[key] for key in fields] for item in candidates]),
        depth_camera=depth_camera, candidate_extra_depth_m=context["candidate_extra_depth_m"]))
    if priors is not None:
        request["retrieved_priors"] = _round_numbers(priors)
    schema = object_schema(candidate_id=dict(type="integer", enum=[item["candidate_id"] for item in candidates]),
                           translations=VECTOR, rotations=array_schema(VECTOR, 3), widths=NUMBER, depths=NUMBER,
                           reason=dict(type="string", maxLength=40))
    return request, schema


def grasp_decision(bank, scene_id, candidates, result, response_id, priors, extra_depth):
    candidate = candidates[result["candidate_id"] - int(bank["offsets"][scene_id])]
    final_grasp = {key: np.asarray([result[key]]) for key in ("translations", "rotations", "widths", "depths")}
    execution_pose = candidate_to_mount(final_grasp, 0, extra_depth=extra_depth)
    return dict(scene_id=scene_id, **result, candidate_index=candidate["candidate_index"],
                candidate=candidate, execution_pose={key: np.asarray(value).tolist()
                                                     for key, value in execution_pose.items()},
                action=[0.0] * 6, response_id=response_id, retrieved_priors=priors)


def generate_grasps(data_file, scenes, model, knowledge, config_file, directory, *,
                    concurrency=4, extra_depth=0.03):
    """按测试场景生成新抓姿，保留原始候选和知识来源供评估记录。"""
    with np.load(data_file) as source:
        bank = dict(source)
    config = yaml.safe_load(config_file.read_text())
    profile = json.loads((ROOT / "vlm_prior_dataset/profiles/hammer.json").read_text())
    depth_offset = extra_depth - profile["gripper_profile"]["candidate_extra_depth_m"]
    profile["gripper_profile"]["candidate_extra_depth_m"] = extra_depth
    prompt = PROMPT.replace("0.03", f"{extra_depth:g}")
    gripper = gripper_geometry(profile)
    directory.mkdir(parents=True, exist_ok=True)
    decisions = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = {}
        for scene_id in scenes:
            scene_file = directory / "scenes" / f"scene_{scene_id:04d}.json"
            context, visual, images = prepare_scene(
                bank, scene_id, model, profile, gripper, data_file, scene_file, depth_offset)
            priors = retrieve_priors(knowledge)["retrieved_priors"]
            request, schema = grasp_request(context, visual, priors)
            (directory / scene_file.with_suffix(".input.json").name).write_text(
                json.dumps(request, ensure_ascii=False, indent=2) + "\n")
            future = pool.submit(design, config, prompt, request, images, schema=schema, name="grasp_selection",
                                 diagnostic_path=directory / f"scene_{scene_id:04d}.response_error.json")
            pending[future] = (scene_id, context["anygrasp_candidates"], priors)
        for future in as_completed(pending):
            scene_id, candidates, priors = pending[future]
            result, response_id = future.result()
            decisions[scene_id] = grasp_decision(
                bank, scene_id, candidates, result, response_id, priors, extra_depth)
            print(f"vlm_prior: scene={scene_id}, candidate={result['candidate_id']}, reason={result['reason']}",
                  flush=True)
    return [decisions[scene_id] for scene_id in scenes]


def update_candidates(bank, decisions):
    """先更新候选缓存，再由原 reset 流程同步 seed、开度和 actor 观测。"""
    for item in decisions:
        scene_id, candidate_id = item["scene_id"], item["candidate_id"]
        body_rotation = _rotation(bank["hammer_quat"][scene_id].cpu().numpy())
        mount = item["execution_pose"]
        values = dict(
            local_pos=body_rotation.inv().apply(
                np.asarray(mount["mount_pos"]) - bank["hammer_pos"][scene_id].cpu().numpy()),
            local_quat=(body_rotation.inv() * _rotation(mount["mount_quat"])).as_quat()[[3, 0, 1, 2]],
            open_ctrl=mount["gripper_open_ctrl"], mount_pos=mount["mount_pos"], mount_quat=mount["mount_quat"],
            **{key: item[key] for key in ("translations", "rotations", "widths", "depths")})
        for key, value in values.items():
            bank[key][candidate_id] = bank[key].new_tensor(value)
    return [(item["scene_id"], item["candidate_id"]) for item in decisions]

