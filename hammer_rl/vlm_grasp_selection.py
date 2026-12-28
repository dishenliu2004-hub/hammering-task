"""离线评估使用的知识读取、VLM 抓姿生成及执行位姿转换。"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from openai import APIConnectionError
import yaml

from generation.grasp_hammer import EXTRA_DEPTH, candidate_to_mount, op3_open_ctrl
from generation.grippers import GRIPPERS, OMNIPICKER, OP3
from generation.prepare import export_scene_context
from mapping.omnipicker_adapter import gripper_description, home_gripper_reference, load_gripper_home
from vlm_prior_dataset.adapters.hammer import _model_geometry, _rotation, _tool_frame
from vlm_prior_dataset.extract import _round_numbers
from vlm_prior_dataset.features import NORMALIZED_GEOMETRY, extract_features, pose, relative_pose
from vlm_prior_dataset.retrieve import retrieve_priors
from vlm_prior_dataset.schema import NUMBER, VECTOR, array_schema, object_schema
from vlm_reward.api_client import design
from vlm_reward.rgbd_context import (DEPTH_RANGE_M, depth_pointcloud, grasp_pointcloud_summary,
                                     hand_image_inputs, rgbd_inputs, scene_pointcloud_summary)

ROOT = Path(__file__).resolve().parents[1]
RETRIEVE_PRIORS_PROMPT = (ROOT / "vlm_prior_dataset/prompts/retrieve_priors.md").read_text(encoding="utf-8").strip()
GRIPPER_PROMPT = (ROOT / "vlm_reward/prompts/omnipicker-3_characteristics.md").read_text(encoding="utf-8").strip()

PROMPT = f"""你是本项目 OmniPicker-3 平行夹爪的锤子抓姿生成器。
按以下四步生成适合抓住锤柄、稳定抬升并完成固定三次敲击轨迹的完整抓姿：
1. 场景理解：读取第一张图像（初始深度伪彩图），结合 depth_camera 相机标定恢复相机视野内的三维场景，
辨识锤柄、锤头、支架和台面的位置、摆放状态与周围净空；场景判断只依据深度信息。
2. 夹爪特性理解：读取第二张图像（OmniPicker-3 夹爪连杆、关节与弹簧配置说明图，home 张开姿态）与 auxiliary_info.gripper，
结合下文“OmniPicker-3（OP3 P0）单自由度平行夹爪特性”，理解唯一主动移动副 joint1、被动铰链、近似平行四边形闭环连杆
与全关节无弹簧配置如何决定双指同步平动闭合与平行平贴夹持。
3. 抓姿知识学习：读取 anygrasp_candidates 中 AnyGrasp 预生成的全部抓姿，归纳它们在本场景中的
位置分布、接近与开口方向、宽度、深度和评分规律，作为抓姿生成的几何知识，而非仅从中挑选。
4. 先验融合生成：结合 retrieved_priors 中的先验知识与平行夹爪机构特性，在学到的抓姿规律上生成最终完整抓姿，
结果可以不同于任何单个候选。
图像按 reference_image_counts 的顺序排列：depth 为初始深度伪彩图，gripper 为夹爪结构图（仅用于理解机构，不是场景观测）。
auxiliary_info.gripper 来自夹爪 XML 的 home 张开状态：joints 为关节类型、主被动属性与 home 位姿（移动副单位为米 home_position_m，
旋转副单位为弧度 home_angle_rad），passive_springs 为被动弹簧列表（OmniPicker-3 全关节无弹簧为空），
equalities 为闭环 connect 约束，actuators 为单执行器及控制范围，keypoints_G_m 按 keypoint_names 给出夹爪基座坐标系 G
下的关键点（米，+Z 为接近轴，与候选 mount_pose_world 局部 +Z 一致），links 与 loop_links 为关键点连接关系，
reference_rotation 第 0 列为 G 系闭合方向，home_tcp_offset_G_m 为 home 时两指尖接触点中点，max_aperture_m 为 home 指尖间距。
夹爪特性与输出的对应：rotations 列 1（开口闭合方向）对应双侧对称平行指垫的对向方向（hand_narrow_* 与 hand_wide_* 仅为接口兼容命名，
两指几何与摩擦完全对称），列 0 为夹爪接近方向；widths 决定闭合前的指尖预张开度（开度越大，外侧肘部横向跨度越宽且闭合时指尖沿接近轴前伸越明显）；
translations 与 depths 沿列 0 共同决定锤柄相对平行指垫（proximal/distal/tip）、内侧连杆（link17/link27）与基座前端的深入位置。
净空允许时，优先让锤柄贴靠掌面，由两侧内连杆或近端指垫夹紧。避免单侧提前撞到台面、支架或锤头。
斜放时若正面深入受阻，比较绕柄从开放侧切入的方案。底部贴台时注意下方手指能否进入。
调整 rotations 后按新接近轴 a 和目标 TCP 重算 translations = TCP - (depths + candidate_extra_depth_m) × a，
并按新闭合方向上的可见截面宽度调整 widths。执行端按该开度重新标定基座位置。

{GRIPPER_PROMPT}

anygrasp_candidates 的 fields 是共用表头，rows 每行按 fields 顺序提供一个候选的全部字段值。
candidate_id 使用该列中的全局编号，不是 rows 行号；输入浮点数采用六位有效数字。
所有位置、宽度和深度单位为米。深度色标、无效值和分辨率见 depth_camera。
相机光学坐标为 x 向右、y 向下、z 向前；intrinsics 为 [fx, fy, cx, cy]。
像素 (u,v) 的米制深度 z 对应 p_camera=[(u-cx)*z/fx,(v-cy)*z/fy,z]，
p_world=R_camera*p_camera+camera_pos；R_camera 来自 wxyz 顺序的 camera_quat，
已经是光学相机到世界的旋转，不再翻转坐标轴。
scene_pointcloud 与候选中的 pc_* 字段均由初始深度图与相机标定直接反投影得到（纯观测点云几何摘要，单位米）：
scene_pointcloud 给出候选邻域 0.30 m 内可见点云的世界系包围盒、Z 分位数、水平支撑面高度分位数及竖直面包围盒与朝向相机法向；
各候选 pc_nearest_dist_m 为规划中心到最近可见点云距离，pc_jaw_pts/pc_jaw_span_m/pc_jaw_center_offset_m 为夹持区内可见点数、沿闭合轴跨度与对中偏移（无点为 null），
pc_finger_rail_pts/pc_palm_sweep_pts 为双指预抓进给轨道与基座扫掠区内的可见障碍点数，pc_beyond_clearance_m 为指尖前方沿接近轴净空（上限 0.10），pc_side_clearance_m 为 [-闭合, +闭合] 两侧指背净空（上限 0.08），pc_height_above_support_m 为规划中心高于正下方可见水平面的垂直净高。
输入与输出的 AnyGrasp translations、rotations 均沿用同一个世界坐标系。
translations 是 AnyGrasp 原始平移参考点（非抓取中心）；rotations 是按行排列的 3x3 右手正交旋转矩阵（det=1），
列 0 是接近方向 a，列 1 是开口闭合方向 b。先确认 a、b 正交且均为单位向量，
再按右手顺序计算 c = a × b = [ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx]。
按行输出 [[ax,bx,cx],[ay,by,cy],[az,bz,cz]]，核对 det(R) 约为 +1。颠倒叉积顺序会产生左手系。
候选 mount_pose_world 是世界坐标下的夹爪基座目标位姿，局部 +Z 为接近轴，位姿四元数采用 xyzw。
最终输出将直接执行。
mount_pose_tool、planned_grasp_center_tool_m、approach_axis_tool、closing_axis_tool
仍是工具局部坐标下的辅助信息（原点在可抓段中点，+X 指向自由端，+Z 指向敲击载荷方向），位姿四元数采用 xyzw，不得将局部坐标直接当作世界坐标输出。
planned_grasp_center_tool_m 是计划中心而非实测接触点；grasp_region_s 从功能端(0)到自由端(1)。
候选的局部残差字段恒为零占位，不限制本次生成。
候选的 mount 位姿和计划中心已包含 depths 及额外 0.03 米深入量，即世界系计划抓取中心为 translations+(depths+0.03)*列0；
返回的 depths 仅为生成的 AnyGrasp 原始深度，不预加这 0.03 米；widths 须在 [0.015, 0.1] 米标定范围内。
执行端会统一完成开度标定、TCP 到基座转换并只叠加一次额外深入量，随后从沿 -列0 后退 0.10 米的预抓位直线进给闭合，再沿世界 +Z 上抬 0.15 米进入挥击。
{RETRIEVE_PRIORS_PROMPT}
返回与最终抓姿最接近的参考候选 candidate_id、最终绝对抓姿 translations、rotations、widths、depths。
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
    xyz, normals = depth_pointcloud(bank["depth"][scene_id, 0], bank["intrinsics"][scene_id],
                                    bank["camera_pos"][scene_id], bank["camera_quat"][scene_id])
    candidates, centers = [], []
    start, end = bank["offsets"][scene_id:scene_id + 2]
    op3 = profile["gripper_profile"]["id"] == "omnipicker3_parallel_two_finger"
    controls = op3_open_ctrl(bank["widths"][start:end]) if op3 else bank["open_ctrl"][start:end]
    for candidate_id in range(start, end):
        raw = {key: bank[key][candidate_id].tolist()
               for key in ("translations", "rotations", "depths", "widths", "scores")}
        mount_position = bank["hammer_pos"][scene_id] + body_rotation.apply(bank["local_pos"][candidate_id])
        mount_rotation = body_rotation * _rotation(bank["local_quat"][candidate_id])
        mount_position += mount_rotation.apply([0, 0, depth_offset])
        mount_world = pose(mount_position, mount_rotation)
        center = (bank["translations"][candidate_id]
                  + (bank["depths"][candidate_id] + profile["gripper_profile"]["candidate_extra_depth_m"])
                  * bank["rotations"][candidate_id, :, 0])
        centers.append(center)
        grasp = dict(planned_grasp_center_tool_m=tool_rotation.inv().apply(center - tool_position).tolist(),
                     approach_axis_tool=tool_rotation.inv().apply(mount_rotation.apply([0, 0, 1])).tolist(),
                     closing_axis_tool=tool_rotation.inv().apply(mount_rotation.apply(gripper["closing_axis"])).tolist(),
                     delta_translation_local_m=[0.0] * 3, delta_rotation_axis_angle_local_rad=[0.0] * 3)
        features = extract_features(dict(tool=tool, scene=scene, grasp=grasp, outcome={}), profile)
        candidates.append(dict(candidate_id=candidate_id, candidate_index=candidate_id - int(start),
                               **raw, mount_pose_world=mount_world,
                               mount_pose_tool=relative_pose(tool_world, mount_world),
                               gripper_open_ctrl=float(controls[candidate_id - start]),
                               **grasp_pointcloud_summary(xyz, normals, center, bank["rotations"][candidate_id],
                                                          raw["widths"]),
                               **grasp, **{key: features[key] for key in (
                                   "grasp_region_s", "grasp_region_s_unclipped", "grasp_to_functional_end_distance")}))
    geometry.update({key: features[key] for key in NORMALIZED_GEOMETRY})
    return dict(task_family=profile["task_family"], tool=tool, scene=scene,
                scene_pointcloud=scene_pointcloud_summary(xyz, normals, centers),
                gripper_profile=profile["gripper_profile"]["id"],
                candidate_extra_depth_m=profile["gripper_profile"]["candidate_extra_depth_m"],
                pose_quaternion_order="xyzw", anygrasp_candidates=candidates)


def gripper_geometry(profile):
    _, home = load_gripper_home(ROOT / profile["gripper_profile"]["model_xml"])
    reference, _ = home_gripper_reference(home)
    tips = np.array([home.site(name).xpos for name in profile["gripper_profile"]["contact_sites"]])
    return dict(closing_axis=reference[:, 0], max_aperture_m=float(np.linalg.norm(tips[1] - tips[0])))


def prepare_scene(bank, scene_id, model, profile, gripper, data_file, scene_file, depth_offset=0.0,
                  *, gripper_name=OMNIPICKER):
    export_scene_context(data_file, scene_id, scene_file, gripper=gripper_name)
    visual = json.loads(scene_file.read_text())
    np.save(scene_file.parent / visual["depth"], bank["depth"][scene_id, 0])
    visual.update(**{key: bank[key][scene_id].tolist() for key in
                     ("camera_pos", "camera_quat", "intrinsics")})
    visual["camera_quaternion_order"] = "wxyz"
    visual, images = rgbd_inputs(visual, scene_file.parent, DEPTH_RANGE_M)
    return scene_context(bank, scene_id, model, profile, gripper, depth_offset), visual, images[1:]


def grasp_request(context, visual, priors, gripper_info, gripper_image_count=1):
    candidates = context["anygrasp_candidates"]
    fields = list(candidates[0])
    depth_camera = {key: visual[key] for key in (
        "width", "height", "intrinsics", "camera_pos", "camera_quat",
        "camera_quaternion_order", "camera_frame", "depth_unit", "depth_invalid", "depth_visualization")}
    request = _round_numbers(dict(anygrasp_candidates=dict(
        fields=fields, rows=[[item[key] for key in fields] for item in candidates]),
        depth_camera=depth_camera, scene_pointcloud=context["scene_pointcloud"], retrieved_priors=priors,
        candidate_extra_depth_m=context["candidate_extra_depth_m"],
        auxiliary_info=dict(gripper=gripper_info),
        reference_image_counts=dict(depth=1, gripper=gripper_image_count)))
    schema = object_schema(candidate_id=dict(type="integer", enum=[item["candidate_id"] for item in candidates]),
                           translations=VECTOR, rotations=array_schema(VECTOR, 3), widths=NUMBER, depths=NUMBER)
    return request, schema


def validate_grasp_rotation(result):
    """在执行转换前检查世界系旋转，保留 VLM 原始数值。"""
    rotation = np.asarray(result["rotations"], dtype=float)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("rotations 必须是有限的 3×3 数值矩阵")
    # 各分量四舍五入到四位小数时，允许微小的单位长度和正交误差。
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=5e-4, rtol=0):
        raise ValueError("rotations 的三列必须是相互正交的单位向量")
    if np.linalg.det(rotation) <= 0:
        raise ValueError("rotations 为左手系。列 2 必须为列 0（接近）× 列 1（闭合），按行输出矩阵")


def grasp_decision(scene_id, result, extra_depth, *, gripper=OMNIPICKER):
    final_grasp = {key: np.asarray([result[key]]) for key in ("translations", "rotations", "widths", "depths")}
    execution_pose = candidate_to_mount(final_grasp, 0, extra_depth=extra_depth, gripper=gripper)
    return dict(scene_id=scene_id, **result, execution_pose={key: np.asarray(value).tolist()
                                                             for key, value in execution_pose.items()})


def generate_grasps(data_file, scenes, models, knowledge, config_file, *, gripper_name=OP3,
                    concurrency=4, extra_depth=EXTRA_DEPTH, previous=(), save=None):
    """沿用已有抓姿，逐场景生成并保存缺少的抓姿。"""
    decisions = {item["scene_id"]: item for item in previous}
    remaining = [scene_id for scene_id in scenes if scene_id not in decisions]
    if not remaining:
        return [decisions[scene_id] for scene_id in scenes]

    with np.load(data_file) as source:
        bank = dict(source)
    config = None if os.environ.get("CODEX_VLM_SOCKET") else yaml.safe_load(config_file.read_text())
    profile = json.loads((ROOT / "vlm_prior_dataset/profiles/hammer.json").read_text())
    profile["gripper_profile"].update(
        id="omnipicker3_parallel_two_finger" if gripper_name == OP3 else "omnipicker_underactuated_two_finger",
        model_xml=str(GRIPPERS[gripper_name].xml.relative_to(ROOT)),
    )
    depth_offset = extra_depth - profile["gripper_profile"]["candidate_extra_depth_m"]
    profile["gripper_profile"]["candidate_extra_depth_m"] = extra_depth
    prompt = PROMPT
    if gripper_name == OMNIPICKER:
        legacy_gripper_prompt = (ROOT / "vlm_reward/prompts/gripper_characteristics.md").read_text(encoding="utf-8").strip()
        prompt = prompt.replace(GRIPPER_PROMPT, legacy_gripper_prompt)
    prompt = prompt.replace("0.03 米", f"{extra_depth:g} 米").replace("+0.03)", f"+{extra_depth:g})")
    gripper = gripper_geometry(profile)
    gripper_image = ("data/gripper_picture/omnipicker3.png" if gripper_name == OP3
                     else "data/gripper_picture/omnipicker.png")
    gripper_images = hand_image_inputs(ROOT / gripper_image)
    gripper_info = dict(gripper_description(ROOT / profile["gripper_profile"]["model_xml"]),
                        max_aperture_m=gripper["max_aperture_m"])
    pending = {}

    def collect(future):
        scene_id = pending.pop(future)
        error = future.exception()
        if error is not None:
            return scene_id, error
        result, _ = future.result()
        decisions[scene_id] = grasp_decision(scene_id, result, extra_depth, gripper=gripper_name)
        if save is not None:
            save([decisions[scene_id] for scene_id in scenes if scene_id in decisions])
        print(f"vlm_prior: scene={scene_id}, candidate={result['candidate_id']}", flush=True)

    with TemporaryDirectory(prefix="hammer_vlm_") as temporary, ThreadPoolExecutor(max_workers=concurrency) as pool:
        failure = None
        for scene_id in remaining:
            scene_file = Path(temporary) / f"scene_{scene_id:04d}.json"
            context, visual, images = prepare_scene(
                bank, scene_id, models[bank["hammer_model_id"][scene_id]], profile, gripper, data_file,
                scene_file, depth_offset, gripper_name=gripper_name)
            priors = retrieve_priors(knowledge)["retrieved_priors"]
            request, schema = grasp_request(context, visual, priors, gripper_info, len(gripper_images))
            future = pool.submit(design, config, prompt, request, images + gripper_images,
                                 schema=schema, name="grasp_selection", request_retries=2,
                                 validate_submission=validate_grasp_rotation)
            pending[future] = scene_id
            if len(pending) == concurrency:
                failure = collect(next(as_completed(pending)))
                if failure is not None:
                    break
        for future in as_completed(pending):
            error = collect(future)
            failure = failure or error
    if failure is not None:
        scene_id, error = failure
        if isinstance(error, APIConnectionError):
            model_name = (config or {}).get("model", "codex-local")
            raise RuntimeError(
                f"场景 {scene_id} 的 VLM 请求重试后仍无法连接（模型 {model_name}）。"
                "请检查 OPENAI_BASE_URL 和代理配置。"
            ) from error
        raise error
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

