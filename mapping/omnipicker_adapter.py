"""从独立 OmniPicker / OmniPicker-3 XML 的 home 状态读取接触参考系和机构参数。"""

import mujoco
import numpy as np

FINGER_SIDES = ("narrow", "wide")
CONTACT_SITES = tuple(f"hand_{side}_contact_tip" for side in FINGER_SIDES)
OP3_SIDES = (("narrow", "2"), ("wide", "1"))
OP3_FIXED_JOINTS = (
    dict(name="joint15", parent_body="link14", body="link15"),
    dict(name="joint25", parent_body="link24", body="link25"),
)


def _is_op3(model):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint1") >= 0


def load_gripper_home(xml):
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return model, data


def home_gripper_reference(data):
    base = data.body("base_link")
    rotation = base.xmat.reshape(3, 3)
    tips = np.array([data.site(name).xpos for name in CONTACT_SITES])
    closing = rotation.T @ (tips[1] - tips[0])
    home_tcp_offset = rotation.T @ (tips.mean(axis=0) - base.xpos)
    # +Z 与现有抓姿解码接近轴一致；参考对向轴投影到其正交平面。
    approach = np.array([0., 0., 1.])
    closing -= np.dot(closing, approach) * approach
    closing /= np.linalg.norm(closing)
    reference = np.column_stack((closing, np.cross(approach, closing), approach))
    return reference, home_tcp_offset


def _base_support_height(model, data, default):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "base_collision_part1")
    if gid < 0 or model.geom_dataid[gid] < 0:
        return default
    base = data.body("base_link")
    mesh = model.geom_dataid[gid]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    local = ((vertices @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid])
             - base.xpos) @ base.xmat.reshape(3, 3)
    return float(local[:, 2].max())


def _op3_skeleton(data, support_height=0.0985):
    base = data.body("base_link")
    points = [base.xpos, data.joint("joint1").xanchor]
    keypoint_names = ["base_support_center", "joint1"]
    links, loops, tips = [(0, 1)], [], {}
    for side, idx in OP3_SIDES:
        site = f"hand_{side}_contact_tip"
        outer = f"hand_{side}_outer_tip"
        j2, pin3, j4, l5, j6, tip, outer_tip, j7, pin8 = range(len(points), len(points) + 9)
        points.extend((
            data.joint(f"joint{idx}2").xanchor, data.site(f"pin{idx}3").xpos,
            data.joint(f"joint{idx}4").xanchor, data.body(f"link{idx}5").xpos,
            data.joint(f"joint{idx}6").xanchor, data.site(site).xpos,
            data.site(outer).xpos, data.joint(f"joint{idx}7").xanchor,
            data.site(f"pin{idx}8").xpos,
        ))
        keypoint_names.extend((
            f"joint{idx}2", f"pin{idx}3", f"joint{idx}4", f"link{idx}5", f"joint{idx}6",
            site, outer, f"joint{idx}7", f"pin{idx}8",
        ))
        links.extend(((0, j4), (j4, l5), (l5, j6), (j6, tip), (tip, outer_tip)))
        loops.extend(((1, j2), (j2, pin3), (pin3, j4), (0, j7), (j7, pin8), (pin8, j6)))
        tips[site] = tip
    local_points = (np.asarray(points) - base.xpos) @ base.xmat.reshape(3, 3)
    # 两指之间的基座顶面中心，坐标单位为 m。
    local_points[0] = (0.0, 0.0, support_height)
    return local_points, keypoint_names, links, loops, tips


def gripper_skeleton(data):
    try:
        data.joint("joint1")
    except KeyError:
        pass
    else:
        local_points, _, links, loops, tips = _op3_skeleton(data)
        return local_points, links, loops, tips
    base = data.body("base_link")
    points = [base.xpos]
    links, loops, tips = [], [], {}
    for side, site in zip(FINGER_SIDES, CONTACT_SITES):
        first, second, third, tip, loop_joint, loop_end = range(len(points), len(points) + 6)
        points.extend(data.joint(f"hand_{side}{i}_joint").xanchor for i in (1, 2, 3))
        points.extend((data.site(site).xpos, data.joint(f"hand_{side}_loop_joint").xanchor,
                       data.site(f"hand_{side}_loop_tip").xpos))
        links.extend(((0, first), (first, second), (second, third), (third, tip)))
        loops.extend(((0, loop_joint), (loop_joint, loop_end), (loop_end, third)))
        tips[site] = tip
    local_points = (np.asarray(points) - base.xpos) @ base.xmat.reshape(3, 3)
    # 两指之间的基座前端支撑面中心，坐标单位为 m。
    local_points[0] = (0.0, 0.0, 0.0835)
    return local_points, links, loops, tips


def _joint_info(model, data, index, active_joints):
    jtype = mujoco.mjtJoint(int(model.jnt_type[index])).name.removeprefix("mjJNT_").lower()
    value = float(data.qpos[model.jnt_qposadr[index]])
    info = dict(
        name=model.joint(index).name,
        type=jtype,
        body=model.body(model.jnt_bodyid[index]).name,
        parent_body=model.body(model.body_parentid[model.jnt_bodyid[index]]).name,
        actuated=index in active_joints,
    )
    if jtype == "slide":
        info["home_position_m"] = value
        if model.jnt_limited[index]:
            info["range_m"] = model.jnt_range[index].tolist()
    else:
        info["home_angle_rad"] = value
        if model.jnt_limited[index]:
            info["range_rad"] = model.jnt_range[index].tolist()
    return info


def _actuator_info(model, index):
    info = dict(name=model.actuator(index).name, ctrlrange=model.actuator_ctrlrange[index].tolist())
    trntype = int(model.actuator_trntype[index])
    trnid = int(model.actuator_trnid[index, 0])
    if trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
        info["joint"] = model.joint(trnid).name
    elif trntype == int(mujoco.mjtTrn.mjTRN_TENDON):
        info["tendon"] = model.tendon(trnid).name
    if model.actuator_forcelimited[index] or np.any(model.actuator_forcerange[index] != 0):
        info["forcerange"] = model.actuator_forcerange[index].tolist()
    return info


def _equality_info(model, index):
    etype = mujoco.mjtEq(int(model.eq_type[index])).name.removeprefix("mjEQ_").lower()
    otype = (mujoco.mjtObj.mjOBJ_JOINT if etype == "joint"
             else mujoco.mjtObj(int(model.eq_objtype[index])))
    obj1 = mujoco.mj_id2name(model, otype, int(model.eq_obj1id[index]))
    obj2 = mujoco.mj_id2name(model, otype, int(model.eq_obj2id[index]))
    info = dict(name=model.equality(index).name, type=etype, obj1=obj1, obj2=obj2)
    if etype != "connect" or otype != mujoco.mjtObj.mjOBJ_SITE:
        info["data"] = model.eq_data[index].tolist()
    return info


def _active_joints(model):
    active = set()
    for i in range(model.nu):
        trntype = int(model.actuator_trntype[i])
        trnid = int(model.actuator_trnid[i, 0])
        if trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
            active.add(trnid)
        elif trntype == int(mujoco.mjtTrn.mjTRN_TENDON):
            adr = int(model.tendon_adr[trnid])
            for k in range(adr, adr + int(model.tendon_num[trnid])):
                if int(model.wrap_type[k]) == int(mujoco.mjtWrap.mjWRAP_JOINT):
                    active.add(int(model.wrap_objid[k]))
    return active


def gripper_description(xml):
    model, data = load_gripper_home(xml)
    reference, home_tcp_offset = home_gripper_reference(data)
    op3 = _is_op3(model)
    if op3:
        points, keypoint_names, links, loops, tips = _op3_skeleton(
            data, _base_support_height(model, data, 0.0985))
    else:
        points, links, loops, tips = gripper_skeleton(data)
        keypoint_names = ["base_support_center"]
        for side, site in zip(FINGER_SIDES, CONTACT_SITES):
            keypoint_names.extend(f"hand_{side}{i}_joint" for i in (1, 2, 3))
            keypoint_names.extend((site, f"hand_{side}_loop_joint", f"hand_{side}_loop_tip"))
    geom_names = [model.geom(i).name for i in range(model.ngeom)
                  if model.geom_contype[i] or model.geom_conaffinity[i]]
    springs = [i for i in range(model.njnt) if model.jnt_stiffness[i] > 0]
    active_joints = _active_joints(model)
    description = dict(
        name="omnipicker-3" if op3 else "omnipicker",
        type="parallel_two_finger" if op3 else "underactuated_two_finger",
        actuator_count=model.nu,
        actuators=[_actuator_info(model, i) for i in range(model.nu)],
        contact_parts=["proximal", "distal", "tip", "base"],
        collision_geoms=geom_names, contact_sites=list(CONTACT_SITES),
        joints=[_joint_info(model, data, i, active_joints) for i in range(model.njnt)],
        reference_rotation=reference.tolist(),
        home_tcp_offset_G_m=home_tcp_offset.tolist(),
        passive_springs=[dict(name=model.joint(i).name, stiffness=float(model.jnt_stiffness[i]),
                              springref=float(model.qpos_spring[model.jnt_qposadr[i]])) for i in springs],
        equalities=[_equality_info(model, i) for i in range(model.neq)],
        keypoints_G_m=points.tolist(), keypoint_names=keypoint_names,
        links=links, loop_links=loops, contact_keypoint_indices=tips,
    )
    if op3:
        description.update(
            dof=1,
            symmetric_parallel_pads=True,
            fixed_joints=[dict(item) for item in OP3_FIXED_JOINTS],
            contact_site_naming_note=(
                "hand_wide_* (+Y, link16/link17) and hand_narrow_* (-Y, link26/link27) "
                "are symmetric parallel finger pads; names are retained only for interface compatibility"
            ),
        )
    return description
