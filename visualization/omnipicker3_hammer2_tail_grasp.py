"""在 MuJoCo 中可视化 OmniPicker-3 夹爪抓取悬空 hammer-2 锤柄尾部的场景。

场景特性：
- 使用 assets/hammer-2/hammer.xml 锤子模型，通过世界焊约束将其悬空水平放置（敲击面 +Z_hammer 朝下）。
- 使用 assets/grippers/omnipicker-3/omnipicker-3.xml 夹爪，从锤子敲击面的背面（-Z_hammer 侧，即上方）
  沿敲击面方向（+Z_hammer）垂直接近锤柄尾部。
- 自动对准锤柄尾部截面中心并推进至夹爪掌面（upper_shell / base_collision_part1/2）与锤柄实接触，
  随后施加最大闭合指令 ctrl = 1.0 使夹爪在物理约束下完全闭合至最紧状态。

运行方式：
    cd /home/ubuntu20/CodeMujoco/hammering-task
    conda activate hammer
    MUJOCO_GL=glfw python -m visualization.omnipicker3_hammer2_tail_grasp

也可直接以独立脚本运行：
    MUJOCO_GL=glfw python visualization/omnipicker3_hammer2_tail_grasp.py

常用参数：
    --grasp-x 0.085                  沿锤柄 +X 方向的抓取位置（米，默认 0.085，靠近柄尾）
    --hammer-height 0.32             悬空锤子中心高度（米，默认 0.32）
    --mode {visual,both,collision}   初始显示模式（默认 visual：不透明外观 + 敲击面红点标记）
    --animate                        启动时从张开预抓位完整演示“接近至掌面接触 -> 完全闭合”过程
    --show-contacts                  启动时显示接触点与接触力箭头
    --show-frames / --show-joints    启动时显示连杆坐标系 / 关节轴
    --release-weld                   闭合完成后释放悬空焊约束，在重力下验证抓取保持效果
    --save-dir DIR                   离屏渲染多视角预览图并保存（需搭配 MUJOCO_GL=osmesa 或 egl）
    --print-only                     仅在终端打印抓取与接触摘要，不启动 GUI

窗口内快捷键：
    V       切换显示预设（纯视觉 -> 半透明视觉+碰撞+站点 -> 仅碰撞+站点）
    P       重新播放“张开接近至掌面接触 -> 完全闭合到最死”动画
    K / O   手动发送完全闭合 (ctrl=1.0) / 全开 (ctrl=0.0) 指令
    W       切换锤子悬空焊约束（开：悬空固定 / 关：重力自由验证）
    R       直接重置回掌面接触且完全闭合的稳态
    Space   暂停 / 继续仿真步进
"""

import argparse
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HAMMER2_XML = REPO_ROOT / "assets/hammer-2/hammer.xml"
OP3_XML = REPO_ROOT / "assets/grippers/omnipicker-3/omnipicker-3.xml"

VIEW_MODES = ("visual", "both", "collision")
VIEW_LABELS = {
    "visual": "Opaque Visual + Strike Face Marker",
    "both": "Translucent Visual + Collision + Sites",
    "collision": "Collision + Sites only",
}

CONNECT_SITE_PAIRS = (
    ("gripper_pin13", "gripper_link14_pin"),
    ("gripper_pin18", "gripper_link16_pin"),
    ("gripper_pin23", "gripper_link24_pin"),
    ("gripper_pin28", "gripper_link26_pin"),
)

STATE_FIELDS = (
    "qpos",
    "qvel",
    "act",
    "ctrl",
    "mocap_pos",
    "mocap_quat",
    "eq_active",
    "qacc_warmstart",
)


def _name(model, obj_type, obj_id):
    return mujoco.mj_id2name(model, obj_type, obj_id) or f"#{obj_id}"


def build_scene_model(hammer_height=0.32):
    """构建悬空 hammer-2 与 OmniPicker-3 夹爪的独立 MuJoCo 模型。

    锤子姿态 quat="0 1 0 0"（绕世界 X 轴旋转 180°）：
    - 锤柄 +X_hammer 沿世界 +X（锤头在 -X，柄尾在 +X）；
    - 锤子敲击面 +Z_hammer 朝向世界 -Z（朝下）；
    - 敲击面背面 -Z_hammer 朝向世界 +Z（朝上）。
    夹爪同样设置 quat="0 1 0 0"，使其接近轴 +Z_gripper = +Z_hammer = -Z_world，
    即从敲击面背面（上方）垂直向下抓取锤柄。
    """
    xml = f"""
    <mujoco model="omnipicker3_hammer2_tail_grasp">
      <option timestep="0.002" integrator="implicitfast" cone="elliptic">
        <flag multiccd="disable"/>
      </option>
      <visual>
        <global offwidth="1280" offheight="960" azimuth="135" elevation="-18"/>
        <headlight diffuse="0.78 0.78 0.78" ambient="0.45 0.45 0.45" specular="0.22 0.22 0.22"/>
        <rgba haze="0.15 0.20 0.26 1"/>
        <map force="0.00015"/>
        <scale contactwidth="0.035" contactheight="0.012" forcewidth="0.018"
               framewidth="0.012" framelength="0.20" jointwidth="0.012" jointlength="0.15"/>
      </visual>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.32 0.43 0.55" rgb2="0.13 0.17 0.22"
                 width="256" height="1536"/>
        <texture type="2d" name="groundplane" builtin="checker"
                 rgb1="0.22 0.26 0.31" rgb2="0.16 0.19 0.23" width="300" height="300"/>
        <material name="groundplane" texture="groundplane" texrepeat="6 6" reflectance="0.08"/>
        <model name="gripper" file="{OP3_XML.resolve()}"/>
        <model name="hammer" file="{HAMMER2_XML.resolve()}"/>
      </asset>
      <worldbody>
        <light pos="0.45 -0.60 1.25" dir="-0.30 0.45 -1.0" diffuse="0.72 0.72 0.72"/>
        <light pos="-0.45 0.55 0.95" dir="0.35 -0.40 -0.65" diffuse="0.42 0.42 0.42"/>
        <geom name="floor" type="plane" size="0 0 0.05" pos="0 0 0"
              material="groundplane" contype="0" conaffinity="0"/>

        <body name="gripper_mount" mocap="true" pos="0.085 0 {hammer_height + 0.20:.4f}" quat="0 1 0 0"/>
        <body name="gripper_dynamic_base" pos="0.085 0 {hammer_height + 0.20:.4f}" quat="0 1 0 0">
          <freejoint name="gripper_base_free"/>
          <attach model="gripper" body="base_link" prefix="gripper_"/>
        </body>

        <frame pos="0 0 {hammer_height:.4f}" quat="0 1 0 0">
          <attach model="hammer" body="Object" prefix="hammer_"/>
        </frame>
      </worldbody>
      <equality>
        <weld name="gripper_target_weld" body1="gripper_mount" body2="gripper_dynamic_base"
              solref="0.004 1" solimp="0.98 0.995 0.001" torquescale="1"/>
        <weld name="suspend_hammer" body1="hammer_Object"
              solref="0.004 1" solimp="0.99 0.999 0.001"/>
      </equality>
    </mujoco>
    """
    return mujoco.MjSpec.from_string(xml).compile()


def _mesh_verts_in_body(model, data, gid, body_id):
    mesh_id = int(model.geom_dataid[gid])
    start = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    verts = model.mesh_vert[start:start + count]
    world = verts @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
    return (world - data.xpos[body_id]) @ data.xmat[body_id].reshape(3, 3)


def compute_palm_support_height(model, data):
    """计算夹爪掌面（upper_shell 顶面）在 base_link 局部 +Z 上的最大高度。"""
    base_id = model.body("gripper_base_link").id
    heights = []
    for gname in ("gripper_base_collision_part1", "gripper_base_collision_part2"):
        gid = model.geom(gname).id
        local = _mesh_verts_in_body(model, data, gid, base_id)
        heights.append(float(local[:, 2].max()))
    return max(heights)


def compute_handle_tail_reference(model, data, grasp_x, half_window=0.025):
    """在锤子局部坐标系下提取柄尾窗口内的横向中心 Y 与敲击背面边界 Z_min。"""
    obj_id = model.body("hammer_Object").id
    handle_body = model.body("hammer_handle_collision").id
    start = int(model.body_geomadr[handle_body])
    count = int(model.body_geomnum[handle_body])
    verts = np.vstack([
        _mesh_verts_in_body(model, data, gid, obj_id)
        for gid in range(start, start + count)
    ])
    x_min_all, x_max_all = float(verts[:, 0].min()), float(verts[:, 0].max())
    if not (x_min_all <= grasp_x <= x_max_all):
        raise ValueError(
            f"--grasp-x={grasp_x:.4f} 超出锤柄碰撞网格范围 [{x_min_all:.4f}, {x_max_all:.4f}] m"
        )
    mask = np.abs(verts[:, 0] - grasp_x) <= half_window
    sub = verts[mask] if np.any(mask) else verts
    y_center = 0.5 * float(sub[:, 1].min() + sub[:, 1].max())
    z_back = float(sub[:, 2].min())
    return y_center, z_back, (x_min_all, x_max_all)


def _has_palm_handle_contact(model, data):
    for ci in range(data.ncon):
        con = data.contact[ci]
        g1 = _name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
        g2 = _name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
        pair = (g1, g2)
        if any("base_collision" in n for n in pair) and any("hammer_handle" in n for n in pair):
            return True
    return False


def capture_state(data):
    return {name: getattr(data, name).copy() for name in STATE_FIELDS}


def restore_state(model, data, snapshot):
    for name in STATE_FIELDS:
        getattr(data, name)[:] = snapshot[name]
    data.time = 0.0
    mujoco.mj_forward(model, data)


def solve_tail_palm_grasp(model, grasp_x, pregrasp_clearance=0.08, settle_steps=1200):
    """求解“从敲击面背面接近 -> 掌面接触锤柄 -> 夹爪完全闭合到最死”的物理状态。"""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    support_height = compute_palm_support_height(model, data)
    y_center_local, z_back_local, handle_x_range = compute_handle_tail_reference(
        model, data, grasp_x
    )

    h_pos = data.body("hammer_Object").xpos.copy()
    h_rot = data.body("hammer_Object").xmat.reshape(3, 3).copy()
    h_quat = data.body("hammer_Object").xquat.copy()
    approach_world = h_rot[:, 2]  # +Z_hammer（由敲击面背面指向敲击面）

    handle_center_world = h_pos + h_rot @ np.array([grasp_x, y_center_local, 0.0])
    approx_contact_offset = -z_back_local + support_height
    start_pos = handle_center_world - (approx_contact_offset + pregrasp_clearance) * approach_world
    target_quat = h_quat.copy()

    mocap_id = int(model.body("gripper_mount").mocapid[0])
    base_qadr = int(model.joint("gripper_base_free").qposadr[0])
    act_id = int(model.actuator("gripper_gripper_actuator").id)

    data.mocap_pos[mocap_id] = start_pos
    data.mocap_quat[mocap_id] = target_quat
    data.qpos[base_qadr:base_qadr + 3] = start_pos
    data.qpos[base_qadr + 3:base_qadr + 7] = target_quat
    data.ctrl[act_id] = 0.0
    mujoco.mj_forward(model, data)

    open_state = capture_state(data)

    # 沿 +Z_hammer 方向缓慢推进直至掌面（upper_shell）与锤柄产生真实接触。
    step_m = 0.0002
    max_steps = int(round((pregrasp_clearance + 0.04) / step_m))
    pos = start_pos.copy()
    touched = False
    for _ in range(max_steps):
        pos = pos + step_m * approach_world
        data.mocap_pos[mocap_id] = pos
        mujoco.mj_step(model, data)
        if _has_palm_handle_contact(model, data):
            touched = True
            break

    if not touched:
        raise RuntimeError(
            f"在 grasp_x={grasp_x:.4f} m 未检测到夹爪掌面与锤柄接触，请检查 --grasp-x 参数。"
        )

    seat_pos = pos.copy()

    # 保持掌面接触位姿，施加最大闭合指令 ctrl = 1.0 并步进至稳态（完全闭合到最死）。
    data.mocap_pos[mocap_id] = seat_pos
    data.ctrl[act_id] = 1.0
    for _ in range(settle_steps):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    closed_state = capture_state(data)
    meta = {
        "grasp_x": grasp_x,
        "y_center_local": y_center_local,
        "handle_x_range": handle_x_range,
        "support_height": support_height,
        "start_pos": start_pos,
        "seat_pos": seat_pos,
        "target_quat": target_quat,
        "approach_world": approach_world,
    }
    return data, open_state, closed_state, meta


def colorize_debug_elements(model):
    """在内存中为碰撞网格、敲击面标记及站点着色，不改动磁盘 XML。"""
    orig_visual_rgba = {}
    for gid in range(model.ngeom):
        gname = _name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        group = int(model.geom_group[gid])
        if group == 2:
            orig_visual_rgba[gid] = model.geom_rgba[gid].copy()
        elif group == 3:
            if "fingertip_proximal" in gname:
                model.geom_rgba[gid] = (0.95, 0.35, 0.25, 0.65)
            elif "fingertip_distal" in gname:
                model.geom_rgba[gid] = (0.18, 0.85, 0.38, 0.65)
            elif "fingertip_tip" in gname:
                model.geom_rgba[gid] = (0.18, 0.65, 0.98, 0.65)
            elif "base_collision" in gname:
                model.geom_rgba[gid] = (0.10, 0.85, 0.90, 0.65)
            elif "loop_collision" in gname:
                model.geom_rgba[gid] = (0.98, 0.72, 0.15, 0.70)
            elif "hammer_handle" in gname:
                model.geom_rgba[gid] = (1.00, 0.82, 0.12, 0.65)
            elif "hammer_head" in gname:
                model.geom_rgba[gid] = (0.45, 0.48, 0.55, 0.55)
            else:
                model.geom_rgba[gid] = (0.85, 0.65, 0.25, 0.35)

    for sid in range(model.nsite):
        sname = _name(model, mujoco.mjtObj.mjOBJ_SITE, sid)
        if sname == "hammer_strike_face_center":
            model.site_group[sid] = 1
            model.site_rgba[sid] = (0.95, 0.18, 0.12, 0.92)
            model.site_size[sid, 0] = 0.0055
        elif sname == "hammer_head_center":
            model.site_group[sid] = 0
            model.site_rgba[sid] = (0.20, 0.95, 0.35, 0.90)
            model.site_size[sid, 0] = 0.0040
        elif "contact_tip" in sname:
            model.site_rgba[sid] = (1.0, 0.15, 0.15, 1.0)
            model.site_size[sid, 0] = 0.0030
        elif "outer_tip" in sname:
            model.site_rgba[sid] = (0.10, 0.95, 0.95, 1.0)
            model.site_size[sid, 0] = 0.0028
        elif "pin" in sname:
            model.site_rgba[sid] = (0.95, 0.20, 0.85, 0.95)
            model.site_size[sid, 0] = 0.0025
        else:
            model.site_rgba[sid] = (1.0, 0.92, 0.15, 0.95)
            model.site_size[sid, 0] = 0.0020

    return orig_visual_rgba


def apply_view_mode(model, opt, orig_visual_rgba, mode):
    """切换纯视觉 / 半透明视觉+碰撞+站点 / 仅碰撞+站点显示预设。"""
    opt.sitegroup[1] = 1  # 始终保留敲击面中心红点标记
    if mode == "both":
        for gid, rgba in orig_visual_rgba.items():
            model.geom_rgba[gid] = (*rgba[:3], 0.30)
        opt.geomgroup[2] = 1
        opt.geomgroup[3] = 1
        opt.sitegroup[0] = 1
    elif mode == "collision":
        for gid, rgba in orig_visual_rgba.items():
            model.geom_rgba[gid] = rgba
        opt.geomgroup[2] = 0
        opt.geomgroup[3] = 1
        opt.sitegroup[0] = 1
    else:  # visual
        for gid, rgba in orig_visual_rgba.items():
            model.geom_rgba[gid] = rgba
        opt.geomgroup[2] = 1
        opt.geomgroup[3] = 0
        opt.sitegroup[0] = 0


def measure_grasp_metrics(model, data, support_height):
    """汇总夹爪行程、开度、执行器推力、掌面接触判定、连杆夹紧力及闭环误差。"""
    stroke_mm = float(data.joint("gripper_joint1").qpos[0]) * 1000.0
    act_id = int(model.actuator("gripper_gripper_actuator").id)
    ctrl = float(data.ctrl[act_id])
    act = float(data.act[0]) if model.na > 0 else ctrl
    act_force = float(data.actuator_force[act_id])

    wide_ct = data.site("gripper_hand_wide_contact_tip").xpos
    narrow_ct = data.site("gripper_hand_narrow_contact_tip").xpos
    opening_mm = float(np.linalg.norm(wide_ct - narrow_ct)) * 1000.0

    loop_err_mm = max(
        float(np.linalg.norm(data.site(a).xpos - data.site(b).xpos)) * 1000.0
        for a, b in CONNECT_SITE_PAIRS
    )

    base_id = model.body("gripper_base_link").id
    base_pos = data.xpos[base_id]
    base_z = data.xmat[base_id].reshape(3, 3)[:, 2]

    palm_p1_fn = 0.0
    palm_p2_fn = 0.0
    wide_loop_fn = 0.0
    narrow_loop_fn = 0.0
    pad_fn = 0.0
    palm_seated = False
    palm_dh_list = []
    palm_angle_list = []
    contacts = []

    for ci in range(data.ncon):
        con = data.contact[ci]
        g1 = _name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
        g2 = _name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
        f6 = np.zeros(6)
        mujoco.mj_contactForce(model, data, ci, f6)
        fn = float(f6[0])
        contacts.append((g1, g2, float(con.dist) * 1000.0, fn))

        pair = (g1, g2)
        if any("hammer_handle" in n for n in pair):
            if any("base_collision_part1" in n for n in pair):
                palm_p1_fn += fn
            if any("base_collision_part2" in n for n in pair):
                palm_p2_fn += fn
            if any("base_collision" in n for n in pair):
                height = float(np.dot(con.pos - base_pos, base_z))
                normal = con.frame[:3].copy()
                if "hammer_handle" in g1:
                    normal = -normal
                align = float(np.dot(normal, base_z))
                dh_mm = (height - support_height) * 1000.0
                angle_deg = float(np.degrees(np.arccos(np.clip(align, -1.0, 1.0))))
                palm_dh_list.append(dh_mm)
                palm_angle_list.append(angle_deg)
                if abs(fn) >= 0.1 and abs(dh_mm) <= 2.0 and align >= np.sqrt(3.0) / 2.0:
                    palm_seated = True
            if any("wide_loop" in n for n in pair):
                wide_loop_fn += fn
            if any("narrow_loop" in n for n in pair):
                narrow_loop_fn += fn
            if any("fingertip" in n for n in pair):
                pad_fn += fn

    return {
        "stroke_mm": stroke_mm,
        "ctrl": ctrl,
        "act": act,
        "act_force_n": act_force,
        "opening_mm": opening_mm,
        "loop_err_mm": loop_err_mm,
        "palm_p1_fn": palm_p1_fn,
        "palm_p2_fn": palm_p2_fn,
        "palm_total_fn": palm_p1_fn + palm_p2_fn,
        "palm_seated": palm_seated,
        "palm_dh_mm": float(np.mean(palm_dh_list)) if palm_dh_list else float("nan"),
        "palm_angle_deg": float(np.mean(palm_angle_list)) if palm_angle_list else float("nan"),
        "wide_loop_fn": wide_loop_fn,
        "narrow_loop_fn": narrow_loop_fn,
        "pad_fn": pad_fn,
        "ncon": int(data.ncon),
        "contacts": contacts,
    }


def print_summary(model, data, meta, metrics):
    h_pos = data.body("hammer_Object").xpos
    strike_pos = data.site("hammer_strike_face_center").xpos
    head_pos = data.site("hammer_head_center").xpos
    strike_dir = strike_pos - head_pos
    strike_dir /= np.linalg.norm(strike_dir)
    base_z = data.body("gripper_base_link").xmat.reshape(3, 3)[:, 2]
    approach_align_deg = float(
        np.degrees(np.arccos(np.clip(np.dot(base_z, strike_dir), -1.0, 1.0)))
    )

    print("=== OmniPicker-3 x Hammer-2 Tail Grasp (Suspended) ===")
    print(f"Hammer XML   : {HAMMER2_XML}")
    print(f"Gripper XML  : {OP3_XML}")
    print(
        f"Hammer pose  : pos=({h_pos[0]:+.4f}, {h_pos[1]:+.4f}, {h_pos[2]:+.4f}) m | "
        f"handle X=[{meta['handle_x_range'][0]*1000:.1f}, {meta['handle_x_range'][1]*1000:.1f}] mm"
    )
    print(
        f"Grasp target : x={meta['grasp_x']*1000:.1f} mm (tail), "
        f"y_center={meta['y_center_local']*1000:+.2f} mm, "
        f"palm support_h={meta['support_height']*1000:.2f} mm"
    )
    print(
        f"Approach dir : +Z_gripper=({base_z[0]:+.3f}, {base_z[1]:+.3f}, {base_z[2]:+.3f}) | "
        f"strike_face dir=({strike_dir[0]:+.3f}, {strike_dir[1]:+.3f}, {strike_dir[2]:+.3f}) | "
        f"angle={approach_align_deg:.2f} deg (from strike-face back -> strike face)"
    )
    print(
        f"Closure      : ctrl={metrics['ctrl']:.3f}, act={metrics['act']:.4f}, "
        f"joint1={metrics['stroke_mm']:.3f} mm, jaw_opening={metrics['opening_mm']:.2f} mm, "
        f"actuator_force={metrics['act_force_n']:+.1f} N, loop_err={metrics['loop_err_mm']:.3f} mm"
    )
    print(
        f"Palm contact : seated={metrics['palm_seated']} | "
        f"part1={metrics['palm_p1_fn']:.1f} N, part2={metrics['palm_p2_fn']:.1f} N "
        f"(total={metrics['palm_total_fn']:.1f} N) | "
        f"dh={metrics['palm_dh_mm']:+.2f} mm, normal_angle={metrics['palm_angle_deg']:.1f} deg"
    )
    print(
        f"Clamp forces : wide_loop(+Y)={metrics['wide_loop_fn']:.1f} N, "
        f"narrow_loop(-Y)={metrics['narrow_loop_fn']:.1f} N, pads={metrics['pad_fn']:.1f} N"
    )
    print(f"Active contacts ({metrics['ncon']}):")
    for idx, (g1, g2, dist_mm, fn) in enumerate(metrics["contacts"]):
        print(f"  [{idx:2d}] {g1:<36s} <-> {g2:<24s} dist={dist_mm:+.3f} mm  fn={fn:6.2f} N")


def save_preview_renders(model, data, meta, save_dir, mode, show_contacts, orig_visual_rgba):
    from PIL import Image

    save_dir.mkdir(parents=True, exist_ok=True)
    h_pos = data.body("hammer_Object").xpos
    grasp_x = meta["grasp_x"]

    opt = mujoco.MjvOption()
    apply_view_mode(model, opt, orig_visual_rgba, mode)
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(show_contacts)
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = int(show_contacts)

    views = (
        ("oblique.png", [0.00, 0.0, h_pos[2] + 0.02], 0.46, 138.0, -18.0),
        ("side.png", [-0.02, 0.0, h_pos[2] + 0.02], 0.54, 90.0, -6.0),
        ("tail_end.png", [grasp_x, 0.0, h_pos[2] + 0.01], 0.25, 180.0, -6.0),
        ("tail_oblique.png", [grasp_x, 0.0, h_pos[2] + 0.01], 0.28, 152.0, -14.0),
    )
    with mujoco.Renderer(model, height=720, width=960) as renderer:
        cam = mujoco.MjvCamera()
        for fname, lookat, dist, az, el in views:
            cam.lookat[:] = lookat
            cam.distance = dist
            cam.azimuth = az
            cam.elevation = el
            renderer.update_scene(data, camera=cam, scene_option=opt)
            out_path = save_dir / fname
            Image.fromarray(renderer.render()).save(out_path)
            print(f"Saved preview image: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="可视化 OmniPicker-3 从敲击面背面抓取悬空 hammer-2 锤柄尾部（掌面接触+完全闭合）"
    )
    parser.add_argument(
        "--grasp-x",
        type=float,
        default=0.085,
        help="沿锤柄 +X 方向的抓取位置（米，默认 0.085，柄尾范围约 0.065~0.095）",
    )
    parser.add_argument(
        "--hammer-height",
        type=float,
        default=0.32,
        help="悬空锤子中心高度（米，默认 0.32）",
    )
    parser.add_argument(
        "--mode",
        choices=VIEW_MODES,
        default="visual",
        help="初始几何显示预设（默认 visual，按 V 切换半透明/碰撞视图）",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="启动时播放“张开接近至掌面接触 -> 完全闭合到最死”动画",
    )
    parser.add_argument("--show-contacts", action="store_true", help="启动时显示接触点与接触力")
    parser.add_argument("--show-frames", action="store_true", help="启动时显示连杆坐标系")
    parser.add_argument("--show-joints", action="store_true", help="启动时显示关节轴")
    parser.add_argument(
        "--release-weld",
        action="store_true",
        help="闭合稳态后关闭悬空焊约束，在重力下验证夹爪单独保持锤子",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="离屏渲染多视角截图到指定目录（不打开 GUI 窗口）",
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="仅打印抓取与接触指标摘要，不启动 GUI",
    )
    args = parser.parse_args()

    model = build_scene_model(hammer_height=args.hammer_height)
    orig_visual_rgba = colorize_debug_elements(model)
    data, open_state, closed_state, meta = solve_tail_palm_grasp(model, grasp_x=args.grasp_x)

    weld_id = int(model.equality("suspend_hammer").id)
    mocap_id = int(model.body("gripper_mount").mocapid[0])
    act_id = int(model.actuator("gripper_gripper_actuator").id)

    if args.release_weld:
        data.eq_active[weld_id] = 0
        for _ in range(500):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

    metrics = measure_grasp_metrics(model, data, meta["support_height"])
    print_summary(model, data, meta, metrics)

    if args.save_dir is not None:
        save_preview_renders(
            model, data, meta, args.save_dir, args.mode, args.show_contacts, orig_visual_rgba
        )
        return

    if args.print_only:
        return

    dt = float(model.opt.timestep)
    substeps = max(1, int(round((1.0 / 60.0) / dt)))
    approach_duration = 0.8
    close_duration = 1.4

    state = {
        "mode_idx": VIEW_MODES.index(args.mode),
        "mode_dirty": True,
        "paused": False,
        "reset_req": False,
        "replay_req": args.animate,
        "toggle_weld": False,
        "set_ctrl": None,
        "anim_phase": "idle",
        "anim_t": 0.0,
    }

    if args.animate:
        restore_state(model, data, open_state)

    def key_callback(key):
        if key == ord("V"):
            state["mode_idx"] = (state["mode_idx"] + 1) % len(VIEW_MODES)
            state["mode_dirty"] = True
        elif key == ord("P"):
            state["replay_req"] = True
        elif key == ord("O"):
            state["anim_phase"] = "idle"
            state["set_ctrl"] = 0.0
        elif key == ord("K"):
            state["anim_phase"] = "idle"
            state["set_ctrl"] = 1.0
        elif key == ord("W"):
            state["toggle_weld"] = True
        elif key == ord("R"):
            state["reset_req"] = True
        elif key == 32:  # Space
            state["paused"] = not state["paused"]

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0.01, 0.0, args.hammer_height + 0.02)
            viewer.cam.distance = 0.48
            viewer.cam.azimuth = 138.0
            viewer.cam.elevation = -18.0
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = int(args.show_joints)
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(args.show_contacts)
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = int(args.show_contacts)
            if args.show_frames:
                viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY

        while viewer.is_running():
            frame_start = time.monotonic()
            with viewer.lock():
                if state["mode_dirty"]:
                    apply_view_mode(
                        model, viewer.opt, orig_visual_rgba, VIEW_MODES[state["mode_idx"]]
                    )
                    state["mode_dirty"] = False

                if state["reset_req"]:
                    restore_state(model, data, closed_state)
                    if args.release_weld:
                        data.eq_active[weld_id] = 0
                    state["anim_phase"] = "idle"
                    state["anim_t"] = 0.0
                    state["reset_req"] = False

                if state["replay_req"]:
                    restore_state(model, data, open_state)
                    data.eq_active[weld_id] = 1
                    state["anim_phase"] = "approach"
                    state["anim_t"] = 0.0
                    state["replay_req"] = False

                if state["toggle_weld"]:
                    data.eq_active[weld_id] = 0 if data.eq_active[weld_id] else 1
                    state["toggle_weld"] = False

                if state["set_ctrl"] is not None:
                    data.ctrl[act_id] = state["set_ctrl"]
                    state["set_ctrl"] = None

                if not state["paused"]:
                    for _ in range(substeps):
                        if state["anim_phase"] == "approach":
                            state["anim_t"] += dt
                            u = min(1.0, state["anim_t"] / approach_duration)
                            smooth = u * u * (3.0 - 2.0 * u)
                            data.mocap_pos[mocap_id] = (
                                meta["start_pos"] + smooth * (meta["seat_pos"] - meta["start_pos"])
                            )
                            data.ctrl[act_id] = 0.0
                            if u >= 1.0:
                                state["anim_phase"] = "close"
                                state["anim_t"] = 0.0
                        elif state["anim_phase"] == "close":
                            state["anim_t"] += dt
                            data.mocap_pos[mocap_id] = meta["seat_pos"]
                            data.ctrl[act_id] = 1.0
                            if state["anim_t"] >= close_duration:
                                state["anim_phase"] = "idle"
                        mujoco.mj_step(model, data)

                metrics = measure_grasp_metrics(model, data, meta["support_height"])
                weld_on = bool(data.eq_active[weld_id])

            mode_name = VIEW_MODES[state["mode_idx"]]
            status = state["anim_phase"].upper() if state["anim_phase"] != "idle" else "HOLD (FULLY CLOSED)"
            if state["paused"]:
                status += " [PAUSED]"
            palm_str = (
                f"SEATED ({metrics['palm_total_fn']:.1f} N, dh={metrics['palm_dh_mm']:+.2f} mm)"
                if metrics["palm_seated"]
                else f"NO ({metrics['palm_total_fn']:.1f} N)"
            )

            viewer.set_texts((
                mujoco.mjtFontScale.mjFONTSCALE_100.value,
                mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
                "OmniPicker-3 x Hammer-2\nApproach\nView (V)\nStatus\nHammer Weld (W)\nctrl / act / Force\nstroke / Jaw open\nPalm Contact\nLoop Clamp (W/N)\nLoop err / ncon\nKeys",
                f"Tail grasp @ x={meta['grasp_x']*1000:.1f} mm (red dot = strike face)\n"
                "From strike-face back (-Z_hammer -> +Z_hammer)\n"
                f"{VIEW_LABELS[mode_name]}\n"
                f"{status}\n"
                f"{'ON (Suspended)' if weld_on else 'OFF (Free under gravity)'}\n"
                f"{metrics['ctrl']:.2f} / {metrics['act']:.3f} / {metrics['act_force_n']:+.1f} N\n"
                f"{metrics['stroke_mm']:.2f} mm / {metrics['opening_mm']:.2f} mm\n"
                f"{palm_str}\n"
                f"{metrics['wide_loop_fn']:.1f} N / {metrics['narrow_loop_fn']:.1f} N (pads {metrics['pad_fn']:.1f} N)\n"
                f"{metrics['loop_err_mm']:.3f} mm | {metrics['ncon']}\n"
                "V view | P replay | K close | O open | W weld | R reset | Space pause",
            ))
            viewer.sync()

            elapsed = time.monotonic() - frame_start
            sleep_time = substeps * dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    main()
