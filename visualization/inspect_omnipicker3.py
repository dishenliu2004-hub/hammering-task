"""在 MuJoCo 窗口中交互式查看 OmniPicker-3 夹爪的仿真建模细节。

包含视觉网格、碰撞网格（区分三段指垫 proximal/distal/tip 与壳体/连杆）、闭环销钉与指尖站点、
关节轴、坐标系、惯量盒、接触点/接触力，以及实时行程/开度/闭环误差监控。

运行方式：
    cd /home/ubuntu20/CodeMujoco/hammering-task
    conda activate hammer
    MUJOCO_GL=glfw python -m visualization.inspect_omnipicker3

常用参数：
    --mode {both,collision,visual}   初始显示模式（默认 both：半透明视觉 + 彩色碰撞 + 站点）
    --mode visual                    以不透明外壳启动
    --auto                           启动即自动循环开合演示
    --keyframe {home,closed}         初始姿态（默认 home 全开）
    --show-joints / --show-frames / --show-inertia / --show-contacts
    --print-only                     仅在终端打印模型建模摘要，不打开窗口

窗口内快捷键：
    V       切换显示预设（半透明视觉+碰撞 -> 仅碰撞+站点 -> 不透明纯视觉）
    M       切换 自动循环开合 / 手动控制（手动模式下可用右侧 Control 滑条拖动 gripper_actuator）
    O / K   快速发送 全开 (ctrl=0) / 闭合 (ctrl=1) 指令
    R       重置到初始关键帧
    Space   暂停 / 继续仿真步进
    （MuJoCo 原生快捷键同样可用：0-5 切换几何组，J 关节，E 坐标系，I 惯量，C 接触点，F 接触力，T 半透明）
"""

import argparse
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

DEFAULT_XML = (
    Path(__file__).resolve().parents[1]
    / "assets/grippers/omnipicker-3/omnipicker-3.xml"
)

VIEW_MODES = ("both", "collision", "visual")
VIEW_LABELS = {
    "both": "Translucent Visual + Collision + Sites",
    "collision": "Collision + Sites only",
    "visual": "Opaque Visual only",
}

JOINT_TYPE_NAMES = {
    int(mujoco.mjtJoint.mjJNT_FREE): "free",
    int(mujoco.mjtJoint.mjJNT_BALL): "ball",
    int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
    int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
}

CONNECT_SITE_PAIRS = (
    ("pin13", "link14_pin"),
    ("pin18", "link16_pin"),
    ("pin23", "link24_pin"),
    ("pin28", "link26_pin"),
)


def _name(model, obj_type, obj_id):
    return mujoco.mj_id2name(model, obj_type, obj_id) or f"#{obj_id}"


def colorize_debug_elements(model):
    """在内存中为原本全透明的碰撞网格 (group 3) 与站点着色，不修改磁盘 XML。"""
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
            else:
                model.geom_rgba[gid] = (0.95, 0.72, 0.15, 0.35)

    for sid in range(model.nsite):
        sname = _name(model, mujoco.mjtObj.mjOBJ_SITE, sid)
        if "contact_tip" in sname:
            model.site_rgba[sid] = (1.0, 0.15, 0.15, 1.0)
            model.site_size[sid, 0] = 0.0032
        elif "outer_tip" in sname:
            model.site_rgba[sid] = (0.10, 0.95, 0.95, 1.0)
            model.site_size[sid, 0] = 0.0030
        elif sname.startswith("pin"):
            model.site_rgba[sid] = (0.95, 0.20, 0.85, 0.95)
            model.site_size[sid, 0] = 0.0028
        else:
            model.site_rgba[sid] = (1.0, 0.92, 0.15, 0.95)
            model.site_size[sid, 0] = 0.0022

    return orig_visual_rgba


def apply_view_mode(model, opt, orig_visual_rgba, mode):
    """切换视觉网格、碰撞网格和站点的显示预设。"""
    if mode == "both":
        for gid, rgba in orig_visual_rgba.items():
            model.geom_rgba[gid] = (*rgba[:3], 0.32)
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


def print_model_summary(model, xml_path):
    """在终端打印夹爪 MJCF 模型的连杆、关节、碰撞体、约束与执行器摘要。"""
    total_mass = float(model.body_mass[1:].sum())
    model_name = model.names.split(b"\x00", 1)[0].decode(errors="ignore") or xml_path.stem
    print(f"=== MuJoCo Model: {model_name} ===")
    print(
        f"timestep={model.opt.timestep:.4f}s | bodies={model.nbody - 1} | "
        f"joints={model.njnt} | geoms={model.ngeom} | sites={model.nsite} | "
        f"equalities={model.neq} | actuators={model.nu} | total_mass={total_mass:.4f} kg"
    )

    print("\n[Bodies]")
    for bid in range(1, model.nbody):
        bname = _name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        parent = _name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.body_parentid[bid]))
        print(f"  {bid:2d}. {bname:<12s} parent={parent:<10s} mass={model.body_mass[bid]:.4f} kg")

    print("\n[Joints]")
    for jid in range(model.njnt):
        jname = _name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        jtype = JOINT_TYPE_NAMES.get(int(model.jnt_type[jid]), str(model.jnt_type[jid]))
        qmin, qmax = model.jnt_range[jid]
        dof = int(model.jnt_dofadr[jid])
        print(
            f"  {jid:2d}. {jname:<10s} type={jtype:<5s} range=[{qmin:+.4f}, {qmax:+.4f}] "
            f"damping={model.dof_damping[dof]:.4g} armature={model.dof_armature[dof]:.4g}"
        )

    print("\n[Collision Geoms (group 3)]")
    for gid in range(model.ngeom):
        if int(model.geom_group[gid]) != 3:
            continue
        gname = _name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        bname = _name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid]))
        fric = model.geom_friction[gid]
        print(
            f"  {gname:<30s} body={bname:<10s} condim={int(model.geom_condim[gid])} "
            f"contype={int(model.geom_contype[gid]):<2d} conaffinity={int(model.geom_conaffinity[gid]):<2d} "
            f"friction=({fric[0]:.2f}, {fric[1]:.2f}, {fric[2]:.3f})"
        )

    print("\n[Equality Constraints]")
    for eid in range(model.neq):
        ename = _name(model, mujoco.mjtObj.mjOBJ_EQUALITY, eid)
        otype = mujoco.mjtObj(int(model.eq_objtype[eid]))
        obj1 = _name(model, otype, int(model.eq_obj1id[eid]))
        obj2 = _name(model, otype, int(model.eq_obj2id[eid]))
        sr = model.eq_solref[eid]
        si = model.eq_solimp[eid]
        print(
            f"  {ename:<16s} {obj1} <-> {obj2}  "
            f"solref=({sr[0]:.4g}, {sr[1]:.4g}) solimp=({si[0]:.4g}, {si[1]:.4g}, {si[2]:.4g})"
        )

    print("\n[Actuators & Keyframes]")
    for aid in range(model.nu):
        aname = _name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
        cmin, cmax = model.actuator_ctrlrange[aid]
        fmin, fmax = model.actuator_forcerange[aid]
        print(f"  actuator {aname}: ctrlrange=[{cmin}, {cmax}], forcerange=[{fmin}, {fmax}]")
    for kid in range(model.nkey):
        kname = _name(model, mujoco.mjtObj.mjOBJ_KEY, kid)
        print(f"  keyframe {kid}: {kname}")
    print("\n[Color Legend (in-memory only)]")
    print("  Collision pads: proximal=red-orange | distal=green | tip=blue | other links/shell=amber")
    print("  Sites: contact_tip=red | outer_tip=cyan | pin13/18/23/28=magenta | link*_pin=yellow")


def measure_metrics(model, data, site_ids):
    """计算夹爪当前行程、开度、指尖高度与四组闭环约束残差。"""
    stroke_mm = float(data.qpos[0]) * 1000.0
    ctrl = float(data.ctrl[0]) if model.nu > 0 else 0.0
    act = float(data.act[0]) if model.na > 0 else ctrl
    force = float(data.actuator_force[0]) if model.nu > 0 else 0.0

    opening_mm = ct_z_mm = ot_z_mm = float("nan")
    if "hand_wide_contact_tip" in site_ids and "hand_narrow_contact_tip" in site_ids:
        wide_ct = data.site_xpos[site_ids["hand_wide_contact_tip"]]
        narrow_ct = data.site_xpos[site_ids["hand_narrow_contact_tip"]]
        opening_mm = float(wide_ct[1] - narrow_ct[1]) * 1000.0
        ct_z_mm = 0.5 * float(wide_ct[2] + narrow_ct[2]) * 1000.0
    if "hand_wide_outer_tip" in site_ids and "hand_narrow_outer_tip" in site_ids:
        wide_ot = data.site_xpos[site_ids["hand_wide_outer_tip"]]
        narrow_ot = data.site_xpos[site_ids["hand_narrow_outer_tip"]]
        ot_z_mm = 0.5 * float(wide_ot[2] + narrow_ot[2]) * 1000.0

    loop_errs_mm = [
        float(np.linalg.norm(data.site_xpos[site_ids[a]] - data.site_xpos[site_ids[b]])) * 1000.0
        for a, b in CONNECT_SITE_PAIRS
        if a in site_ids and b in site_ids
    ]
    max_loop_err_mm = max(loop_errs_mm) if loop_errs_mm else 0.0
    return stroke_mm, ctrl, act, force, opening_mm, ct_z_mm, ot_z_mm, max_loop_err_mm


def main():
    parser = argparse.ArgumentParser(
        description="交互式查看 OmniPicker-3 夹爪的 MuJoCo 仿真建模情况"
    )
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML, help="MJCF XML 路径")
    parser.add_argument("--mode", choices=VIEW_MODES, default="both", help="初始几何显示预设（visual 显示不透明外壳）")
    parser.add_argument("--keyframe", choices=("home", "closed"), default="home", help="初始姿态关键帧")
    parser.add_argument("--auto", action="store_true", help="启动时自动执行平滑循环开合")
    parser.add_argument("--sweep-period", type=float, default=4.0, help="自动开合周期（秒）")
    parser.add_argument("--show-joints", action="store_true", help="启动时显示关节轴")
    parser.add_argument("--show-frames", action="store_true", help="启动时显示连杆坐标系")
    parser.add_argument("--show-inertia", action="store_true", help="启动时显示等效惯量盒")
    parser.add_argument("--show-contacts", action="store_true", help="启动时显示接触点与接触力")
    parser.add_argument("--print-only", action="store_true", help="仅打印建模信息摘要，不启动 GUI")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    print_model_summary(model, args.xml)
    if args.print_only:
        return

    orig_visual_rgba = colorize_debug_elements(model)
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe)

    def reset_state():
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(model, data, key_id)
        else:
            mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)

    reset_state()

    site_ids = {
        _name(model, mujoco.mjtObj.mjOBJ_SITE, sid): sid
        for sid in range(model.nsite)
    }

    state = {
        "mode_idx": VIEW_MODES.index(args.mode),
        "mode_dirty": True,
        "auto": args.auto,
        "paused": False,
        "reset_req": False,
        "set_ctrl": None,
        "sweep_t": 0.5 * args.sweep_period if args.keyframe == "closed" else 0.0,
    }

    def key_callback(key):
        if key == ord("V"):
            state["mode_idx"] = (state["mode_idx"] + 1) % len(VIEW_MODES)
            state["mode_dirty"] = True
        elif key == ord("M"):
            state["auto"] = not state["auto"]
        elif key == ord("O"):
            state["auto"] = False
            state["set_ctrl"] = 0.0
        elif key == ord("K"):
            state["auto"] = False
            state["set_ctrl"] = 1.0
        elif key == ord("R"):
            state["reset_req"] = True
        elif key == 32:  # Space
            state["paused"] = not state["paused"]

    dt = float(model.opt.timestep)
    substeps = max(1, int(round((1.0 / 60.0) / dt)))

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0.0, 0.0, 0.095)
            viewer.cam.distance = 0.36
            viewer.cam.azimuth = 140.0
            viewer.cam.elevation = -18.0

            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = int(args.show_joints)
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_INERTIA] = int(args.show_inertia)
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(args.show_contacts)
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = int(args.show_contacts)
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONSTRAINT] = 1
            if args.show_frames:
                viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY

        while viewer.is_running():
            frame_start = time.monotonic()
            with viewer.lock():
                if state["mode_dirty"]:
                    apply_view_mode(model, viewer.opt, orig_visual_rgba, VIEW_MODES[state["mode_idx"]])
                    state["mode_dirty"] = False

                if state["reset_req"]:
                    reset_state()
                    state["sweep_t"] = 0.5 * args.sweep_period if args.keyframe == "closed" else 0.0
                    state["reset_req"] = False

                if state["set_ctrl"] is not None and model.nu > 0:
                    data.ctrl[0] = state["set_ctrl"]
                    state["set_ctrl"] = None

                if not state["paused"]:
                    for _ in range(substeps):
                        if state["auto"] and model.nu > 0:
                            state["sweep_t"] += dt
                            phase = 2.0 * np.pi * state["sweep_t"] / max(args.sweep_period, 0.5)
                            data.ctrl[0] = 0.5 * (1.0 - np.cos(phase))
                        mujoco.mj_step(model, data)

                stroke_mm, ctrl, act, force, opening_mm, ct_z_mm, ot_z_mm, max_loop_err_mm = (
                    measure_metrics(model, data, site_ids)
                )

            mode_name = VIEW_MODES[state["mode_idx"]]
            ctrl_mode = "Auto sweep" if state["auto"] else "Manual (Control slider / O,K)"
            if state["paused"]:
                ctrl_mode += " [PAUSED]"

            viewer.set_texts((
                mujoco.mjtFontScale.mjFONTSCALE_100.value,
                mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
                "OmniPicker-3 Inspector\nView (V)\nControl (M)\nctrl / act\njoint1 stroke\nJaw opening (Y)\ncontact / outer Z\nActuator force\nLoop err / ncon\nKeys",
                f"{args.xml.name}\n"
                f"{VIEW_LABELS[mode_name]}\n"
                f"{ctrl_mode}\n"
                f"{ctrl:.3f} / {act:.3f}\n"
                f"{stroke_mm:.2f} mm\n"
                f"{opening_mm:.2f} mm\n"
                f"{ct_z_mm:.1f} / {ot_z_mm:.1f} mm\n"
                f"{force:+.1f} N\n"
                f"{max_loop_err_mm:.3f} mm | {int(data.ncon)}\n"
                "V view | M auto | O open | K close | R reset | Space pause",
            ))
            viewer.sync()

            elapsed = time.monotonic() - frame_start
            sleep_time = substeps * dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    main()
