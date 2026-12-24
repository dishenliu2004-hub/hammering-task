"""生成 AnyGrasp 候选和 Omnipicker 抓取目标；由 main.py 调用。"""

from contextlib import contextmanager
from functools import cache
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from generation.grippers import GRIPPERS, OMNIPICKER, OP3, PREGRASP_DISTANCE, PREGRASP_DURATIONS

ANYGRASP_PY = "/home/ubuntu20/anaconda3/envs/hammer/bin/python"


@cache
def _gripper_response():
    """原 OmniPicker 的独立夹爪稳态标定。"""
    import mujoco
    from generation.hammer_generate import create_simulation, sync_data, write_data

    spec = GRIPPERS[OMNIPICKER]
    model = mujoco.MjModel.from_xml_path(str(spec.xml))
    model.opt.gravity[:] = 0
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    data = mujoco.MjData(model)
    simulation = create_simulation(model, data)

    @cache
    def response(control):
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        data.ctrl[model.actuator("gripper_actuator").id] = control
        write_data(simulation, data)
        for _ in range(round(2.0 / model.opt.timestep)):
            simulation.step()
        sync_data(simulation, data)
        width = (data.site("hand_wide_contact_tip").xpos[1]
                 - data.site("hand_narrow_contact_tip").xpos[1])
        position = data.joint(spec.driver).qpos[0]
        tcp_offset = (data.site("hand_narrow_contact_tip").xpos
                      + data.site("hand_wide_contact_tip").xpos) / 2
        return width, float(position), tcp_offset

    return response


@cache
def _op3_response():
    """用场景中的浮动基座和焊接约束重放空载进给，消除重力方向对标定的偏置。"""
    import mujoco
    from generation.actions import DT, sampled_progress

    spec = GRIPPERS[OP3]
    model = mujoco.MjModel.from_xml_path(str(spec.scene))
    model.opt.gravity[:] = 0
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    data = mujoco.MjData(model)
    home = model.key("gripper_home").id
    mocap = int(model.body("gripper_mount").mocapid[0])
    base = data.body("gripper_base_link")
    dt = model.opt.timestep
    hold, feed = PREGRASP_DURATIONS
    progress = sampled_progress(np.arange(1, round(feed / dt) + 1), feed, round(DT / dt))
    mujoco.mj_resetDataKeyframe(model, data, home)
    mujoco.mj_forward(model, data)
    path = data.mocap_pos[mocap] + PREGRASP_DISTANCE * progress[:, None] * base.xmat.reshape(3, 3)[:, 2]

    @cache
    def response(control):
        mujoco.mj_resetDataKeyframe(model, data, home)
        data.actuator("gripper_gripper_actuator").ctrl[0] = control
        mujoco.mj_step(model, data, nstep=round(hold / dt))
        for position in path:
            data.mocap_pos[mocap] = position
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        # 指尖转换回夹爪基座坐标系，TCP 和开度取自同一物理帧。
        tips = np.array([data.site(f"gripper_hand_{side}_contact_tip").xpos for side in ("narrow", "wide")])
        tips = (tips - base.xpos) @ base.xmat.reshape(3, 3)
        stroke = data.joint(f"gripper_{spec.driver}").qpos[0]
        return tips[1, 1] - tips[0, 1], float(stroke), tips.mean(axis=0)

    return response


def _solve_opening(width, response):
    from scipy.optimize import brentq

    control = brentq(lambda value: response(value)[0] - width, 0.0, 1.0, xtol=1e-5)
    _, position, tcp_offset = response(control)
    return position, control, tcp_offset.copy()


def grasp_width_to_joint_angle(width):
    """原 OmniPicker 稳态驱动角（rad）、开合指令及 TCP。"""
    return _solve_opening(width, _gripper_response())


def grasp_width_to_op3_stroke(width):
    """OP3 从 home 到进给末帧的滑块位置（m）、开合指令及同帧 TCP。"""
    return _solve_opening(width, _op3_response())


_OPENING = {OMNIPICKER: grasp_width_to_joint_angle, OP3: grasp_width_to_op3_stroke}


@contextmanager
def anygrasp_runtime():
    runtime = ROOT / "weight" / "local_runtime"
    if not (runtime / "license/licenseCfg.json").is_file():
        raise FileNotFoundError("AnyGrasp 授权配置不存在：{}".format(runtime / "license/licenseCfg.json"))
    with TemporaryDirectory(prefix="hammer_anygrasp_") as directory:
        sdk_runtime = Path(directory)
        # SDK 按扩展文件所在目录查找 license；用链接保留原文件布局和内容。
        for name, source in (
            ("gsnet.so", runtime / "anygrasp/grasp_detection/gsnet_versions/gsnet.cpython-311-x86_64-linux-gnu.so"),
            ("lib_cxx.so", runtime / "anygrasp/license_registration/lib_cxx_versions/lib_cxx.cpython-311-x86_64-linux-gnu.so"),
            ("license", runtime / "license"),
        ):
            if not source.exists():
                raise FileNotFoundError("AnyGrasp 运行文件不存在：{}".format(source))
            (sdk_runtime / name).symlink_to(source, target_is_directory=source.is_dir())
        previous_cwd, previous_path = Path.cwd(), sys.path[:]
        sys.path[:0] = [str(p) for p in (
            sdk_runtime,
            runtime / "anygrasp/pointnet2/build/lib.linux-x86_64-cpython-311",
            runtime / "graspnetAPI",
        )]
        try:
            os.chdir(sdk_runtime)
            yield
        finally:
            os.chdir(previous_cwd)
            sys.path[:] = previous_path


def infer(input_path, output_path, *, apply_nms=True, allow_empty=False):
    input_path, output_path = Path(input_path).resolve(), Path(output_path).resolve()
    with anygrasp_runtime():
        # 此 SDK 仍使用 NumPy 1.24 移除的别名；只在推理进程补充兼容。
        if not hasattr(np, "float"):
            np.float = float
        from gsnet import AnyGrasp

        cfg = SimpleNamespace(
            checkpoint_path=str(ROOT / "weight/pretrained_weights/anygrasp/checkpoint_detection.tar"),
            max_gripper_width=0.1, gripper_height=0.03,
            top_down_grasp=False, debug=False,
        )
        net = AnyGrasp(cfg)
        net.load_net()
        with np.load(input_path) as cloud:
            gg, _ = net.get_grasp(
                cloud["points"], cloud["colors"], lims=cloud["lims"],
                apply_object_mask=True, dense_grasp=True, collision_detection=True,
            )
        if gg is None or len(gg) == 0:
            if allow_empty:
                np.savez(output_path, translations=np.empty((0, 3)), rotations=np.empty((0, 3, 3)),
                         depths=np.empty(0), widths=np.empty(0), scores=np.empty(0))
                return
            raise RuntimeError("AnyGrasp 没有生成抓取候选")
        if apply_nms:
            gg = gg.nms()
        gg.sort_by_score()
        np.savez(
            output_path, translations=gg.translations, rotations=gg.rotation_matrices,
            depths=gg.depths, widths=gg.widths, scores=gg.scores,
        )


def _run_anygrasp(input_path, output_path, *, apply_nms=True, allow_empty=False):
    """把 SDK 输出带回父进程，并保留失败输入，避免临时目录清理后无法复现。"""
    command = [ANYGRASP_PY, "-u", str(Path(__file__).resolve()), "--infer",
               str(input_path), str(output_path)]
    if not apply_nms:
        command.append("--no-nms")
    if allow_empty:
        command.append("--allow-empty")
    result = subprocess.run(
        command, cwd=ROOT / "weight/local_runtime",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0 or not output_path.is_file():
        failure_root = ROOT / "weight/anygrasp_failures"
        failure_root.mkdir(parents=True, exist_ok=True)
        failure_dir = Path(mkdtemp(prefix="infer_", dir=failure_root))
        shutil.copy2(input_path, failure_dir / "cloud.npz")
        (failure_dir / "infer.log").write_text(result.stdout, encoding="utf-8")
        reason = (f"退出码 {result.returncode}" if result.returncode != 0
                  else "退出码为 0，但没有生成 grasps.npz")
        raise RuntimeError(
            f"AnyGrasp 推理失败（{reason}，输入点云及日志：{failure_dir}）。\n"
            f"子进程输出：\n{result.stdout}"
        )
    if result.stdout:
        print(result.stdout, end="", flush=True)


def generate_grasps(model, data, frame, *, full_scene=False, workspace_bounds=None,
                    convert_first=True, apply_nms=True, allow_empty=False, gripper=OP3):
    from generation.hammer_geometry import graspable_handle_vertices, hammer_vertices

    points, colors = frame["points"], frame["colors"]
    handle, head = hammer_vertices(model)
    hammer = data.body("hammer_Object")
    rotation = hammer.xmat.reshape(3, 3)
    handle_world = graspable_handle_vertices(handle, head) @ rotation.T + hammer.xpos
    if workspace_bounds is not None:
        lower, upper = np.asarray(workspace_bounds)
        workspace = np.all((frame["world_points"] >= lower)
                           & (frame["world_points"] <= upper), axis=1)
    elif full_scene:
        hammer_world = np.concatenate((handle, head)) @ rotation.T + hammer.xpos
        lower, upper = hammer_world.min(0) - 0.07, hammer_world.max(0) + 0.07
        workspace = np.all((frame["world_points"] >= lower)
                           & (frame["world_points"] <= upper), axis=1)
    else:
        center = (handle_world.min(0) + handle_world.max(0)) / 2
        workspace = np.linalg.norm(frame["world_points"] - center, axis=1) < 0.30
    # 工作区保留支架上下文，候选范围按相机坐标下的真实柄身外扩 2 cm。
    handle_camera = (handle_world - frame["camera_pos"]) @ frame["camera_rot"]
    lims = np.column_stack((handle_camera.min(0) - 0.02, handle_camera.max(0) + 0.02)).ravel()
    points, colors = points[workspace], colors[workspace]

    with TemporaryDirectory() as directory:
        input_path = Path(directory) / "cloud.npz"
        output_path = Path(directory) / "grasps.npz"
        np.savez(input_path, points=points, colors=colors, lims=lims)
        _run_anygrasp(input_path, output_path, apply_nms=apply_nms, allow_empty=allow_empty)
        with np.load(output_path) as output:
            grasps = {name: output[name] for name in output.files}

    # 返回的全部候选使用世界坐标；原始平移参考点不在这里叠加抓取深度。
    grasps["translations"] = grasps["translations"] @ frame["camera_rot"].T + frame["camera_pos"]
    grasps["rotations"] = frame["camera_rot"] @ grasps["rotations"]
    return grasps, candidate_to_mount(grasps, 0, gripper=gripper) if convert_first else None


def candidate_to_mount(grasps, i, *, extra_depth=0.03, gripper=OP3):
    """复用同一开度标定与 mount/TCP 转换；候选输入为世界坐标。"""
    _, gripper_open_ctrl, tcp_offset = _OPENING[gripper](grasps["widths"][i])

    grasp_rot = grasps["rotations"][i]
    mount_rot = Rotation.from_matrix(grasp_rot) * Rotation.from_euler("y", np.pi / 2)
    mount_quat = mount_rot.as_quat()[[3, 0, 1, 2]]
    mount_pos = (grasps["translations"][i] + grasps["depths"][i] * grasp_rot[:, 0]
                 - mount_rot.apply(tcp_offset))
    mount_pos += extra_depth * grasp_rot[:, 0]  # 沿接近方向额外深入 30 mm，只在此转换时叠加。
    pregrasp_pos = mount_pos - PREGRASP_DISTANCE * grasp_rot[:, 0]

    return {
        "pregrasp_pos": pregrasp_pos,
        "mount_pos": mount_pos,
        "mount_quat": mount_quat,
        "gripper_open_ctrl": gripper_open_ctrl,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--infer":
        infer(Path(sys.argv[2]), Path(sys.argv[3]), apply_nms="--no-nms" not in sys.argv[4:],
              allow_empty="--allow-empty" in sys.argv[4:])
