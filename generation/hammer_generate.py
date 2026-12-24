# 生成带随机锤子初始姿态的场景；抓取和锤击脚本复用返回的 model/data。
from pathlib import Path
import sys
import time

# 导入 MuJoCo 及其交互式查看器，NumPy 用于随机采样和坐标运算。
import mujoco.viewer
import numpy as np
import mujoco_warp
import torch
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generation.grippers import GRIPPERS, OMNIPICKER, OP3, add_gripper_argument
from generation.hammer_geometry import HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY, hammer_vertices
from generation.hammer_inertia import add_head_mass


# 保留原场景常量供旧版脚本引用。
SCENE = GRIPPERS[OMNIPICKER].scene
STABILITY_DURATION = 30.0
STABILITY_INTERVAL = 0.02
STABILITY_POSITION = 0.003
STABILITY_ROTATION_DEG = 2.0
PLACEMENT_GAP = 0.0005
FLAT_STRIKE_FACE_DOWN = 5


def hammer_scene_spec(scene_path, hammer_head_extra_mass, hammer_model_id=1):
    if hammer_model_id == 1:
        spec = mujoco.MjSpec.from_file(str(scene_path))
    else:
        scene_path = Path(scene_path).resolve()
        with mujoco.MjVfs() as vfs:
            vfs[str(scene_path)] = scene_path.read_bytes().replace(
                b"../hammer-1/hammer.xml", f"../hammer-{hammer_model_id}/hammer.xml".encode())
            spec = mujoco.MjSpec.from_file(str(scene_path), vfs=vfs)
    add_head_mass(spec, hammer_head_extra_mass, hammer_model_id)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 0
    return spec


def support_contacts(sim):
    """读取 GPU 当前有效的锤子与支架约束接触，支持单场景和批量仿真。"""
    contact = sim.wp_data.contact
    count = int(sim.wp_data.nacon.numpy()[0])
    geoms = contact.geom.numpy()[:count]
    worlds = contact.worldid.numpy()[:count]
    active = (contact.efc_address.numpy()[:count] >= 0).any(axis=1)
    model = sim.mj_model
    hammer_bodies = [model.body(name).id for name in (HANDLE_COLLISION_BODY, HEAD_COLLISION_BODY)]
    hammer_geoms = np.flatnonzero(np.isin(model.geom_bodyid, hammer_bodies))
    support_geoms = [model.geom(f"support_L_support_{leg}_leg").id
                     for leg in ("short", "long")]
    match = ((np.isin(geoms[:, 0], hammer_geoms) & np.isin(geoms[:, 1], support_geoms))
             | (np.isin(geoms[:, 1], hammer_geoms) & np.isin(geoms[:, 0], support_geoms)))
    found = np.zeros(sim.num_envs, dtype=bool)
    found[worlds[active & match]] = True
    return found


def write_data(simulation, data):
    """将初始化状态或查看器输入原地写入 GPU。"""
    for name in ("time", "qpos", "qvel", "act", "qacc_warmstart", "ctrl",
                 "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat", "eq_active"):
        target = getattr(simulation.data, name)
        target[0] = torch.as_tensor(getattr(data, name), dtype=target.dtype,
                                    device=simulation.device)


def sync_data(simulation, data):
    """将 mjlab 的当前状态同步到相机、轨迹计算和查看器。"""
    simulation.forward()
    mujoco_warp.get_data_into(data, simulation.mj_model, simulation.wp_data)


def create_simulation(model, data):
    """以原模型配置创建单环境 mjlab 仿真。"""
    model.opt.noslip_iterations = 0
    cfg = SimulationCfg(
        nconmax=128, njmax=1024,
        mujoco=MujocoCfg(
            timestep=model.opt.timestep,
            integrator=mujoco.mjtIntegrator(model.opt.integrator).name.removeprefix("mjINT_").lower(),
            cone=mujoco.mjtCone(model.opt.cone).name.removeprefix("mjCONE_").lower(),
            jacobian=mujoco.mjtJacobian(model.opt.jacobian).name.removeprefix("mjJAC_").lower(),
            solver=mujoco.mjtSolver(model.opt.solver).name.removeprefix("mjSOL_").lower(),
            impratio=model.opt.impratio,
            iterations=model.opt.iterations, tolerance=model.opt.tolerance,
            ls_iterations=model.opt.ls_iterations, ls_tolerance=model.opt.ls_tolerance,
            ccd_iterations=model.opt.ccd_iterations,
            gravity=tuple(model.opt.gravity), disableflags=("multiccd",),
        ),
    )
    simulation = Simulation(1, cfg, model=model, device="cuda:0")
    write_data(simulation, data)
    sync_data(simulation, data)
    return simulation


def launch_viewer(model, data, simulation):
    """保留独立查看器的控制输入和空格暂停，由 mjlab 推进物理。"""
    paused = False

    def key_callback(key):
        nonlocal paused
        if key == 32:
            paused = not paused

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            start = time.monotonic()
            viewer.sync()
            with viewer.lock():
                write_data(simulation, data)
                if not paused:
                    for _ in range(round(0.02 / model.opt.timestep)):
                        simulation.step()
                sync_data(simulation, data)
            time.sleep(max(0, 0.02 - (time.monotonic() - start)))


def sample_placement(model, rng, placement, hammer_model_id=1):
    """以支架坐标系返回锤子的初始位置和 wxyz 四元数。"""
    floor = model.geom("support_L_support_short_leg")
    wall = model.geom("support_L_support_long_leg")
    floor_top = floor.pos[2] + floor.size[2]
    wall_top = wall.pos[2] + wall.size[2]
    handle, head = hammer_vertices(model)

    short_handle_lean = placement == 2 and hammer_model_id == 2
    hammer_two_head_down = placement == 1 and hammer_model_id == 2
    if short_handle_lean:
        # hammer-2 露出柄长小于支架高差，锤尾落底，锤头抵住挡板内侧。
        rotation = Rotation.from_euler("ZYX", [180, 87.8, -36], degrees=True)
    elif placement == 2:
        # 锤尾落在底板，锤头最低接触区落在挡板顶面。
        roll = 1.5 if hammer_model_id == 3 else 0.0  # 绕锤柄轴微调锤头与挡板的接触。

        def top_rotation(angle):
            return Rotation.from_euler("ZYX", [180, 180 - angle, roll], degrees=True)

        def height_difference(angle):
            rotation = top_rotation(angle)
            return (rotation.apply(head)[:, 2].min() - rotation.apply(handle)[:, 2].min()
                    - (wall_top - floor_top))

        rotation = top_rotation(brentq(height_difference, 30, 89))
    elif placement == 1:
        tilt = {1: (52, 60), 2: (52.8, 53.2), 3: (46, 46.75)}[hammer_model_id]
        rotation = Rotation.from_euler("YZ", [rng.uniform(*tilt), 180], degrees=True)
        if hammer_two_head_down:
            # 绕锤柄轴微调，使锤头在底板上的接触更稳定。
            rotation = rotation * Rotation.from_euler("x", 4, degrees=True)
    elif placement == 3:
        # +X 向上，锤头背部承重，随后绕支架 Z 轴改变朝向。
        upright = Rotation.from_matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        rotation = Rotation.from_euler("z", rng.uniform(-180, 180), degrees=True) * upright
    elif placement == 4:
        # 相反宽侧朝下时，锤头在底板侧边由较平的一侧支撑。
        rotation = Rotation.from_euler("ZX", [180 + rng.uniform(27, 29), -90], degrees=True)
    else:
        roll = 180 if placement == FLAT_STRIKE_FACE_DOWN else 90
        rotation = Rotation.from_euler("ZX", [rng.uniform(-12, 12), roll], degrees=True)

    handle = rotation.apply(handle)
    head = rotation.apply(head)
    bottom = min(handle[:, 2].min(), head[:, 2].min())
    z = floor_top - bottom + PLACEMENT_GAP

    if placement == 1 or short_handle_lean:
        contact = head if short_handle_lean else handle
        x = wall.pos[0] + wall.size[0] - contact[:, 0].min() + PLACEMENT_GAP
        y_range = (0.023, 0.04) if hammer_two_head_down else (-0.05, 0.05)
        y = wall.pos[1] + rng.uniform(*y_range)
    elif placement == 2:
        contact = head[head[:, 2] < head[:, 2].min() + 0.0001]
        x = wall.pos[0] - contact[:, 0].mean()
        y = wall.pos[1] + rng.uniform(-0.05, 0.05)
    elif placement == 4:
        x = floor.pos[0] + rng.uniform(-0.04, 0)
        overhang = {1: (0.065, 0.067), 2: (0.0445, 0.0462), 3: (0.0673, 0.0693)}[hammer_model_id]
        y = floor.pos[1] - floor.size[1] - handle[:, 1].min() - rng.uniform(*overhang)
    else:
        x_offset = rng.uniform(-0.02, 0.02) if placement == 3 else rng.uniform(0, 0.04)
        x = floor.pos[0] + x_offset
        y = floor.pos[1] + rng.uniform(-0.02, 0.02)

    return np.array([x, y, z]), rotation.as_quat(scalar_first=True)


def settle_placement(model, data, rng, placement, hammer_model_id=1):
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    position, quaternion = sample_placement(model, rng, placement, hammer_model_id)
    support = data.body("support_L_support")
    qpos = data.joint("hammer_hammer_free").qpos
    qpos[:3] = support.xpos + support.xmat.reshape(3, 3) @ position
    mujoco.mju_mulQuat(qpos[3:], support.xquat, quaternion)
    mujoco.mj_forward(model, data)

    simulation = create_simulation(model, data)
    for _ in range(round(2.0 / model.opt.timestep)):
        simulation.step()
    simulation.data.time[0] = 0
    sync_data(simulation, data)
    return simulation


def load_random_scene(hammer_head_extra_mass=0.0, *, gripper=OP3, hammer_model_id=1):
    model = hammer_scene_spec(GRIPPERS[gripper].scene, hammer_head_extra_mass, hammer_model_id).compile()
    data = mujoco.MjData(model)
    rng = np.random.default_rng()
    simulation = settle_placement(model, data, rng, rng.integers(4), hammer_model_id)
    return model, data, simulation


if __name__ == "__main__":
    # 只有直接运行本文件时执行：关闭日志文件输出，再打开场景查看器。
    # 其他脚本导入 load_random_scene 时，不会自动打开窗口或应用此日志设置。
    log_config = mujoco.MjLogConfig.get()
    log_config.logto_file = False
    log_config.set()
    import argparse
    parser = argparse.ArgumentParser()
    add_gripper_argument(parser)
    parser.add_argument("--hammer-model-id", type=int, default=1)
    args = parser.parse_args()
    model, data, simulation = load_random_scene(gripper=args.gripper, hammer_model_id=args.hammer_model_id)
    launch_viewer(model, data, simulation)
