"""冻结的初始观测；CPU 同步仅供离线准备/评估查看器使用。"""

import mujoco
import mujoco_warp


def privileged(env):
    return env.hammer.privileged


def sync_data(env, data, env_id=0):
    model = env.sim.mj_model
    if env.cfg.randomize_physics:
        model.body_mass[:] = env.sim.model.body_mass[env_id].cpu().numpy()
        model.body_inertia[:] = env.sim.model.body_inertia[env_id].cpu().numpy()
        model.geom_friction[:] = env.sim.model.geom_friction[env_id].cpu().numpy()
        mujoco.mj_setConst(model, data)
    mujoco_warp.get_data_into(data, model, env.sim.wp_data, world_id=env_id)
    mujoco.mj_forward(model, data)
