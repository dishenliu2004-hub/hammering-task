"""锤子初始抓姿残差任务。"""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import make_env_cfg
from .rl_cfg import ppo_cfg


def register_hammer_task(*, data_file="weight/hammer_rl/reset_bank_ab_256.npz",
                         hammer_head_extra_mass=0.0):
    register_mjlab_task(task_id="Mjlab-Hammer",
        env_cfg=make_env_cfg(hammer_head_extra_mass, data_file=data_file),
        play_env_cfg=make_env_cfg(hammer_head_extra_mass, data_file=data_file, training=False),
        rl_cfg=ppo_cfg())
