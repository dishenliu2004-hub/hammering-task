"""本机 mjlab 1.6 / RSL-RL 5.4 的 PPO 配置。"""

from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlModelCfg, RslRlPpoAlgorithmCfg


ROLLOUT_STEPS = 1  # 每次更新的采集批数，可设为 1 或 2，每批 N 条终局样本。


def actor_model():
    return RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar"})


def ppo_cfg():
    return RslRlOnPolicyRunnerCfg(num_steps_per_env=ROLLOUT_STEPS, max_iterations=5000, save_interval=100,
        experiment_name="hammer", logger="tensorboard", upload_model=False,
        actor=actor_model(),
        critic=RslRlModelCfg(hidden_dims=(256, 128, 64), activation="elu", obs_normalization=True),
        obs_groups={"actor": ("privileged",), "critic": ("privileged",)},
        algorithm=RslRlPpoAlgorithmCfg(learning_rate=3e-4))
