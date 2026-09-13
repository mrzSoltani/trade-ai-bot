def create_ppo_agent(env, seed: int | None = None):
    from stable_baselines3 import PPO
    from torch import nn

    rollout_steps = max(128, min(2048, int(getattr(env, "max_steps", 2048))))
    batch_size = 64 if rollout_steps >= 64 else rollout_steps
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=rollout_steps,
        batch_size=batch_size,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={
            "activation_fn": nn.ReLU,
            "net_arch": {"pi": [256, 128], "vf": [256, 128]},
        },
        seed=seed,
        verbose=0,
    )
