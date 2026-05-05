# agents/ppo_agent.py
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback
)
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
import torch
import numpy as np
import os

def make_env(config: dict, seed: int = 0):
    """Factory function tạo environment với Monitor wrapper"""
    def _init():
        from environment.uav_env import UAVEdgeComputingEnv
        env = UAVEdgeComputingEnv(config)
        env = Monitor(env)
        return env
    return _init

def train_ppo_agent(config: dict, 
                   total_timesteps: int = 1_000_000,
                   save_dir: str = "./models"):
    """
    Train PPO agent cho UAV trajectory optimization.
    
    Args:
        config: Environment configuration
        total_timesteps: Số bước training
        save_dir: Thư mục lưu model
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # === Tạo Vectorized Environment ===
    n_envs = 4  # Train song song 4 envs
    env = DummyVecEnv([make_env(config, seed=i) for i in range(n_envs)])
    
    # Normalize observations và rewards (quan trọng cho PPO)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    
    # === Define PPO Model ===
    model = PPO(
        policy="MlpPolicy",
        env=env,
        
        # Hyperparameters quan trọng
        learning_rate=3e-4,
        n_steps=2048,           # Steps trước mỗi update
        batch_size=64,
        n_epochs=10,            # Epochs per update
        gamma=0.99,             # Discount factor
        gae_lambda=0.95,        # GAE lambda
        clip_range=0.2,         # PPO clipping
        ent_coef=0.01,          # Entropy coefficient (exploration)
        vf_coef=0.5,
        max_grad_norm=0.5,
        
        # Network architecture
        policy_kwargs=dict(
            net_arch=dict(
                pi=[256, 256],  # Actor network
                vf=[256, 256]   # Critic network
            ),
            activation_fn=torch.nn.ReLU
        ),
        
        verbose=1,
        tensorboard_log=f"{save_dir}/tensorboard/"
    )
    
    # === Callbacks ===
    eval_env = DummyVecEnv([make_env(config, seed=999)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False,
                           clip_obs=10.0)
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{save_dir}/best_model/",
        log_path=f"{save_dir}/eval_logs/",
        eval_freq=10000,
        n_eval_episodes=10,
        deterministic=True
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path=f"{save_dir}/checkpoints/",
        name_prefix="uav_ppo"
    )
    
    # === Training ===
    print(f"Starting PPO training for {total_timesteps:,} steps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True
    )
    
    # Save final model
    model.save(f"{save_dir}/final_model")
    env.save(f"{save_dir}/vec_normalize.pkl")
    
    print(f"Training complete! Model saved to {save_dir}/")
    return model, env


def load_and_evaluate(model_path: str, 
                     vec_normalize_path: str,
                     config: dict,
                     n_episodes: int = 10):
    """Load model đã train và chạy evaluation"""
    from stable_baselines3.common.vec_env import VecNormalize
    
    # Load model
    model = PPO.load(model_path)
    
    # Load và setup environment
    env = DummyVecEnv([make_env(config)])
    env = VecNormalize.load(vec_normalize_path, env)
    env.training = False  # Không update stats
    env.norm_reward = False
    
    # Run evaluation
    episode_rewards = []
    episode_lengths = []
    completion_rates = []
    
    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_reward += reward[0]
            step_count += 1
        
        completion_rate = info[0].get('completion_rate', 0)
        episode_rewards.append(total_reward)
        episode_lengths.append(step_count)
        completion_rates.append(completion_rate)
        
        print(f"Episode {ep+1}: Reward={total_reward:.1f}, "
              f"Steps={step_count}, "
              f"Completion={completion_rate:.1%}")
    
    print(f"\n=== Evaluation Summary ===")
    print(f"Avg Reward: {np.mean(episode_rewards):.1f} ± "
          f"{np.std(episode_rewards):.1f}")
    print(f"Avg Completion Rate: {np.mean(completion_rates):.1%}")
    
    return episode_rewards, completion_rates