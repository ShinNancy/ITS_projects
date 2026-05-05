#!/usr/bin/env python3
"""
train.py
========
Script huấn luyện PPO cho bài toán tối ưu quỹ đạo UAV-MEC.

Luồng:
  1. Tải/tạo dataset IoT (OSM + synthetic)
  2. Phân cụm MBC → waypoints
  3. Giải mTSP → phân công UAV ban đầu
  4. Huấn luyện PPO trên môi trường Gymnasium
  5. Lưu model + log TensorBoard

Sử dụng:
  python train.py
  python train.py --timesteps 1000000 --scenario clustered
  python train.py --no-osm --nodes 100
"""

import argparse
import os
import sys
import time
import json

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback
)
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

# ── Project imports ──────────────────────────────────────────────────────────
from config import cfg
from dataset.iot_generator import IoTDataset
from clustering.mbc_clustering import hierarchical_mbc_clustering
from routing.mtsp_solver import MTSPSolver
from environment.uav_env import UAVMECEnv
from utils.metrics import compute_metrics, print_metrics
from utils.visualization import Visualizer

import torch
print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0))


# ─────────────────────────────────────────────────────────────────────────────
class TrainingLogger(BaseCallback):
    """Callback ghi log metrics sau mỗi episode."""

    def __init__(self, log_freq: int = 5000, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.ep_rewards: list = []

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            if len(self.ep_rewards) > 0:
                avg = np.mean(self.ep_rewards[-50:])
                print(f"  [Step {self.n_calls:>8,}] avg_reward(50ep)={avg:.3f}")
        return True

    def _on_rollout_end(self) -> None:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.ep_rewards.append(info["episode"]["r"])


# ─────────────────────────────────────────────────────────────────────────────
def build_dataset(args) -> IoTDataset:
    """Bước 1: Tải hoặc tạo dataset."""
    print("\n" + "="*60)
    print("  BƯỚC 1: XÂY DỰNG DATASET IoT")
    print("="*60)

    ds = IoTDataset(
        area_width  = cfg.env.area_width,
        area_height = cfg.env.area_height,
        seed        = cfg.env.seed,
    )

    cache_path = f"data/iot_{args.nodes}_{args.scenario}.json"

    if args.reload or not os.path.exists(cache_path):
        ds.build(
            n_target      = args.nodes,
            scenario      = args.scenario,
            use_osm       = not args.no_osm,
            force_refresh = args.reload,
        )
        os.makedirs("data", exist_ok=True)
        ds.save(cache_path)
    else:
        ds.nodes = IoTDataset.load(cache_path)

    summary = ds.summary()
    print(f"  Dataset summary: {json.dumps(summary, indent=4)}")
    return ds


def cluster_nodes(ds: IoTDataset):
    """Bước 2: Phân cụm MBC → waypoints."""
    print("\n" + "="*60)
    print("  BƯỚC 2: PHÂN CỤM MBC")
    print("="*60)

    positions, priorities, deadlines, data_sizes = ds.to_numpy()
    t0 = time.time()
    clusters = hierarchical_mbc_clustering(positions, cfg.uav.comm_range)
    dt = time.time() - t0

    waypoints = np.array([c.center for c in clusters], dtype=np.float32)
    node_map  = [list(c.node_ids) for c in clusters]

    print(f"  Nodes: {len(positions)} → Waypoints: {len(waypoints)}  ({dt:.2f}s)")
    print(f"  Reduction: {(1 - len(waypoints)/len(positions))*100:.1f}%")
    return waypoints, node_map, positions, priorities, deadlines, data_sizes


def solve_routing(waypoints: np.ndarray, base_pos: np.ndarray):
    """Bước 3: Giải mTSP."""
    print("\n" + "="*60)
    print("  BƯỚC 3: GIẢI mTSP (OR-Tools)")
    print("="*60)

    solver = MTSPSolver(base_pos=base_pos, n_vehicles=cfg.env.n_uavs)
    routes, total_dist = solver.solve(waypoints)
    solver.print_solution(routes, waypoints)
    return routes


def make_env_fn(waypoints, node_map, node_data, seed=0):
    """Factory tạo môi trường (dùng cho VecEnv)."""
    def _init():
        env = UAVMECEnv(
            waypoints  = waypoints,
            node_map   = node_map,
            node_data  = node_data,
            n_uavs     = cfg.env.n_uavs,
        )
        env = Monitor(env)
        return env
    return _init


def train_ppo(waypoints, node_map, node_data, args):
    """Bước 4: Huấn luyện PPO."""
    print("\n" + "="*60)
    print("  BƯỚC 4: HUẤN LUYỆN PPO")
    print("="*60)

    os.makedirs("models",       exist_ok=True)
    os.makedirs("outputs/logs", exist_ok=True)
    os.makedirs("outputs/eval", exist_ok=True)

    # ── Tạo VecEnv ──
    n_envs = min(4, os.cpu_count() or 1)
    train_env = DummyVecEnv([
        make_env_fn(waypoints, node_map, node_data, seed=i) for i in range(n_envs)
    ])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = DummyVecEnv([make_env_fn(waypoints, node_map, node_data, seed=99)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False,
                            training=False, clip_obs=10.0)

    # ── Cấu hình PPO ──
    ppo_cfg = cfg.ppo
    model = PPO(
        policy          = "MlpPolicy",
        env             = train_env,
        learning_rate   = ppo_cfg.learning_rate,
        n_steps         = ppo_cfg.n_steps,
        batch_size      = ppo_cfg.batch_size,
        n_epochs        = ppo_cfg.n_epochs,
        gamma           = ppo_cfg.gamma,
        gae_lambda      = ppo_cfg.gae_lambda,
        clip_range      = ppo_cfg.clip_range,
        ent_coef        = ppo_cfg.ent_coef,
        vf_coef         = ppo_cfg.vf_coef,
        max_grad_norm   = ppo_cfg.max_grad_norm,
        # normalize_advantage = ppo_cfg.normalize_advantage,
        normalize_advantage = True,
        policy_kwargs   = dict(
            net_arch    = ppo_cfg.net_arch,
            activation_fn = __import__("torch").nn.Tanh
                           if ppo_cfg.activation_fn == "tanh"
                           else __import__("torch").nn.ReLU,
        ),
        tensorboard_log = ppo_cfg.tensorboard_log,
        device          = ppo_cfg.device,
        seed            = ppo_cfg.seed,
        verbose         = 1,
    )

    print(f"\n  Model parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
    print(f"  Training for {args.timesteps:,} timesteps on {n_envs} envs...\n")

    # ── Callbacks ──
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path = "models/best",
        log_path             = "outputs/eval",
        eval_freq            = max(ppo_cfg.save_freq // n_envs, 1000),
        n_eval_episodes      = 10,
        deterministic        = True,
        verbose              = 0,
    )
    ckpt_cb = CheckpointCallback(
        save_freq   = max(ppo_cfg.save_freq // n_envs, 1000),
        save_path   = "models/checkpoints",
        name_prefix = "ppo_uav",
    )
    log_cb = TrainingLogger(log_freq=5000)

    # ── Train ──
    t0 = time.time()
    model.learn(
        total_timesteps = args.timesteps,
        callback        = [eval_cb, ckpt_cb, log_cb],
        progress_bar    = True,
    )
    dt = time.time() - t0

    # ── Lưu model ──
    model.save(ppo_cfg.model_path)
    train_env.save("models/vec_normalize.pkl")
    print(f"\n  ✓ Training done in {dt/60:.1f} min")
    print(f"  Model saved → {ppo_cfg.model_path}.zip")

    return model, train_env, log_cb.ep_rewards


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Train PPO for UAV Trajectory Optimization"
    )
    parser.add_argument("--timesteps", type=int,   default=cfg.ppo.total_timesteps)
    parser.add_argument("--nodes",     type=int,   default=cfg.env.n_nodes_total)
    parser.add_argument("--scenario",  type=str,   default="random",
                        choices=["random", "clustered", "road"])
    parser.add_argument("--no-osm",    action="store_true",
                        help="Bỏ qua OSM, chỉ dùng synthetic data")
    parser.add_argument("--reload",    action="store_true",
                        help="Tải lại dữ liệu OSM (bỏ qua cache)")
    args = parser.parse_args()

    print("\n" + "█"*60)
    print("█  UAV Trajectory Optimization – PPO Training")
    print("█"*60)

    # ── Bước 1–3 ──
    ds       = build_dataset(args)
    positions, priorities, deadlines, data_sizes = ds.to_numpy()
    waypoints, node_map, pos, pri, dl, dz = cluster_nodes(ds)

    base_pos = np.array([cfg.env.area_width/2, cfg.env.area_height/2], dtype=np.float32)
    routes   = solve_routing(waypoints, base_pos)

    node_data = {"priorities": priorities, "deadlines": deadlines,
                 "data_sizes": data_sizes}

    # Tính metrics baseline (MBC-only, không PPO)
    baseline_metrics = compute_metrics(
        routes, waypoints, base_pos, node_map,
        priorities, deadlines, n_total_nodes=len(ds.nodes)
    )
    print_metrics(baseline_metrics, "MBC + mTSP Baseline Metrics")

    # ── Bước 4: Huấn luyện PPO ──
    model, env, rewards = train_ppo(waypoints, node_map, node_data, args)

    # ── Vẽ đồ thị ──
    viz = Visualizer()
    viz.plot_nodes(positions, priorities, waypoints, node_map, base_pos)
    viz.plot_trajectories(routes, waypoints, base_pos, positions, priorities)
    if rewards:
        viz.plot_training_curve(rewards)

    print("\n✅ Training pipeline complete!")
    print("   Tiếp theo: python main.py --mode eval để đánh giá model")


if __name__ == "__main__":
    main()
