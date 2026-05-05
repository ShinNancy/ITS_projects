#!/usr/bin/env python3
"""
main.py
=======
Pipeline đầy đủ: OSM data → Clustering → Routing → (Train/Eval) → Visualize

Chế độ hoạt động:
  --mode demo   : Chạy nhanh toàn pipeline với model đã train (mặc định)
  --mode eval   : Đánh giá model đã train trên nhiều episodes
  --mode compare: So sánh PPO+MBC vs Greedy vs k-means vs MBC-only
  --mode map    : Tạo bản đồ tương tác HTML từ dữ liệu OSM thực tế

Sử dụng:
  python main.py                          # demo mode
  python main.py --mode eval
  python main.py --mode compare --n 20
  python main.py --mode map
  python main.py --mode demo --no-osm
"""

import argparse
import os
import sys
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np

from config import cfg, OSM_CENTER_LAT, OSM_CENTER_LON

# ─────────────────────────────────────────────────────────────────────────────
#  HELPER: xây pipeline cơ bản
# ─────────────────────────────────────────────────────────────────────────────
def build_pipeline(args):
    """Trả về (ds, waypoints, node_map, node_data, routes, base_pos)."""
    from dataset.iot_generator import IoTDataset
    from clustering.mbc_clustering import hierarchical_mbc_clustering
    from routing.mtsp_solver import MTSPSolver

    # Dataset
    ds = IoTDataset(seed=cfg.env.seed)
    cache = f"data/iot_{args.nodes}_{args.scenario}.json"
    if os.path.exists(cache) and not args.reload:
        ds.nodes = IoTDataset.load(cache)
    else:
        ds.build(n_target=args.nodes, scenario=args.scenario,
                 use_osm=not args.no_osm, force_refresh=args.reload)
        os.makedirs("data", exist_ok=True)
        ds.save(cache)

    positions, priorities, deadlines, data_sizes = ds.to_numpy()

    # Clustering
    clusters  = hierarchical_mbc_clustering(positions, cfg.uav.comm_range)
    waypoints = np.array([c.center for c in clusters], dtype=np.float32)
    node_map  = [list(c.node_ids) for c in clusters]

    base_pos = np.array([cfg.env.area_width/2, cfg.env.area_height/2], dtype=np.float32)

    # Routing
    solver = MTSPSolver(base_pos=base_pos, n_vehicles=cfg.env.n_uavs)
    routes, _ = solver.solve(waypoints)

    node_data = {"priorities": priorities, "deadlines": deadlines,
                 "data_sizes": data_sizes}

    return ds, waypoints, node_map, node_data, routes, base_pos


# ─────────────────────────────────────────────────────────────────────────────
#  MODE: demo
# ─────────────────────────────────────────────────────────────────────────────
def run_demo(args):
    """Demo nhanh: load dataset → cluster → route → eval PPO nếu có model."""
    from utils.metrics import compute_metrics, print_metrics
    from utils.visualization import Visualizer

    print("\n" + "="*60)
    print("  UAV-MEC: DEMO PIPELINE")
    print("="*60)

    ds, waypoints, node_map, node_data, routes, base_pos = build_pipeline(args)
    positions  = np.array([[n.x, n.y] for n in ds.nodes])
    priorities = node_data["priorities"]
    deadlines  = node_data["deadlines"]

    # Metrics MBC+mTSP
    m = compute_metrics(routes, waypoints, base_pos, node_map,
                        priorities, deadlines, n_total_nodes=len(ds.nodes))
    print_metrics(m, "MBC + mTSP (baseline)")

    # Đánh giá PPO nếu model tồn tại
    model_path = cfg.ppo.model_path + ".zip"
    if os.path.exists(model_path):
        print(f"\n  Đánh giá PPO model ({model_path})...")
        _eval_model(waypoints, node_map, node_data, n_episodes=5)
    else:
        print(f"\n  [!] Chưa có model PPO. Chạy 'python train.py' trước.")

    # Vẽ đồ thị
    viz = Visualizer()
    viz.plot_nodes(positions, priorities, waypoints, node_map, base_pos,
                   title="IoT Node Distribution (OSM + Synthetic)")
    viz.plot_trajectories(routes, waypoints, base_pos, positions, priorities,
                          title="UAV Trajectories (MBC + mTSP)")
    print("\n  Plots saved to outputs/plots/")


# ─────────────────────────────────────────────────────────────────────────────
#  MODE: eval
# ─────────────────────────────────────────────────────────────────────────────
def _eval_model(waypoints, node_map, node_data, n_episodes=20):
    """Đánh giá model PPO trên n_episodes và in metrics."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.common.monitor import Monitor
    from environment.uav_env import UAVMECEnv

    model_path    = cfg.ppo.model_path + ".zip"
    vec_norm_path = "models/vec_normalize.pkl"

    if not os.path.exists(model_path):
        print(f"  [!] Model không tìm thấy: {model_path}")
        return

    def _env_fn():
        env = UAVMECEnv(waypoints=waypoints, node_map=node_map,
                        node_data=node_data, n_uavs=cfg.env.n_uavs)
        return Monitor(env)

    venv = DummyVecEnv([_env_fn])
    if os.path.exists(vec_norm_path):
        venv = VecNormalize.load(vec_norm_path, venv)
        venv.training = False
        venv.norm_reward = False

    model = PPO.load(model_path, env=venv)

    rewards, served_rates, deadline_rates = [], [], []
    for ep in range(n_episodes):
        obs = venv.reset()
        done = [False]
        ep_rew = 0.0
        while not done[0]:
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, done, infos = venv.step(action)
            ep_rew += rew[0]
        info = infos[0]
        rewards.append(ep_rew)
        served_rates.append(info.get("serve_rate", 0))
        deadline_rates.append(info.get("deadline_rate", 0))
        print(f"  Ep {ep+1:2d}: reward={ep_rew:.2f} | "
              f"served={info.get('serve_rate',0):.1%} | "
              f"deadline={info.get('deadline_rate',0):.1%} | "
              f"t={info.get('elapsed',0):.0f}s")

    print(f"\n  ── PPO Summary ({n_episodes} episodes) ──")
    print(f"  Avg reward        : {np.mean(rewards):.3f} ± {np.std(rewards):.3f}")
    print(f"  Avg serve rate    : {np.mean(served_rates):.1%}")
    print(f"  Avg deadline rate : {np.mean(deadline_rates):.1%}")
    venv.close()


def run_eval(args):
    print("\n" + "="*60)
    print("  UAV-MEC: EVALUATE PPO MODEL")
    print("="*60)
    ds, waypoints, node_map, node_data, _, _ = build_pipeline(args)
    _eval_model(waypoints, node_map, node_data, n_episodes=args.n)


# ─────────────────────────────────────────────────────────────────────────────
#  MODE: compare
# ─────────────────────────────────────────────────────────────────────────────
def _greedy_routes(positions, base_pos, n_uavs):
    """Greedy: gán lần lượt theo khoảng cách tăng dần."""
    dists = np.linalg.norm(positions - base_pos, axis=1)
    idx   = np.argsort(dists)
    routes = [[] for _ in range(n_uavs)]
    for i, nid in enumerate(idx):
        routes[i % n_uavs].append(int(nid))
    return routes


def _kmeans_routes(positions, base_pos, n_uavs):
    """K-means clustering để phân chia waypoints."""
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_uavs, random_state=0, n_init=10)
    labels = km.fit_predict(positions)
    routes = [list(np.where(labels == k)[0]) for k in range(n_uavs)]
    return routes


def run_compare(args):
    from utils.metrics import compute_metrics, print_metrics
    from utils.visualization import Visualizer

    print("\n" + "="*60)
    print("  UAV-MEC: METHOD COMPARISON")
    print("="*60)

    ds, waypoints, node_map, node_data, mbc_routes, base_pos = build_pipeline(args)
    positions  = np.array([[n.x, n.y] for n in ds.nodes])
    priorities = node_data["priorities"]
    deadlines  = node_data["deadlines"]
    N_nodes    = len(ds.nodes)

    results  = {}
    methods  = []
    metrics_list = []

    # ── MBC + mTSP (baseline) ──
    m = compute_metrics(mbc_routes, waypoints, base_pos, node_map,
                        priorities, deadlines, n_total_nodes=N_nodes)
    results["MBC+mTSP"] = m
    print_metrics(m, "MBC + mTSP")

    # ── Greedy ──
    g_routes = _greedy_routes(positions, base_pos, cfg.env.n_uavs)
    g_node_map = [[i] for i in range(len(positions))]
    m_g = compute_metrics(g_routes, positions, base_pos, g_node_map,
                          priorities, deadlines, n_total_nodes=N_nodes)
    results["Greedy"] = m_g
    print_metrics(m_g, "Greedy")

    # ── K-Means ──
    try:
        from sklearn.cluster import KMeans
        km_routes = _kmeans_routes(positions, base_pos, cfg.env.n_uavs)
        m_km = compute_metrics(km_routes, positions, base_pos, g_node_map,
                               priorities, deadlines, n_total_nodes=N_nodes)
        results["K-Means"] = m_km
        print_metrics(m_km, "K-Means")
    except ImportError:
        print("  [!] sklearn không có. Bỏ qua K-Means. pip install scikit-learn")

    # ── PPO+MBC (nếu đã train) ──
    model_path = cfg.ppo.model_path + ".zip"
    if os.path.exists(model_path):
        print("\n  [PPO+MBC] Đang đánh giá...")
        _eval_model(waypoints, node_map, node_data, n_episodes=args.n)

    # ── So sánh trực quan ──
    method_names  = list(results.keys())
    metric_values = list(results.values())

    viz = Visualizer()
    viz.plot_comparison(method_names, metric_values, fname="comparison.png")
    viz.plot_trajectories(mbc_routes, waypoints, base_pos, positions, priorities,
                          title="MBC + mTSP Trajectories")

    # Bảng tóm tắt
    print("\n  ── Bảng so sánh tổng hợp ──")
    print(f"  {'Method':<15} {'WP':>6} {'T(s)':>9} {'DeadlineRate':>14}")
    print(f"  {'-'*46}")
    for name, m in results.items():
        print(f"  {name:<15} {m['n_waypoints']:>6} "
              f"{m['T_total_s']:>9.1f} {m['deadline_rate']:>13.1%}")


# ─────────────────────────────────────────────────────────────────────────────
#  MODE: map
# ─────────────────────────────────────────────────────────────────────────────
def run_map(args):
    """Tạo bản đồ Folium tương tác với dữ liệu OSM thực."""
    from utils.visualization import Visualizer

    print("\n" + "="*60)
    print("  UAV-MEC: INTERACTIVE MAP (OpenStreetMap)")
    print("="*60)

    ds, waypoints, node_map, node_data, routes, base_pos = build_pipeline(args)

    viz = Visualizer()
    viz.plot_folium_map(
        iot_nodes   = ds.nodes,
        waypoints   = waypoints,
        routes      = routes,
        base_pos    = base_pos,
        area_width  = cfg.env.area_width,
        area_height = cfg.env.area_height,
        center_lat  = OSM_CENTER_LAT,
        center_lon  = OSM_CENTER_LON,
        fname       = "osm_map.html",
    )
    print("\n  Mở file outputs/plots/osm_map.html trong trình duyệt để xem bản đồ!")


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="UAV Trajectory Optimization – Main Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python main.py                           # demo với OSM data
  python main.py --mode eval --n 20        # đánh giá 20 episodes
  python main.py --mode compare            # so sánh các phương pháp
  python main.py --mode map                # bản đồ tương tác HTML
  python main.py --no-osm --nodes 100      # dùng synthetic data
        """,
    )
    parser.add_argument("--mode",     default="demo",
                        choices=["demo", "eval", "compare", "map"],
                        help="Chế độ chạy")
    parser.add_argument("--nodes",    type=int, default=cfg.env.n_nodes_total,
                        help="Số nodes IoT")
    parser.add_argument("--n",        type=int, default=10,
                        help="Số episodes đánh giá (eval/compare)")
    parser.add_argument("--scenario", default="random",
                        choices=["random", "clustered", "road"],
                        help="Kịch bản phân bố nodes")
    parser.add_argument("--no-osm",   action="store_true",
                        help="Bỏ qua OSM, dùng hoàn toàn synthetic")
    parser.add_argument("--reload",   action="store_true",
                        help="Tải lại OSM từ API (bỏ cache)")
    args = parser.parse_args()

    print("\n" + "█"*60)
    print("█   UAV Trajectory Optimization with Deep RL")
    print("█   TP. Hồ Chí Minh – ITS Dataset (OSM)")
    print("█"*60)

    dispatch = {
        "demo":    run_demo,
        "eval":    run_eval,
        "compare": run_compare,
        "map":     run_map,
    }
    dispatch[args.mode](args)


if __name__ == "__main__":
    main()
