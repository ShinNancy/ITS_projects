"""
config.py – Cấu hình trung tâm cho toàn bộ project UAV-DRL
"""
from dataclasses import dataclass, field
from typing import Tuple, List

# OSM Bounding Box: Quận 1–3, TP. Hồ Chí Minh 
OSM_BBOX = {
    "south": 10.760, "west": 106.680,
    "north": 10.800, "east": 106.710,
}
OSM_CENTER_LAT = 10.780
OSM_CENTER_LON = 106.695
OSM_CACHE_FILE = "data/osm_nodes.json"

#  Môi trường 
@dataclass
class EnvConfig:
    area_width:  float = 3200.0    # mét (W–E)
    area_height: float = 4450.0    # mét (S–N)
    n_nodes_total: int = 200
    n_nodes_synth: int = 50        # bổ sung nếu OSM ít hơn mục tiêu
    priority_ratio: Tuple = (0.20, 0.50, 0.30)  # P1, P2, P3
    deadline_p1: Tuple = (60,  120)
    deadline_p2: Tuple = (180, 360)
    deadline_p3: Tuple = (600, 900)
    data_size_mb_range: Tuple = (1.0, 10.0)
    n_uavs: int = 4
    w1: float = 0.40   # trọng số thời gian
    w2: float = 0.20   # trọng số năng lượng
    w3: float = 0.40   # trọng số deadline
    seed: int = 42

# UAV 
@dataclass
class UAVConfig:
    speed:             float = 10.0
    speed_max:         float = 15.0
    altitude:          float = 100.0
    comm_range:        float = 100.0
    battery_capacity:  float = 100_000.0  # Joule
    service_time:      float = 5.0        # giây/waypoint
    collection_rate:   float = 10.0       # nodes/giây
    # Tham số năng lượng (Zeng 2019 – DJI Matrice 300 ước tính)
    P0:    float = 79.856
    Pi:    float = 88.628
    U_tip: float = 120.0
    v0:    float = 4.03
    d0:    float = 0.6
    rho:   float = 1.225
    s:     float = 0.05
    A:     float = 0.503
    mass:  float = 9.0
    g:     float = 9.81

# Phân cụm MBC 
@dataclass
class ClusterConfig:
    max_radius: float = 100.0
    max_iter:   int   = 10_000
    eps:        float = 1e-6

# mTSP (OR-Tools)
@dataclass
class RoutingConfig:
    time_limit_sec: int = 30
    first_solution:  str = "PATH_CHEAPEST_ARC"
    local_search:    str = "GUIDED_LOCAL_SEARCH"

# PPO 
@dataclass
class PPOConfig:
    total_timesteps: int   = 2_000_000
    n_steps:         int   = 2048
    batch_size:      int   = 64
    n_epochs:        int   = 10
    learning_rate:   float = 3e-4
    gamma:           float = 0.99
    gae_lambda:      float = 0.95
    clip_range:      float = 0.2
    ent_coef:        float = 0.01
    vf_coef:         float = 0.5
    max_grad_norm:   float = 0.5
    net_arch:        List  = field(default_factory=lambda: [256, 256])
    activation_fn:   str   = "tanh"
    tensorboard_log: str   = "outputs/logs"
    save_freq:       int   = 50_000
    model_path:      str   = "models/ppo_uav"
    seed:            int   = 42
    device:          str   = "auto"

# Đánh giá 
@dataclass
class EvalConfig:
    n_eval_episodes: int = 20
    results_dir:     str = "outputs"

# Singleton 
@dataclass
class Config:
    env:     EnvConfig     = field(default_factory=EnvConfig)
    uav:     UAVConfig     = field(default_factory=UAVConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    ppo:     PPOConfig     = field(default_factory=PPOConfig)
    eval:    EvalConfig    = field(default_factory=EvalConfig)

cfg = Config()
cfg.cluster.max_radius = cfg.uav.comm_range
