"""
environment/uav_env.py
======================
Môi trường Gymnasium đa UAV cho bài toán tối ưu quỹ đạo UAV-MEC.

State:  [UAV positions+energy (4U), node AoI (N), deadline ratio (N),
         priority (N), waypoint visited (M), step ratio (1)]
Action: waypoint index (0..M) → 0 = quay về base
Reward: r_service + r_deadline + r_energy + r_penalty
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import List, Optional, Tuple, Dict

from .energy_model import energy_model
from config import cfg


class UAVMECEnv(gym.Env):
    """
    Môi trường đa UAV cho UAV-assisted Edge Computing.

    Dùng cho huấn luyện PPO với Stable-Baselines3.
    Mặc định single-agent điều phối tất cả U UAVs (centralized).

    Parameters
    ----------
    waypoints   : np.ndarray shape (M, 2) – tọa độ các waypoints (mét)
    node_map    : List[List[int]] – cluster_id → [node_ids]
    node_data   : dict với keys 'priorities', 'deadlines', 'data_sizes'
    n_uavs      : số UAV
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        waypoints:  np.ndarray,
        node_map:   List[List[int]],
        node_data:  Dict[str, np.ndarray],
        n_uavs:     int  = cfg.env.n_uavs,
        speed:      float = cfg.uav.speed,
        service_t:  float = cfg.uav.service_time,
        battery:    float = cfg.uav.battery_capacity,
        area_w:     float = cfg.env.area_width,
        area_h:     float = cfg.env.area_height,
        base_pos:   Optional[np.ndarray] = None,
        seed:       int   = cfg.env.seed,
    ):
        super().__init__()

        self.waypoints  = np.array(waypoints, dtype=np.float32)  # (M, 2)
        self.node_map   = node_map         # cluster → node_ids
        self.priorities = np.array(node_data["priorities"], dtype=np.int32)
        self.deadlines  = np.array(node_data["deadlines"],  dtype=np.float32)
        self.data_sizes = np.array(node_data.get("data_sizes",
                                   np.ones(len(self.priorities))), dtype=np.float32)

        self.M         = len(self.waypoints)    # số waypoints
        self.N         = len(self.priorities)   # số nodes
        self.n_uavs    = n_uavs
        self.speed     = speed
        self.service_t = service_t
        self.E_max     = battery
        self.area_w    = area_w
        self.area_h    = area_h

        # Base station: giữa vùng
        self.base = np.array(
            base_pos if base_pos is not None else [area_w / 2, area_h / 2],
            dtype=np.float32,
        )

        # T_max ước tính = 3× thời gian tối thiểu phục vụ tất cả
        avg_dist = np.mean([np.linalg.norm(w - self.base) for w in self.waypoints])
        self.T_max = float(3 * self.M * (avg_dist / speed + service_t) / n_uavs + 60)

        # ── Observation Space ──────────────────────────────────────────────
        # [uav_x(U), uav_y(U), uav_energy(U), uav_active(U),
        #  node_aoi(N), node_deadline_ratio(N), node_priority(N),
        #  wp_visited(M), step_ratio(1)]
        obs_dim = 4 * n_uavs + 3 * self.N + self.M + 1
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        # ── Action Space ───────────────────────────────────────────────────
        # Hành động: chỉ số UAV và waypoint tiếp theo
        # Đơn giản hóa: agent chọn waypoint cho UAV_current (round-robin)
        self.action_space = spaces.Discrete(self.M + 1)  # 0=base, 1..M=waypoints

        self._rng = np.random.default_rng(seed)
        self._init_state()

    # ── Khởi tạo/Reset ────────────────────────────────────────────────────
    def _init_state(self):
        """Khởi tạo biến trạng thái."""
        self.uav_pos      = np.tile(self.base, (self.n_uavs, 1)).copy()  # (U,2)
        self.uav_energy   = np.full(self.n_uavs, self.E_max, dtype=np.float32)
        self.uav_active   = np.ones(self.n_uavs, dtype=bool)    # còn hoạt động
        self.uav_busy_til = np.zeros(self.n_uavs, dtype=np.float32)  # thời điểm rảnh

        self.wp_visited   = np.zeros(self.M, dtype=bool)
        self.node_aoi     = np.zeros(self.N, dtype=np.float32)
        self.node_served  = np.zeros(self.N, dtype=bool)

        self.elapsed      = 0.0
        self.current_uav  = 0     # UAV đang được điều khiển (round-robin)
        self.episode_step = 0
        self.max_steps    = self.M * 3 + 10

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._init_state()
        obs = self._get_obs()
        return obs, {}

    # ── Bước mô phỏng ─────────────────────────────────────────────────────
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        action: 0 = UAV về base; 1..M = đến waypoint (action-1)
        """
        self.episode_step += 1
        uav_idx = self.current_uav
        reward  = 0.0

        if not self.uav_active[uav_idx]:
            # UAV này hết pin hoặc đã về – chuyển sang UAV khác
            self._next_uav()
            obs = self._get_obs()
            return obs, 0.0, self._is_done(), False, self._info()

        # Xác định vị trí đích
        if action == 0:
            target = self.base.copy()
            wp_idx = -1
        else:
            wp_idx = action - 1
            target = self.waypoints[wp_idx]

        # Tính khoảng cách và thời gian di chuyển
        dist       = float(np.linalg.norm(target - self.uav_pos[uav_idx]))
        travel_t   = dist / self.speed if dist > 0 else 0.0
        energy_fly = energy_model.energy_segment(dist, self.speed)

        # Năng lượng hover khi dừng dịch vụ
        energy_svc = (energy_model.energy_hover(self.service_t)
                      if wp_idx >= 0 else 0.0)
        total_energy = energy_fly + energy_svc

        # Kiểm tra năng lượng
        if total_energy > self.uav_energy[uav_idx]:
            reward -= 5.0   # phạt hết pin
            self.uav_active[uav_idx] = False
        else:
            # Di chuyển
            self.uav_pos[uav_idx]    = target
            self.uav_energy[uav_idx] -= total_energy
            self.elapsed             = max(self.elapsed,
                                           self.uav_busy_til[uav_idx] + travel_t + self.service_t)
            self.uav_busy_til[uav_idx] = self.elapsed

            # Cập nhật AoI của tất cả nodes
            self.node_aoi += travel_t + self.service_t

            if wp_idx >= 0 and not self.wp_visited[wp_idx]:
                self.wp_visited[wp_idx] = True
                reward += 1.0   # phần thưởng cơ bản

                # Phục vụ các nodes trong cluster này
                for nid in self.node_map[wp_idx]:
                    if not self.node_served[nid]:
                        self.node_served[nid] = True
                        p = self.priorities[nid]
                        if self.elapsed <= self.deadlines[nid]:
                            reward += 2.0 * p   # bonus deadline
                        self.node_aoi[nid] = 0.0  # reset AoI

            # Phạt năng lượng nhẹ
            reward -= 0.1 * total_energy / self.E_max

        self._next_uav()
        obs       = self._get_obs()
        done      = self._is_done()
        truncated = self.episode_step >= self.max_steps

        return obs, float(reward), done, truncated, self._info()

    # ── Helpers ───────────────────────────────────────────────────────────
    def _next_uav(self):
        """Round-robin sang UAV tiếp theo còn hoạt động."""
        for _ in range(self.n_uavs):
            self.current_uav = (self.current_uav + 1) % self.n_uavs
            if self.uav_active[self.current_uav]:
                return

    def _is_done(self) -> bool:
        return (
            self.wp_visited.all()
            or not self.uav_active.any()
            or self.elapsed >= self.T_max
        )

    def _get_obs(self) -> np.ndarray:
        # Chuẩn hóa [0,1]
        uav_x = self.uav_pos[:, 0] / self.area_w
        uav_y = self.uav_pos[:, 1] / self.area_h
        uav_e = self.uav_energy    / self.E_max
        uav_a = self.uav_active.astype(np.float32)

        aoi_norm = np.clip(self.node_aoi / self.deadlines, 0, 1)
        dl_ratio = np.clip(self.elapsed  / self.deadlines, 0, 1)
        pri_norm = (self.priorities - 1) / 2.0   # [0, 0.5, 1]

        wp_vis  = self.wp_visited.astype(np.float32)
        step_r  = np.array([self.episode_step / self.max_steps], dtype=np.float32)

        return np.concatenate([
            uav_x, uav_y, uav_e, uav_a,
            aoi_norm, dl_ratio, pri_norm,
            wp_vis, step_r,
        ], dtype=np.float32)

    def _info(self) -> dict:
        served     = int(self.node_served.sum())
        on_time    = sum(
            1 for i, s in enumerate(self.node_served) if s and self.elapsed <= self.deadlines[i]
        )
        return {
            "served":        served,
            "total_nodes":   self.N,
            "serve_rate":    served / max(self.N, 1),
            "deadline_rate": on_time / max(served, 1),
            "elapsed":       self.elapsed,
            "energy_used":   float((self.E_max * self.n_uavs - self.uav_energy.sum())),
            "wp_visited":    int(self.wp_visited.sum()),
            "wp_total":      self.M,
        }

    def render(self, mode="human"):
        info = self._info()
        print(
            f"[UAVMECEnv] t={self.elapsed:.1f}s | "
            f"WP {info['wp_visited']}/{info['wp_total']} | "
            f"Served {info['served']}/{info['total_nodes']} | "
            f"DeadlineRate {info['deadline_rate']:.2%}"
        )
