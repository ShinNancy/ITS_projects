"""
utils/metrics.py
================
Tính toán và tổng hợp các metric đánh giá hiệu năng hệ thống UAV-MEC.
"""

from __future__ import annotations
from typing import List, Dict
import numpy as np


def compute_metrics(
    routes:       List[List[int]],
    waypoints:    np.ndarray,
    base_pos:     np.ndarray,
    node_map:     List[List[int]],
    priorities:   np.ndarray,
    deadlines:    np.ndarray,
    speed:        float = 10.0,
    service_time: float = 5.0,
    n_total_nodes: int  = 0,
) -> Dict[str, float]:
    """
    Tính đầy đủ các metric từ kết quả routing.

    Returns
    -------
    dict với các key:
      - n_waypoints, total_dist_m, T_total_s
      - E_total_J (ước tính)
      - n_served, serve_rate, deadline_rate
      - n_uavs_used, max_uav_dist
    """
    from environment.energy_model import energy_model

    n_uavs = len(routes)
    T_per_uav   = []
    E_per_uav   = []
    dist_per_uav = []
    served_nodes = set()
    on_time_count = 0

    for u, route in enumerate(routes):
        if not route:
            T_per_uav.append(0.0)
            E_per_uav.append(0.0)
            dist_per_uav.append(0.0)
            continue

        pos   = base_pos.copy()
        t     = 0.0
        e     = 0.0
        dist  = 0.0

        for wp_idx in route:
            target = waypoints[wp_idx]
            d      = float(np.linalg.norm(target - pos))
            t_fly  = d / speed
            e_fly  = energy_model.energy_segment(d, speed)
            e_svc  = energy_model.energy_hover(service_time)

            t    += t_fly + service_time
            e    += e_fly + e_svc
            dist += d
            pos   = target

            # Phục vụ nodes trong cluster
            for nid in node_map[wp_idx]:
                served_nodes.add(nid)
                if t <= deadlines[nid]:
                    on_time_count += 1

        # Về base
        d_back = float(np.linalg.norm(base_pos - pos))
        t     += d_back / speed
        e     += energy_model.energy_segment(d_back, speed)
        dist  += d_back

        T_per_uav.append(t)
        E_per_uav.append(e)
        dist_per_uav.append(dist)

    n_nodes  = n_total_nodes or sum(len(m) for m in node_map)
    n_served = len(served_nodes)

    return {
        "n_waypoints":    int(sum(len(r) for r in routes)),
        "total_dist_m":   float(sum(dist_per_uav)),
        "T_total_s":      float(max(T_per_uav)) if T_per_uav else 0.0,
        "E_total_J":      float(sum(E_per_uav)),
        "n_served":       n_served,
        "n_total_nodes":  n_nodes,
        "serve_rate":     n_served / max(n_nodes, 1),
        "deadline_rate":  on_time_count / max(n_served, 1),
        "n_uavs_used":    int(sum(1 for r in routes if r)),
        "max_uav_dist":   float(max(dist_per_uav)) if dist_per_uav else 0.0,
    }


def print_metrics(metrics: Dict[str, float], label: str = "Results") -> None:
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  Waypoints visited : {metrics['n_waypoints']}")
    print(f"  Total distance    : {metrics['total_dist_m']:.1f} m")
    print(f"  Total flight time : {metrics['T_total_s']:.1f} s  ({metrics['T_total_s']/60:.1f} min)")
    print(f"  Total energy      : {metrics['E_total_J']/1000:.1f} kJ")
    print(f"  Nodes served      : {metrics['n_served']}/{metrics['n_total_nodes']} ({metrics['serve_rate']:.1%})")
    print(f"  Deadline rate     : {metrics['deadline_rate']:.1%}")
    print(f"  UAVs used         : {metrics['n_uavs_used']}")
    print(f"{'='*55}\n")
