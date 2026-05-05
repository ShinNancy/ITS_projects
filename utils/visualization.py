"""
utils/visualization.py
=======================
Vẽ đồ thị kết quả: phân bố nodes, quỹ đạo UAV, đường cong học, biểu đồ so sánh.
"""

from __future__ import annotations

import os
from typing import List, Dict, Optional
import numpy as np

import matplotlib
matplotlib.use("Agg")  # backend không cần GUI
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba


PRIORITY_COLORS = {1: "#e74c3c", 2: "#f39c12", 3: "#2ecc71"}
UAV_COLORS      = ["#3498db", "#9b59b6", "#1abc9c", "#e67e22",
                   "#e91e63", "#00bcd4", "#ff5722", "#607d8b"]


class Visualizer:
    """Công cụ vẽ đồ thị cho hệ thống UAV-MEC."""

    def __init__(self, save_dir: str = "outputs/plots"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    # ── Phân bố nodes ─────────────────────────────────────────────────────
    def plot_nodes(
        self,
        positions:  np.ndarray,
        priorities: np.ndarray,
        waypoints:  np.ndarray,
        node_map:   List[List[int]],
        base_pos:   np.ndarray,
        title:      str = "IoT Node Distribution",
        fname:      str = "nodes.png",
    ) -> None:
        fig, ax = plt.subplots(figsize=(10, 10))

        # Vẽ clusters (vòng tròn)
        from config import cfg
        for i, wp in enumerate(waypoints):
            circle = plt.Circle(wp, cfg.uav.comm_range,
                                color="#3498db", alpha=0.08, linewidth=0.5, fill=True)
            ax.add_patch(circle)

        # Vẽ nodes
        for p, color in PRIORITY_COLORS.items():
            mask = priorities == p
            ax.scatter(positions[mask, 0], positions[mask, 1],
                       c=color, s=25, label=f"Priority {p}", zorder=3, alpha=0.8)

        # Vẽ waypoints
        ax.scatter(waypoints[:, 0], waypoints[:, 1],
                   marker="^", c="#2c3e50", s=100, zorder=5, label="Waypoint")

        # Vẽ base station
        ax.scatter(*base_pos, marker="*", c="gold", s=300, zorder=6,
                   edgecolors="black", linewidths=0.8, label="Base Station")

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.legend(loc="upper right", fontsize=10)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

        path = os.path.join(self.save_dir, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved → {path}")

    # ── Quỹ đạo UAV ───────────────────────────────────────────────────────
    def plot_trajectories(
        self,
        routes:     List[List[int]],
        waypoints:  np.ndarray,
        base_pos:   np.ndarray,
        positions:  Optional[np.ndarray] = None,
        priorities: Optional[np.ndarray] = None,
        title:      str = "UAV Trajectories",
        fname:      str = "trajectories.png",
    ) -> None:
        fig, ax = plt.subplots(figsize=(11, 11))

        # Vẽ nodes nền nếu có
        if positions is not None and priorities is not None:
            for p, color in PRIORITY_COLORS.items():
                mask = priorities == p
                ax.scatter(positions[mask, 0], positions[mask, 1],
                           c=color, s=18, alpha=0.4, zorder=2)

        # Vẽ quỹ đạo từng UAV
        for u, route in enumerate(routes):
            if not route:
                continue
            color = UAV_COLORS[u % len(UAV_COLORS)]
            pts = [base_pos] + [waypoints[i] for i in route] + [base_pos]

            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, color=color, linewidth=1.8,
                    marker="o", markersize=5, alpha=0.85, label=f"UAV {u}")

            # Đánh số thứ tự thăm
            for step, wp_idx in enumerate(route, 1):
                ax.annotate(
                    str(step),
                    waypoints[wp_idx],
                    fontsize=7, ha="center", va="center",
                    color="white",
                    bbox=dict(boxstyle="circle,pad=0.2", fc=color, ec="none"),
                    zorder=7,
                )

        # Base station
        ax.scatter(*base_pos, marker="*", c="gold", s=350, zorder=8,
                   edgecolors="black", linewidths=0.8, label="Base Station")

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.legend(loc="upper right", fontsize=10)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

        path = os.path.join(self.save_dir, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved → {path}")

    # ── So sánh phương pháp ───────────────────────────────────────────────
    def plot_comparison(
        self,
        methods:  List[str],
        metrics:  List[Dict[str, float]],
        fname:    str = "comparison.png",
    ) -> None:
        keys   = ["n_waypoints", "T_total_s", "deadline_rate"]
        labels = ["# Waypoints", "Flight Time (s)", "Deadline Rate"]
        colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, key, label in zip(axes, keys, labels):
            vals = [m[key] for m in metrics]
            bars = ax.bar(methods, vals, color=colors, edgecolor="white", linewidth=0.8)
            ax.set_title(label, fontsize=12)
            ax.set_ylabel(label)
            ax.set_ylim(0, max(vals) * 1.25)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + max(vals)*0.02,
                        f"{val:.2f}" if isinstance(val, float) else str(val),
                        ha="center", va="bottom", fontsize=9)
            ax.tick_params(axis="x", rotation=20)

        fig.suptitle("Method Comparison", fontsize=14, fontweight="bold")
        fig.tight_layout()

        path = os.path.join(self.save_dir, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved → {path}")

    # ── Đường cong học ───────────────────────────────────────────────────
    def plot_training_curve(
        self,
        rewards:    List[float],
        window:     int = 50,
        fname:      str = "training_curve.png",
    ) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(rewards))
        ax.plot(x, rewards, alpha=0.3, color="#3498db", label="Episode reward")

        if len(rewards) >= window:
            avg = np.convolve(rewards, np.ones(window)/window, mode="valid")
            ax.plot(np.arange(window-1, len(rewards)), avg,
                    color="#e74c3c", linewidth=2, label=f"MA-{window}")

        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.set_title("PPO Training Curve", fontsize=13)
        ax.legend()
        ax.grid(True, alpha=0.3)

        path = os.path.join(self.save_dir, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved → {path}")

    # ── Bản đồ folium (HTML tương tác) ───────────────────────────────────
    def plot_folium_map(
        self,
        iot_nodes,        # List[IoTNode]
        waypoints:  np.ndarray,
        routes:     List[List[int]],
        base_pos:   np.ndarray,
        area_width: float,
        area_height:float,
        center_lat: float,
        center_lon: float,
        fname:      str = "map.html",
    ) -> None:
        try:
            import folium
        except ImportError:
            print("[Visualizer] folium chưa cài. pip install folium")
            return

        import math
        R = 6_371_000.0

        def xy_to_latlon(x, y):
            dx = x - area_width  / 2
            dy = y - area_height / 2
            lat = center_lat + math.degrees(dy / R)
            lon = center_lon + math.degrees(dx / (R * math.cos(math.radians(center_lat))))
            return lat, lon

        m = folium.Map(location=[center_lat, center_lon], zoom_start=15,
                       tiles="OpenStreetMap")

        pri_hex = {1: "#e74c3c", 2: "#f39c12", 3: "#2ecc71"}

        # Vẽ IoT nodes
        for node in iot_nodes:
            lat, lon = xy_to_latlon(node.x, node.y)
            folium.CircleMarker(
                location=[lat, lon],
                radius=5,
                color=pri_hex.get(node.priority, "#95a5a6"),
                fill=True, fill_opacity=0.8,
                popup=f"ID:{node.node_id} | {node.node_type} | P{node.priority}",
            ).add_to(m)

        # Vẽ waypoints
        for i, wp in enumerate(waypoints):
            lat, lon = xy_to_latlon(wp[0], wp[1])
            folium.Marker(
                location=[lat, lon],
                icon=folium.Icon(color="blue", icon="info-sign"),
                popup=f"WP {i}",
            ).add_to(m)

        # Vẽ quỹ đạo UAV
        uav_colors_folium = ["blue", "red", "green", "purple", "orange"]
        base_lat, base_lon = xy_to_latlon(base_pos[0], base_pos[1])
        for u, route in enumerate(routes):
            if not route:
                continue
            color = uav_colors_folium[u % len(uav_colors_folium)]
            pts = [(base_lat, base_lon)]
            for wp_idx in route:
                lat, lon = xy_to_latlon(waypoints[wp_idx][0], waypoints[wp_idx][1])
                pts.append((lat, lon))
            pts.append((base_lat, base_lon))
            folium.PolyLine(pts, color=color, weight=2.5,
                            opacity=0.8, tooltip=f"UAV {u}").add_to(m)

        # Base station
        folium.Marker(
            [base_lat, base_lon],
            icon=folium.Icon(color="black", icon="home"),
            popup="Base Station",
        ).add_to(m)

        path = os.path.join(self.save_dir, fname)
        m.save(path)
        print(f"[Visualizer] Interactive map saved → {path}")
