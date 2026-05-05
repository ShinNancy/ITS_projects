# utils/metrics.py
import numpy as np
from typing import List, Dict

def compute_paper_metrics(trajectory: List[np.ndarray],
                          waypoints: List[np.ndarray],
                          node_assignments: Dict[int, List[int]],
                          v: float, ts: float, M: int) -> Dict:
    """
    Tính các metrics theo đúng công thức trong bài báo.
    So sánh được với kết quả paper.
    
    trajectory: list of positions UAV đã đi qua
    waypoints: list of waypoint positions
    node_assignments: {waypoint_idx: [node_ids]}
    """
    
    # Flight time t_f^[u] theo công thức (4)
    total_travel_time = 0.0
    total_process_time = 0.0
    
    for i in range(len(trajectory) - 1):
        dist = np.linalg.norm(
            np.array(trajectory[i+1]) - np.array(trajectory[i])
        )
        travel = dist / v
        total_travel_time += travel
        
        # Nếu điểm i+1 là waypoint
        wp_idx = _find_nearest_waypoint(trajectory[i+1], waypoints)
        if wp_idx is not None:
            n_nodes = len(node_assignments.get(wp_idx, []))
            process = ts * np.ceil(n_nodes / M)
            total_process_time += process
    
    flight_time = total_travel_time + total_process_time
    
    return {
        'flight_time': flight_time,
        'travel_time': total_travel_time,
        'process_time': total_process_time,
        'n_waypoints': len(waypoints),
        'total_distance': sum(
            np.linalg.norm(np.array(trajectory[i+1]) - np.array(trajectory[i]))
            for i in range(len(trajectory) - 1)
        )
    }

def _find_nearest_waypoint(pos, waypoints, threshold=10):
    for i, wp in enumerate(waypoints):
        if np.linalg.norm(np.array(pos) - np.array(wp)) < threshold:
            return i
    return None


# utils/visualization.py
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def plot_comparison(results: dict, title: str = "Method Comparison"):
    """
    Vẽ bảng so sánh giống Fig. 13 trong paper.
    results: {'method_name': {'n_nodes': [...], 'flight_time': [...], ...}}
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = {'Proposed': 'red', 'Greedy': 'blue', 
              'k-means': 'green', 'k-center': 'orange',
              'PPO-DRL': 'purple'}
    
    metrics = ['n_waypoints', 'flight_time', 'n_uavs']
    ylabels = ['# Data Collection Points', 
               'Total Flight Time (s)', 
               '# of UAVs']
    
    for ax, metric, ylabel in zip(axes, metrics, ylabels):
        for method_name, data in results.items():
            color = colors.get(method_name, 'gray')
            ax.plot(
                data['n_nodes'], data[metric],
                label=method_name,
                color=color,
                marker='o', markersize=4
            )
        
        ax.set_xlabel('# of Client Nodes')
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_trajectory(uav_positions: List[np.ndarray],
                   node_coords: np.ndarray,
                   served_times: np.ndarray,
                   comm_range: float,
                   area_size: float):
    """Vẽ quỹ đạo bay của UAV"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Plot trajectory line
    positions = np.array(uav_positions)
    ax.plot(positions[:, 0], positions[:, 1], 
            'b-', alpha=0.5, linewidth=1, label='UAV Path')
    
    # Colormap nodes theo thời gian phục vụ
    sc = ax.scatter(
        node_coords[:, 0], node_coords[:, 1],
        c=served_times, cmap='RdYlGn_r',
        s=30, zorder=5
    )
    plt.colorbar(sc, ax=ax, label='Service Time (s)')
    
    # Plot communication range circles tại một số vị trí
    for i in range(0, len(uav_positions), 20):
        circle = plt.Circle(
            uav_positions[i], comm_range,
            color='blue', fill=False, alpha=0.1, linewidth=0.5
        )
        ax.add_patch(circle)
    
    # Start/end marker
    ax.scatter(*uav_positions[0], c='green', s=200, 
               marker='*', zorder=10, label='Start')
    ax.scatter(*uav_positions[-1], c='red', s=200, 
               marker='X', zorder=10, label='End')
    
    ax.set_xlim(0, area_size)
    ax.set_ylim(0, area_size)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title('UAV Trajectory Visualization')
    plt.tight_layout()
    plt.savefig('trajectory.png', dpi=150, bbox_inches='tight')
    plt.show()