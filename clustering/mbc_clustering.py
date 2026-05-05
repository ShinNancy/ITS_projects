# clustering/mbc_clustering.py
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Set

@dataclass
class Cluster:
    node_ids: Set[int] = field(default_factory=set)
    center: np.ndarray = None
    radius: float = 0.0
    
    def __post_init__(self):
        if self.center is None:
            self.center = np.zeros(2)

def compute_mbc(points: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Tính Minimum Bounding Circle.
    points: shape (N, 2)
    Returns: (radius, center)
    """
    if len(points) == 1:
        return 0.0, points[0].astype(float)
    
    pts = points.astype(np.float32)
    (cx, cy), radius = cv2.minEnclosingCircle(pts)
    return float(radius), np.array([cx, cy])

def hierarchical_mbc_clustering(
    node_coords: np.ndarray, 
    comm_range: float
) -> List[Cluster]:
    """
    Hierarchical Clustering với MBC từ paper Maeda et al. (2025).
    
    Args:
        node_coords: shape (N, 2) — tọa độ các nodes
        comm_range: R — communication range của UAV
    
    Returns:
        List[Cluster] — mỗi cluster là một waypoint
    
    Complexity: O(N²) per merge step → O(N³) worst case
    """
    N = len(node_coords)
    
    # Step 1-2: Mỗi node là một cluster riêng
    clusters: List[Cluster] = []
    for i in range(N):
        c = Cluster(node_ids={i}, center=node_coords[i].copy())
        clusters.append(c)
    
    # Precompute MBC cache để tránh tính lại
    # {frozenset(ids): (radius, center)}
    mbc_cache = {}
    
    def get_mbc(ids_set):
        key = frozenset(ids_set)
        if key not in mbc_cache:
            pts = node_coords[list(ids_set)]
            radius, center = compute_mbc(pts)
            mbc_cache[key] = (radius, center)
        return mbc_cache[key]
    
    # Pre-initialize single-node MBCs
    for i in range(N):
        mbc_cache[frozenset({i})] = (0.0, node_coords[i].copy())
    
    # Step 3-5: Iterative merging
    iteration = 0
    while len(clusters) > 1:
        best_radius = float('inf')
        best_i, best_j = -1, -1
        best_center = None
        
        # Tìm cặp cluster có merged MBC nhỏ nhất
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                merged_ids = clusters[i].node_ids | clusters[j].node_ids
                radius, center = get_mbc(merged_ids)
                
                if radius < best_radius:
                    best_radius = radius
                    best_i, best_j = i, j
                    best_center = center
        
        # Step 5: Merge nếu radius < R
        if best_radius < comm_range:
            merged_ids = clusters[best_i].node_ids | clusters[best_j].node_ids
            new_cluster = Cluster(
                node_ids=merged_ids,
                center=best_center,
                radius=best_radius
            )
            # Xóa cũ, thêm mới
            clusters = [c for k, c in enumerate(clusters) 
                       if k not in (best_i, best_j)]
            clusters.append(new_cluster)
        else:
            break  # Step 6: Không merge được nữa
        
        iteration += 1
        if iteration % 10 == 0:
            print(f"  Iteration {iteration}: {len(clusters)} clusters")
    
    # Cập nhật center cho tất cả clusters
    for cluster in clusters:
        pts = node_coords[list(cluster.node_ids)]
        _, center = compute_mbc(pts)
        cluster.center = center
    
    return clusters


class DynamicMBCReclustering:
    """
    Wrapper để re-cluster khi môi trường thay đổi.
    Dùng trong DRL khi có nodes mới hoặc nodes di chuyển.
    """
    
    def __init__(self, comm_range: float, recompute_interval: int = 10):
        self.R = comm_range
        self.recompute_interval = recompute_interval
        self.clusters = []
        self.waypoints = []
        self._step_count = 0
    
    def update(self, node_coords: np.ndarray, 
               served_mask: np.ndarray) -> List[np.ndarray]:
        """
        Cập nhật clustering với trạng thái hiện tại.
        Chỉ cluster lại sau mỗi recompute_interval steps.
        """
        self._step_count += 1
        
        if self._step_count % self.recompute_interval == 0:
            # Chỉ cluster nodes chưa phục vụ
            unserved_indices = np.where(~served_mask)[0]
            
            if len(unserved_indices) == 0:
                self.waypoints = []
                return []
            
            unserved_coords = node_coords[unserved_indices]
            self.clusters = hierarchical_mbc_clustering(
                unserved_coords, self.R
            )
            self.waypoints = [c.center for c in self.clusters]
        
        return self.waypoints