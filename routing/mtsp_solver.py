"""
routing/mtsp_solver.py
======================
Giải bài toán mTSP (Multiple Traveling Salesman Problem) bằng Google OR-Tools.
Phân công các waypoints cho U UAVs sao cho tổng quãng đường nhỏ nhất.

Cài đặt: pip install ortools
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np

try:
    from ortools.constraint_solver import routing_enums_pb2
    from ortools.constraint_solver import pywrapcpmodel
    from ortools.constraint_solver import pywrapcp
    ORTOOLS_AVAILABLE = True
except ImportError:
    try:
        # Thử import theo cách khác
        from ortools.constraint_solver import routing_enums_pb2, pywrapcp
        ORTOOLS_AVAILABLE = True
    except ImportError:
        ORTOOLS_AVAILABLE = False
        print("[MTSPSolver] ortools chưa cài. Chạy: pip install ortools")

from config import cfg


class MTSPSolver:
    """
    Giải bài toán mTSP dùng OR-Tools Vehicle Routing.

    Mỗi UAV xuất phát từ base → thăm một tập waypoints → về base.
    Mục tiêu: cân bằng tải giữa các UAV (minimax route length).

    Parameters
    ----------
    base_pos   : tọa độ base station (m)
    n_vehicles : số UAVs
    time_limit : giới hạn thời gian giải (giây)
    """

    def __init__(
        self,
        base_pos:   np.ndarray,
        n_vehicles: int = cfg.env.n_uavs,
        time_limit: int = cfg.routing.time_limit_sec,
    ):
        self.base_pos   = np.array(base_pos, dtype=np.float64)
        self.n_vehicles = n_vehicles
        self.time_limit = time_limit

    def _build_distance_matrix(self, waypoints: np.ndarray) -> List[List[int]]:
        """
        Xây dựng ma trận khoảng cách (x100 để dùng integer solver).
        Index 0 = base station, 1..M = waypoints.
        """
        all_points = np.vstack([self.base_pos, waypoints])  # (M+1, 2)
        n = len(all_points)
        dist = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                d = float(np.linalg.norm(all_points[i] - all_points[j]))
                dist[i][j] = int(d * 100)  # scale lên để giữ độ chính xác
        return dist

    def solve(
        self,
        waypoints: np.ndarray,
    ) -> Tuple[List[List[int]], float]:
        """
        Tìm phân công waypoints tối ưu cho các UAVs.

        Parameters
        ----------
        waypoints : np.ndarray shape (M, 2)

        Returns
        -------
        routes    : List[List[int]] – routes[u] = [wp_idx, ...] cho UAV u
        total_dist: tổng khoảng cách (mét)
        """
        M = len(waypoints)
        if M == 0:
            return [[] for _ in range(self.n_vehicles)], 0.0

        if not ORTOOLS_AVAILABLE:
            print("[MTSPSolver] OR-Tools unavailable. Dùng greedy fallback.")
            return self._greedy_assignment(waypoints)

        dist_matrix = self._build_distance_matrix(waypoints)
        n_locs = M + 1  # +1 cho depot (base)

        manager = pywrapcp.RoutingIndexManager(
            n_locs, self.n_vehicles, 0  # depot = index 0
        )
        routing = pywrapcp.RoutingModel(manager)

        # ── Distance callback ──
        def distance_callback(from_index, to_index):
            i = manager.IndexToNode(from_index)
            j = manager.IndexToNode(to_index)
            return dist_matrix[i][j]

        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

        # ── Tổng quãng đường mỗi xe → Minimax ──
        dimension_name = "Distance"
        routing.AddDimension(
            transit_callback_index,
            0,              # no slack
            int(1e9),       # max distance per vehicle
            True,           # start cumul to zero
            dimension_name,
        )
        dist_dimension = routing.GetDimensionOrDie(dimension_name)
        dist_dimension.SetGlobalSpanCostCoefficient(100)

        # ── Search parameters ──
        search_params = pywrapcp.DefaultRoutingSearchParameters()
        search_params.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        search_params.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        search_params.time_limit.seconds = self.time_limit
        search_params.log_search = False

        # ── Solve ──
        solution = routing.SolveWithParameters(search_params)

        if solution:
            return self._extract_routes(manager, routing, solution, M)
        else:
            print("[MTSPSolver] No solution found. Dùng greedy fallback.")
            return self._greedy_assignment(waypoints)

    def _extract_routes(self, manager, routing, solution, M: int
                        ) -> Tuple[List[List[int]], float]:
        """Trích xuất routes từ OR-Tools solution."""
        routes: List[List[int]] = []
        total_dist = 0.0

        for vehicle_id in range(self.n_vehicles):
            index = routing.Start(vehicle_id)
            route_wp: List[int] = []
            while not routing.IsEnd(index):
                node = manager.IndexToNode(index)
                if node != 0:                         # bỏ qua depot
                    route_wp.append(node - 1)         # chuyển về 0-indexed waypoint
                index = solution.Value(routing.NextVar(index))
            routes.append(route_wp)
            total_dist += solution.ObjectiveValue() / 100.0  # chia lại

        return routes, total_dist

    def _greedy_assignment(
        self, waypoints: np.ndarray
    ) -> Tuple[List[List[int]], float]:
        """
        Greedy fallback: phân công lần lượt theo khoảng cách từ base.
        """
        M = len(waypoints)
        routes = [[] for _ in range(self.n_vehicles)]
        dists  = np.linalg.norm(waypoints - self.base_pos, axis=1)
        sorted_idx = np.argsort(dists)

        for i, wp_idx in enumerate(sorted_idx):
            routes[i % self.n_vehicles].append(int(wp_idx))

        total = sum(
            sum(np.linalg.norm(waypoints[r[i]] - waypoints[r[i - 1]])
                for i in range(1, len(r)))
            for r in routes if len(r) > 1
        )
        return routes, float(total)

    def print_solution(
        self,
        routes:    List[List[int]],
        waypoints: np.ndarray,
    ) -> None:
        """In kết quả phân công."""
        print(f"\n{'='*50}")
        print(f"mTSP Solution: {self.n_vehicles} UAVs, {len(waypoints)} waypoints")
        print(f"{'='*50}")
        total = 0.0
        for u, route in enumerate(routes):
            if not route:
                print(f"  UAV {u}: Không được phân công waypoint")
                continue
            pts  = [self.base_pos] + [waypoints[i] for i in route] + [self.base_pos]
            dist = sum(np.linalg.norm(pts[i+1]-pts[i]) for i in range(len(pts)-1))
            total += dist
            print(f"  UAV {u}: base → {' → '.join(str(r) for r in route)} → base  "
                  f"({dist:.0f} m, {len(route)} waypoints)")
        print(f"  Total distance: {total:.0f} m")
