"""
environment/energy_model.py
============================
Mô hình tiêu thụ năng lượng cho UAV cánh quạt (rotary-wing).
Theo: Zeng, Y., Xu, J., & Zhang, R. (2019).
      "Energy Minimization for Wireless Communication with Rotary-Wing UAV"
      IEEE TWC, 18(4), 2329-2345.

Công thức:
  P_fly(v) = P0*(1 + 3*v²/U_tip²)
           + Pi * sqrt(sqrt(1 + v⁴/(4*v0⁴)) - v²/(2*v0²))
           + 0.5 * d0 * rho * s * A * v³
"""

from __future__ import annotations
import numpy as np
from config import cfg


class RotaryWingEnergyModel:
    """
    Mô hình năng lượng UAV cánh quạt.

    Parameters lấy từ cfg.uav, tương ứng DJI Matrice 300 RTK (ước tính).
    """

    def __init__(self):
        u = cfg.uav
        self.P0    = u.P0       # Blade profile power khi hover (W)
        self.Pi    = u.Pi       # Induced power khi hover (W)
        self.U_tip = u.U_tip    # Tip speed (m/s)
        self.v0    = u.v0       # Mean rotor induced velocity (m/s)
        self.d0    = u.d0       # Fuselage drag ratio
        self.rho   = u.rho      # Air density (kg/m³)
        self.s     = u.s        # Rotor solidity
        self.A     = u.A        # Rotor disc area (m²)

        # Precompute constants
        self._c1 = 3.0 / (self.U_tip ** 2)
        self._c2 = 0.5 * self.d0 * self.rho * self.s * self.A

    def power(self, v: float) -> float:
        """
        Tính công suất tiêu thụ (Watt) khi bay với tốc độ v (m/s).

        P(v) = P0*(1 + 3v²/U_tip²)
             + Pi * [sqrt(1 + v⁴/4v0⁴) - v²/2v0²]^(1/2)
             + (1/2)*d0*rho*s*A*v³
        """
        v = max(v, 0.0)
        term_blade   = self.P0 * (1.0 + self._c1 * v * v)
        inner        = np.sqrt(1.0 + v**4 / (4.0 * self.v0**4)) - v**2 / (2.0 * self.v0**2)
        term_induced = self.Pi * np.sqrt(max(inner, 0.0))
        term_drag    = self._c2 * v**3
        return term_blade + term_induced + term_drag

    def energy_segment(self, distance: float, v: float) -> float:
        """
        Năng lượng (Joule) di chuyển một đoạn thẳng dài `distance` mét
        với tốc độ `v` m/s.

        E = P(v) * distance / v
        """
        if v <= 0 or distance <= 0:
            return 0.0
        return self.power(v) * distance / v

    def energy_hover(self, duration: float) -> float:
        """Năng lượng tiêu thụ khi hover tại chỗ trong `duration` giây."""
        return self.power(0.0) * duration

    def optimal_speed(
        self,
        v_min: float = 1.0,
        v_max: float = cfg.uav.speed_max,
        n_points: int = 500,
    ) -> float:
        """
        Tìm tốc độ tối ưu (tiêu thụ ít năng lượng/mét nhất).
        Minimum của P(v)/v ↔ minimum năng lượng/mét.
        """
        vs = np.linspace(v_min, v_max, n_points)
        energy_per_meter = np.array([self.power(v) / v for v in vs])
        return float(vs[np.argmin(energy_per_meter)])

    def power_profile(self, v_max: float = 20.0, n: int = 100):
        """Trả về (speeds, powers) để vẽ đồ thị."""
        speeds = np.linspace(0, v_max, n)
        powers = np.array([self.power(v) for v in speeds])
        return speeds, powers


# Singleton
energy_model = RotaryWingEnergyModel()
