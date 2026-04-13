"""
Rydberg 阻塞控制 — Rydberg Blockade Controller
=================================================
通过 Rydberg 相互作用半径模拟 Li⁺ 间的库仑排斥，
防止一维通道中的电荷重叠。
"""

import numpy as np
from typing import Dict, Optional, List, Tuple
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import RYDBERG_CONFIG


class RydbergBlockade:
    """
    Rydberg 阻塞控制器
    
    物理映射:
    Li⁺ 库仑排斥 ⟷ Rydberg 阻塞效应
    
    当两个原子距离 R < R_b (阻塞半径) 时,
    它们不能同时被激发到 Rydberg 态，
    等价于 Li⁺ 不能同时占据相邻位点。
    
    R_b = (C_6 / Ω)^(1/6)
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or RYDBERG_CONFIG
        self.n_principal = self.config["n_principal"]
        self.blockade_radius = self.config["blockade_radius_um"]
        self.C6 = self._compute_C6()

    def _compute_C6(self) -> float:
        """
        计算 C_6 系数 (MHz·μm^6)。
        
        对于 Rb87 |nS> 态: C_6 ∝ n^11
        """
        n = self.n_principal
        # Rb87 参考值: C_6(|60S>) ≈ 140000 MHz·μm^6
        C6_ref = 140000.0
        n_ref = 60
        C6 = C6_ref * (n / n_ref) ** 11
        
        print(f"[Rydberg-Blockade] C₆ = {C6:.0f} MHz·μm⁶ (n={n})")
        return C6

    def compute_interaction_energy(self, R_um: float) -> float:
        """
        计算两个 Rydberg 原子在距离 R 处的相互作用能。
        
        V(R) = C_6 / R^6  (MHz)
        
        Args:
            R_um: 原子间距 (μm)
        """
        if R_um < 0.1:
            return self.C6 / 0.1 ** 6  # 避免奇点
        return self.C6 / R_um ** 6

    def compute_blockade_radius(self, omega_MHz: float) -> float:
        """
        计算阻塞半径。
        
        R_b = (C_6 / Ω)^(1/6)
        
        当 V(R_b) = Ω 时，双激发被阻塞。
        
        Args:
            omega_MHz: 拉比频率 (MHz)
        """
        Rb = (self.C6 / omega_MHz) ** (1/6)
        print(f"[Rydberg-Blockade] R_b = {Rb:.2f} μm (Ω={omega_MHz:.2f} MHz)")
        return Rb

    def compute_interaction_matrix(self, positions_um: np.ndarray) -> np.ndarray:
        """
        计算全局 Rydberg 相互作用矩阵。
        
        V_ij = C_6 / |r_i - r_j|^6  (MHz)
        
        Args:
            positions_um: 原子位置 (N, 2) or (N, 3), 单位 μm
        """
        n = len(positions_um)
        V = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i + 1, n):
                R = np.linalg.norm(positions_um[i] - positions_um[j])
                V[i, j] = self.compute_interaction_energy(R)
                V[j, i] = V[i, j]
        
        return V

    def get_blockade_graph(self, positions_um: np.ndarray,
                            omega_MHz: Optional[float] = None) -> Dict:
        """
        构建阻塞图：标记哪些原子对处于阻塞范围内。
        
        Returns:
            {
                blockade_pairs: [(i, j), ...],
                n_blocked: int,
                adjacency: {i: [j, ...]},
                max_independent_set_bound: int
            }
        """
        omega = omega_MHz or self.config["omega_max_MHz"]
        Rb = self.compute_blockade_radius(omega)
        
        n = len(positions_um)
        pairs = []
        adjacency = {i: [] for i in range(n)}
        
        for i in range(n):
            for j in range(i + 1, n):
                R = np.linalg.norm(positions_um[i] - positions_um[j])
                if R < Rb:
                    pairs.append((i, j))
                    adjacency[i].append(j)
                    adjacency[j].append(i)
        
        # 贪心估计最大独立集大小 (可同时激发的原子数)
        mis_bound = self._greedy_independent_set(adjacency, n)
        
        print(f"[Rydberg-Blockade] 阻塞图: {len(pairs)} 对被阻塞, "
              f"MIS ≤ {mis_bound}")
        
        return {
            "blockade_radius_um": Rb,
            "blockade_pairs": pairs,
            "n_blocked": len(pairs),
            "adjacency": adjacency,
            "max_independent_set_bound": mis_bound,
        }

    def validate_li_exclusion(self, positions_um: np.ndarray,
                               spin_config: np.ndarray) -> Dict:
        """
        验证 Li⁺ 配置是否违反排斥约束。
        
        检查是否存在两个相邻占据的 Li⁺ 
        (spin=+1) 在阻塞半径内。
        
        Args:
            positions_um: 原子位置
            spin_config: 自旋构型 (+1=占据, -1=空位)
        """
        Rb = self.blockade_radius
        violations = []
        
        occupied = np.where(spin_config == 1)[0]
        
        for i_idx, i in enumerate(occupied):
            for j in occupied[i_idx + 1:]:
                R = np.linalg.norm(positions_um[i] - positions_um[j])
                if R < Rb:
                    violations.append({
                        "atoms": (int(i), int(j)),
                        "distance_um": float(R),
                        "blockade_radius_um": Rb,
                    })
        
        valid = len(violations) == 0
        print(f"[Rydberg-Blockade] Li⁺ 排斥验证: "
              f"{'✓ 通过' if valid else f'✗ {len(violations)} 个违规'}")
        
        return {
            "valid": valid,
            "n_violations": len(violations),
            "violations": violations,
            "n_occupied": len(occupied),
        }

    def _greedy_independent_set(self, adjacency: Dict, n: int) -> int:
        """贪心最大独立集"""
        remaining = set(range(n))
        independent = []
        
        while remaining:
            # 选择度数最小的节点
            min_degree = float("inf")
            best_node = None
            for node in remaining:
                degree = len([j for j in adjacency[node] if j in remaining])
                if degree < min_degree:
                    min_degree = degree
                    best_node = node
            
            independent.append(best_node)
            # 移除该节点及其邻居
            to_remove = {best_node} | set(adjacency[best_node])
            remaining -= to_remove
        
        return len(independent)
