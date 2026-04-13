"""
光镊阵列布局配置 — Trap Array Configuration
=============================================
根据 LFP 一维通道结构配置 1D/2D 原子阵列排布。
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import RYDBERG_CONFIG


class TrapArrayConfig:
    """
    光镊阵列配置管理器
    
    将 SDQE 输出的 Ising 模型空间结构映射到
    中性原子量子计算机的物理光镊阵列。
    
    支持模式:
    - 1D 链式: 适配 LFP b轴一维 Li⁺ 通道
    - 2D 方格: 覆盖 a-c 平面的 Li 网络
    - 自定义: 直接使用晶体坐标映射
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or RYDBERG_CONFIG
        self.trap_spacing = self.config["trap_spacing_um"]
        self.max_atoms = self.config["max_atoms"]
        
        self.positions_um: Optional[np.ndarray] = None
        self.n_atoms: int = 0
        self.layout_type: str = "unknown"
        self.connectivity_graph: Dict[int, List[int]] = {}

    def configure_1d_chain(self, n_atoms: int, 
                            spacing: Optional[float] = None) -> np.ndarray:
        """
        配置一维链式阵列（映射 LFP b轴通道）。
        
        Args:
            n_atoms: 原子数
            spacing: 原子间距 (μm)
        """
        spacing = spacing or self.trap_spacing
        n_atoms = min(n_atoms, self.max_atoms)
        
        positions = np.zeros((n_atoms, 2))
        for i in range(n_atoms):
            positions[i] = [i * spacing, 0.0]
        
        self.positions_um = positions
        self.n_atoms = n_atoms
        self.layout_type = "1d_chain"
        
        # 构建连通性 (最近邻)
        self.connectivity_graph = {}
        for i in range(n_atoms):
            neighbors = []
            if i > 0:
                neighbors.append(i - 1)
            if i < n_atoms - 1:
                neighbors.append(i + 1)
            self.connectivity_graph[i] = neighbors
        
        print(f"[Rydberg-Trap] 1D 链式阵列: {n_atoms} 原子, 间距 {spacing:.1f} μm")
        return positions

    def configure_2d_grid(self, nx: int, ny: int,
                           spacing: Optional[float] = None) -> np.ndarray:
        """
        配置二维方格阵列。
        
        Args:
            nx, ny: 行列数
            spacing: 格点间距 (μm)
        """
        spacing = spacing or self.trap_spacing
        n_atoms = min(nx * ny, self.max_atoms)
        
        positions = []
        atom_idx = 0
        for ix in range(nx):
            for iy in range(ny):
                if atom_idx >= n_atoms:
                    break
                positions.append([ix * spacing, iy * spacing])
                atom_idx += 1
        
        self.positions_um = np.array(positions)
        self.n_atoms = len(positions)
        self.layout_type = f"2d_grid_{nx}x{ny}"
        
        # 4-连通性
        self.connectivity_graph = {}
        for idx in range(self.n_atoms):
            ix, iy = idx // ny, idx % ny
            neighbors = []
            for dix, diy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nix, niy = ix + dix, iy + diy
                if 0 <= nix < nx and 0 <= niy < ny:
                    nidx = nix * ny + niy
                    if nidx < self.n_atoms:
                        neighbors.append(nidx)
            self.connectivity_graph[idx] = neighbors
        
        print(f"[Rydberg-Trap] 2D 方格阵列: {nx}×{ny} = {self.n_atoms} 原子")
        return self.positions_um

    def configure_from_crystal(self, crystal_positions_A: np.ndarray,
                                scale_factor: float = None) -> np.ndarray:
        """
        从晶体坐标映射到光镊阵列。
        
        将 LFP 中的 Li 位坐标 (Å) 按比例缩放到
        光镊阵列间距 (μm)。
        
        Args:
            crystal_positions_A: 晶体坐标 (N, 3)，单位 Å
            scale_factor: 缩放系数 Å→μm, 默认自动计算
        """
        n = min(len(crystal_positions_A), self.max_atoms)
        coords = crystal_positions_A[:n]
        
        # 投影到 2D（取 a-c 平面或 b-c 平面）
        # 优先使用方差最大的两个方向
        variances = np.var(coords, axis=0)
        top2 = np.argsort(variances)[-2:]
        proj_coords = coords[:, top2]
        
        # 缩放
        if scale_factor is None:
            # 自动：使平均最近邻距离 = trap_spacing
            dists = []
            for i in range(min(n, 50)):
                for j in range(i + 1, min(n, 50)):
                    d = np.linalg.norm(proj_coords[i] - proj_coords[j])
                    if d > 0.1:
                        dists.append(d)
            if dists:
                avg_nn_dist = np.min(dists)  # 最近邻距离
                scale_factor = self.trap_spacing / avg_nn_dist
            else:
                scale_factor = 1.0
        
        scaled = proj_coords * scale_factor
        
        # 解决 2D 投影后的坐标重叠问题:
        # 当多个 Li 位点仅在第三轴上有差异时，投影后会重合。
        # 使用原始第三轴坐标添加微扰偏移，保持拓扑区分。
        third_axis = np.setdiff1d(np.arange(3), top2)[0]
        third_vals = coords[:, third_axis]
        
        min_sep = self.trap_spacing * 0.4  # 最小允许间距
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(scaled[i] - scaled[j])
                if d < min_sep:
                    # 基于第三轴差异添加正交偏移
                    delta_third = third_vals[i] - third_vals[j]
                    offset_dir = np.array([1.0, -1.0]) / np.sqrt(2)
                    offset_mag = min_sep + abs(delta_third) * scale_factor * 0.5
                    scaled[j] += offset_dir * offset_mag
        
        self.positions_um = scaled
        self.n_atoms = n
        self.layout_type = "crystal_mapped"
        
        # 基于 Rydberg 阻塞半径构建连通性
        Rb = self.config["blockade_radius_um"]
        self.connectivity_graph = {}
        for i in range(n):
            neighbors = []
            for j in range(n):
                if i != j:
                    d = np.linalg.norm(self.positions_um[i] - self.positions_um[j])
                    if d < Rb:
                        neighbors.append(j)
            self.connectivity_graph[i] = neighbors
        
        print(f"[Rydberg-Trap] 晶体映射阵列: {n} 原子, 缩放 {scale_factor:.4f}")
        return self.positions_um

    def get_distance_matrix(self) -> np.ndarray:
        """计算原子间距矩阵 (μm)"""
        n = self.n_atoms
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(self.positions_um[i] - self.positions_um[j])
                D[i, j] = d
                D[j, i] = d
        return D

    def validate_layout(self) -> Dict:
        """验证阵列布局的物理可行性"""
        D = self.get_distance_matrix()
        Rb = self.config["blockade_radius_um"]
        min_spacing = self.trap_spacing * 0.5
        
        # 检查最小间距
        np.fill_diagonal(D, np.inf)
        min_dist = D.min()
        
        # 检查 Rydberg 阻塞覆盖
        blockade_pairs = np.sum(D < Rb) // 2
        
        # 连通性分析
        avg_connectivity = np.mean([len(v) for v in self.connectivity_graph.values()])
        
        report = {
            "valid": min_dist >= min_spacing,
            "n_atoms": self.n_atoms,
            "layout_type": self.layout_type,
            "min_distance_um": float(min_dist),
            "blockade_radius_um": Rb,
            "blockade_pairs": int(blockade_pairs),
            "avg_connectivity": float(avg_connectivity),
            "within_max_atoms": self.n_atoms <= self.max_atoms,
        }
        
        status = "✓ 通过" if report["valid"] else "✗ 失败"
        print(f"[Rydberg-Trap] 布局验证 {status}: "
              f"最小距离 {min_dist:.2f} μm, "
              f"阻塞对 {blockade_pairs}")
        
        return report

    def to_dict(self) -> Dict:
        """序列化"""
        return {
            "layout_type": self.layout_type,
            "n_atoms": self.n_atoms,
            "positions_um": self.positions_um.tolist() if self.positions_um is not None else [],
            "trap_spacing_um": self.trap_spacing,
            "connectivity": self.connectivity_graph,
        }
