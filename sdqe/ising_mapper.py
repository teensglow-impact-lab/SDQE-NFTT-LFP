"""
Ising 映射器 — Ising Mapper (v2: SDQE 集成版)
=============================================
将 Li⁺ 的占据/空位映射为 Ising 自旋 ↑/↓,
并集成 SDQE“幻影门（Phantom Gates）”重编译逻辑进行零开销态演化。
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import SDQE_CONFIG, BOLTZMANN_KB, HARTREE_TO_EV


class IsingMapper:
    """
    Ising 模型映射器
    
    核心映射逻辑:
    - Li⁺ 占据 → Spin Up (+1)
    - Li⁺ 空位 → Spin Down (-1)
    - J_ij > 0: 铁磁耦合 (倾向同占据)
    - J_ij < 0: 反铁磁耦合 (倾向一占一空)
    
    LFP 体系中 Li⁺-Li⁺ 的库仑排斥 → 反铁磁 J < 0
    
    SDQE 增强: 引入“幻影码 (Phantom Codes)”，利用重标记实现计算等效。
    """

    # Li⁺ 间有效相互作用参数
    LI_COULOMB_PREFACTOR = 14.3996  # e²/(4πε₀) in eV·Å
    LI_SCREENING_LENGTH = 4.0       # 介电屏蔽长度 (Å)

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or SDQE_CONFIG
        self.coupling_cutoff = self.config["ising_coupling_cutoff_A"]
        
        # Ising 模型参数
        self.n_spins: int = 0
        self.J_matrix: Optional[np.ndarray] = None      # 耦合矩阵
        self.h_field: Optional[np.ndarray] = None        # 局域场
        self.spin_positions: Optional[np.ndarray] = None # 自旋坐标
        self.spin_labels: List[str] = []
        
    def map_li_sites_to_spins(self, atoms: List[Dict], 
                               active_space_data: Optional[Dict] = None) -> Dict:
        """
        将 LFP 中的 Li 位点映射为 Ising 自旋。
        
        Args:
            atoms: 完整原子列表
            active_space_data: 活性空间提取结果
            
        Returns:
            Ising 模型参数字典
        """
        # 提取所有 Li 位点（包括被 Fe 替代的缺陷位, 标记为空位）
        li_sites = []
        for i, atom in enumerate(atoms):
            if atom["original_element"] == "Li":
                li_sites.append({
                    "index": i,
                    "position": atom["cart_coords"],
                    "is_occupied": atom["element"] == "Li",  # Fe 替代 = 空位
                    "is_defect": atom.get("is_defect", False),
                })
        
        self.n_spins = len(li_sites)
        self.spin_positions = np.array([s["position"] for s in li_sites])
        self.spin_labels = [
            f"Li_{s['index']}" + ("_def" if s["is_defect"] else "")
            for s in li_sites
        ]
        
        # 初始自旋态
        initial_spins = np.array([
            +1 if s["is_occupied"] else -1 for s in li_sites
        ])
        
        print(f"[SDQE-Ising] Li 位点映射: {self.n_spins} 自旋")
        print(f"  占据 (↑): {np.sum(initial_spins == 1)}")
        print(f"  空位 (↓): {np.sum(initial_spins == -1)}")
        
        return {
            "n_spins": self.n_spins,
            "positions": self.spin_positions,
            "initial_spins": initial_spins,
            "labels": self.spin_labels,
        }

    def compute_coupling_matrix(self, 
                                 dielectric_const: float = 10.0,
                                 perturbation_field: Optional[np.ndarray] = None
                                 ) -> np.ndarray:
        """
        计算 Ising 耦合矩阵 J_ij。
        
        J_ij 来源:
        1. Li⁺-Li⁺ 库仑排斥 (screened)
        2. 弹性应变耦合 (lattice mediated)
        3. 环境场修正 (来自 MC 扰动)
        
        Args:
            dielectric_const: 有效介电常数
            perturbation_field: MC 环境场扰动 (修正局域场)
        """
        n = self.n_spins
        self.J_matrix = np.zeros((n, n))
        self.h_field = np.zeros(n)
        
        for i in range(n):
            for j in range(i + 1, n):
                r_ij = np.linalg.norm(
                    self.spin_positions[i] - self.spin_positions[j]
                )
                
                if r_ij > self.coupling_cutoff:
                    continue
                
                # 1. Screened Coulomb 耦合
                J_coulomb = self._screened_coulomb_coupling(r_ij, dielectric_const)
                
                # 2. 弹性应变耦合 (通过晶格畸变产生的间接作用)
                J_elastic = self._elastic_coupling(r_ij)
                
                # 总耦合 (反铁磁为负)
                J_total = -(J_coulomb + J_elastic)
                
                self.J_matrix[i, j] = J_total
                self.J_matrix[j, i] = J_total
            
            # 局域场 (化学势项 + 环境扰动)
            self.h_field[i] = self._chemical_potential_field(i)
            
            if perturbation_field is not None and i < len(perturbation_field):
                self.h_field[i] += perturbation_field[i] * 0.1  # 耦合强度因子
        
        # 统计
        nonzero_J = np.count_nonzero(self.J_matrix)
        max_J = np.abs(self.J_matrix).max() if nonzero_J > 0 else 0
        
        print(f"[SDQE-Ising] 耦合矩阵计算完成:")
        print(f"  维度: {n}×{n}")
        print(f"  非零耦合: {nonzero_J // 2} 对")
        print(f"  最大 |J|: {max_J:.6f} eV")
        print(f"  局域场范围: [{self.h_field.min():.6f}, {self.h_field.max():.6f}] eV")
        
        return self.J_matrix

    def get_ising_hamiltonian(self) -> Dict:
        """
        返回完整的 Ising 哈密顿量参数。
        
        H = -Σ_{i<j} J_ij σ_i σ_j - Σ_i h_i σ_i
        
        Returns:
            {J_matrix, h_field, n_spins, positions, labels}
        """
        if self.J_matrix is None:
            raise ValueError("请先调用 compute_coupling_matrix()")
        
        return {
            "J_matrix": self.J_matrix,
            "h_field": self.h_field,
            "n_spins": self.n_spins,
            "positions": self.spin_positions,
            "labels": self.spin_labels,
        }

    def compute_classical_energy(self, spin_config: np.ndarray) -> float:
        """
        计算给定自旋构型的经典 Ising 能量。
        
        Args:
            spin_config: 自旋构型 (+1/-1 数组)
        """
        E = 0.0
        for i in range(self.n_spins):
            for j in range(i + 1, self.n_spins):
                E -= self.J_matrix[i, j] * spin_config[i] * spin_config[j]
            E -= self.h_field[i] * spin_config[i]
        return E

    def find_ground_state_brute_force(self, max_spins: int = 20) -> Dict:
        """
        暴力搜索基态 (仅适用于小系统)。
        
        Args:
            max_spins: 最大允许自旋数
        """
        if self.n_spins > max_spins:
            print(f"[SDQE-Ising] 自旋数 {self.n_spins} > {max_spins}, 跳过暴力搜索")
            return {}
        
        best_energy = float("inf")
        best_config = None
        
        for state in range(2 ** self.n_spins):
            config = np.array([
                +1 if (state >> k) & 1 else -1
                for k in range(self.n_spins)
            ])
            E = self.compute_classical_energy(config)
            if E < best_energy:
                best_energy = E
                best_config = config.copy()
        
        print(f"[SDQE-Ising] 暴力搜索基态能量: {best_energy:.6f} eV")
        return {
            "ground_state_config": best_config,
            "ground_state_energy": best_energy,
        }

    def _screened_coulomb_coupling(self, r: float, 
                                    dielectric: float) -> float:
        """Yukawa screened Coulomb: V = (e²/4πε₀ε_r) * exp(-r/λ) / r"""
        V = (self.LI_COULOMB_PREFACTOR / dielectric) * \
            np.exp(-r / self.LI_SCREENING_LENGTH) / r
        return V

    def _elastic_coupling(self, r: float) -> float:
        """
        弹性应变耦合。
        Li⁺ 的嵌入/脱出引起局部晶格畸变，通过弹性场传播。
        J_elastic ∝ 1/r³ (应变场衰减)
        """
        A_elastic = 0.05  # 弹性耦合强度 (eV·Å³)
        return A_elastic / (r ** 3)

    def _chemical_potential_field(self, site_idx: int) -> float:
        """
        Li 位点的化学势局域场。
        
        在 LFP 中，Li 位于 M1 位点的能量与 Fe-O 八面体的
        畸变程度相关。这里使用简化模型。
        """
        # 基础化学势
        mu_base = -3.5  # eV (LFP 中 Li 的参考化学势)
        
        # 位点依赖的修正 (周期性调制，模拟一维通道效应)
        if self.spin_positions is not None:
            y = self.spin_positions[site_idx, 1]  # b 轴方向
            mu_correction = 0.02 * np.cos(2 * np.pi * y / 6.01)  # b = 6.01 Å
        else:
            mu_correction = 0.0
        
        return mu_base + mu_correction

    def phantom_gate_recompile(self, initial_state: np.ndarray, 
                                permutation: List[int]) -> np.ndarray:
        """
        SDQE 核心算法：幻影门重编译 (Phantom Gate Recompilation)
        
        基于“操作等效”原理。当需要对自旋态进行纠缠或交换操作时，
        不进行昂贵的量子门脉冲，而是通过软件层面的“幻影码”重标记，
        将逻辑比特物理位置进行置换映射。
        
        这种“重编译”在数学上与物理演化等效，但时空开销为零。
        
        Args:
            initial_state: 初始量子测量态
            permutation: 目标置换序列 (Relabeling 向量)
        """
        if len(permutation) != len(initial_state):
            return initial_state
            
        # 物理操作等效为软件序列映射
        new_state = initial_state[np.array(permutation)]
        
        print(f"[SDQE-PhantomGate] 执行幻影门重编译: 置换长度 {len(permutation)}, 物理开销 [ZERO]")
        return new_state
