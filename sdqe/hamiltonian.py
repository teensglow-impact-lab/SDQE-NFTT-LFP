"""
哈密顿量构建器 — Hamiltonian Builder (v2: 深度耦合版)
======================================================
整合 SDQE 各子模块输出，构建完整的量子哈密顿量。

物理映射（对齐 SDQE-NFTT 技术规范）：
  H = -Σ_{i,j} J_{ij} σ_i^z σ_j^z - Σ_i h_i σ_i^x
  
  - J_{ij} σ^z σ^z: Li⁺ 与 Fe_Li 缺陷的静电相互作用
                     → 通过 Rydberg van der Waals (C₆/R⁶) 实现
  - h_i σ^x:        横场项，模拟低温量子穿隧效应
                     → 通过 Rydberg 拉比频率 Ω(t) 实现

输出格式兼容 Rydberg 硬件接口。
"""

import numpy as np
from typing import Dict, Optional, Tuple, List
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import BOLTZMANN_KB, HARTREE_TO_EV


class HamiltonianBuilder:
    """
    SDQE 哈密顿量构建器 (v2)
    
    精确对应中性原子硬件的三部分哈密顿量：
    
    H_Rydberg = (Ω/2) Σ_i σ_i^x  - Δ Σ_i n_i  + Σ_{i<j} V_ij n_i n_j
                ├──────────────┤   ├──────────┤   ├───────────────────┤
                横场 (穿隧)        局域势 (化学势)  相互作用 (静电排斥)
                ↕                  ↕                ↕
                h_i σ_i^x          μ_i              J_ij σ_i^z σ_j^z
                
    物理映射:
    - J_ij → C₆/R_ij⁶  (Rydberg vdW 相互作用 ↔ Li⁺-Li⁺ 库仑排斥)
    - h_i  → Ω_i        (拉比频率 ↔ 量子穿隧/零点涨落)
    - Δ_i  → μ_i        (失谐 ↔ Li 位点化学势)
    """

    def __init__(self):
        self.ising_params: Optional[Dict] = None
        self.active_space: Optional[Dict] = None
        self.perturbation: Optional[Dict] = None
        self.singularities: List[int] = []  # 记录由 NFTT 识别的量子奇点
        self.gnome_stability: float = 0.0  # GNoME Energy above hull (eV/atom)
        self.full_hamiltonian: Optional[Dict] = None

    def set_gnome_stability(self, e_hull: float):
        """设置 GNoME 热力学稳定性评分 (Energy above hull)"""
        self.gnome_stability = e_hull
        print(f"[SDQE-Hamiltonian] 接收 GNoME 评分: Ehull = {e_hull:.4f} eV/atom")

    def set_ising_parameters(self, ising_data: Dict):
        """设置 Ising 模型参数 (来自 IsingMapper)"""
        self.ising_params = ising_data
        print(f"[SDQE-Hamiltonian] 接收 Ising 参数: {ising_data['n_spins']} 自旋")

    def set_active_space(self, active_space_data: Dict):
        """设置活性空间数据 (来自 ActiveSpaceExtractor)"""
        self.active_space = active_space_data
        print(f"[SDQE-Hamiltonian] 接收活性空间: {active_space_data['n_orbitals']} 轨道")

    def set_perturbation(self, perturbation_data: Dict):
        """设置环境扰动数据 (来自 StochasticEnvironment MC采样)"""
        self.perturbation = perturbation_data
        print(f"[SDQE-Hamiltonian] 接收环境扰动: {perturbation_data['n_samples']} 采样")

    def set_singularities(self, singularities: List[int]):
        """设置量子奇点位点列表 (由 NFTT 纹理切分识别)"""
        self.singularities = singularities
        print(f"[SDQE-Hamiltonian] 接收量子奇点: {len(singularities)} 个核心位点")

    def build_rydberg_hamiltonian(self, 
                                   transverse_field: float = 0.0,
                                   temperature_K: float = 243.15
                                   ) -> Dict:
        """
        构建 Rydberg 兼容哈密顿量（深度耦合版）。
        
        完整映射链:
        SDQE Ising → Rydberg 原子参数 → 硬件脉冲
        
        1. J_ij (eV)  → V_ij = C₆/R⁶ (MHz)    [纵向耦合]
        2. h_i (eV)   → Ω_i (MHz)               [横场/穿隧]  
        3. μ_i (eV)   → Δ_i (MHz)               [纵向场/化学势]
        
        Args:
            transverse_field: 全局横场 Γ (eV), 若为0则从温度自动计算
            temperature_K: 温度 K, 用于计算穿隧强度
        """
        if self.ising_params is None:
            raise ValueError("请先设置 Ising 参数")
        
        J = self.ising_params["J_matrix"]
        h = self.ising_params["h_field"]  # 化学势 → 纵向场 → Δ
        positions = self.ising_params["positions"]
        n = self.ising_params["n_spins"]
        
        eV_to_MHz = 1.0 / 4.1357e-9
        C6_coefficient = 862690.0  # C₆ for Rb87 |70S> (MHz·μm⁶)
        
        # ============================================================
        # 1. J_ij → Rydberg vdW 相互作用 (纵向 σ^z σ^z)
        # ============================================================
        rydberg_interactions = np.zeros((n, n))
        atom_separations_um = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i + 1, n):
                if abs(J[i, j]) > 1e-10:
                    J_MHz = abs(J[i, j]) * eV_to_MHz
                    R_um = (C6_coefficient / J_MHz) ** (1/6) if J_MHz > 0 else 100.0
                    
                    atom_separations_um[i, j] = R_um
                    atom_separations_um[j, i] = R_um
                    rydberg_interactions[i, j] = J_MHz
                    rydberg_interactions[j, i] = J_MHz
        
        # ============================================================
        # 2. h_i → 横场 Ω_i (σ^x 项: 量子穿隧效应)
        # ============================================================
        # 横场强度来源:
        # a) 全局横场 Γ (控制量子涨落强度)
        # b) 温度依赖: 低温下穿隧增强 (WKB 近似)
        # c) 环境扰动修正
        
        if transverse_field > 0:
            omega_global = transverse_field * eV_to_MHz
        else:
            # 自动估算: 横场 ≈ k_B T (热涨落 ↔ 量子涨落对应)
            # 低温下 k_BT ~ 0.02 eV, 对应弱横场
            omega_global = BOLTZMANN_KB * temperature_K * eV_to_MHz
        
        # 位点依赖的横场 (缺陷位点穿隧增强)
        transverse_fields_MHz = np.ones(n) * omega_global
        if self.perturbation is not None and len(self.perturbation["mean"]) >= n:
            # 环境扰动增强穿隧: |V_pert| 越大, 势垒越低, Ω 越大
            pert = np.abs(self.perturbation["mean"][:n])
            if pert.max() > 0:
                transverse_fields_MHz *= (1.0 + pert / pert.max() * 0.5)
        
        # ============================================================
        # 3. μ_i → 失谐 Δ_i (σ^z 项: 化学势/能级偏移)
        # ============================================================
        detunings_MHz = h * eV_to_MHz
        
        # ============================================================
        # 4. 异构矩阵动态适配 (NFTT 与 SDQE 的“量体裁衣”)
        # ============================================================
        matrix_adaptation = self.adapt_heterogeneous_matrix(n)
        
        # 应用稀疏度掩码
        if matrix_adaptation["sparsity"] > 0.5:
            mask = np.random.random((n, n)) > matrix_adaptation["sparsity"]
            # 奇点位点强制保留致密性（1%核心）
            for s in self.singularities:
                mask[s, :] = True
                mask[:, s] = True
            rydberg_interactions *= mask
        
        # ============================================================
        # 5. 脱溶剂化自由能 ΔG_desolv 估算
        # ============================================================
        delta_G_desolv = self._compute_desolvation_energy(temperature_K)
        
        self.full_hamiltonian = {
            "type": "rydberg_ising",
            "n_qubits": n,
            "positions_crystal_A": positions,
            # Ising 原始参数
            "J_matrix_eV": J,
            "h_field_eV": h,
            # Rydberg 硬件参数
            "rydberg_interactions_MHz": rydberg_interactions,   # V_ij = C₆/R⁶
            "atom_separations_um": atom_separations_um,
            "detunings_MHz": detunings_MHz,                    # Δ_i (纵向)
            "transverse_fields_MHz": transverse_fields_MHz,    # Ω_i (横向)
            "global_omega_MHz": float(np.mean(transverse_fields_MHz)),
            "C6_coefficient": C6_coefficient,
            # 物理量
            "transverse_field_eV": transverse_field,
            "temperature_K": temperature_K,
            "delta_G_desolv_eV": delta_G_desolv,
            "has_perturbation": self.perturbation is not None,
        }
        
        print(f"\n[SDQE-Hamiltonian] Rydberg 哈密顿量构建完成:")
        print(f"  量子比特数: {n}")
        print(f"  非零耦合: {np.count_nonzero(rydberg_interactions) // 2} 对")
        print(f"  横场 Ω(σ^x): [{transverse_fields_MHz.min():.2f}, "
              f"{transverse_fields_MHz.max():.2f}] MHz  (穿隧)")
        print(f"  纵场 Δ(σ^z): [{detunings_MHz.min():.2f}, "
              f"{detunings_MHz.max():.2f}] MHz  (化学势)")
        print(f"  ΔG_desolv: {delta_G_desolv:.4f} eV")
        
        if self.perturbation is not None:
            mean_pert = np.mean(np.abs(self.perturbation["mean"]))
            print(f"  MC 环境扰动: {mean_pert:.6f} eV")
        
        return self.full_hamiltonian

    def _compute_desolvation_energy(self, temperature_K: float) -> float:
        """
        估算脱溶剂化自由能 ΔG_desolv。
        
        ΔG_desolv = ΔH_desolv - T·ΔS_desolv
        
        低温下熵项变小 → ΔG 升高 → 脱溶剂化更困难
        这是 LFP 低温性能衰减的主要原因。
        """
        # 典型 Li⁺ 脱溶剂化焓 (EC/DMC 混合溶剂)
        delta_H = 0.45  # eV (实验值 ~42 kJ/mol)
        
        # 脱溶剂化熵 (溶剂分子释放自由度)
        delta_S = 0.0008  # eV/K
        
        delta_G = delta_H - temperature_K * delta_S
        
        # GNoME 稳定性修正: 不稳定结构 (High Ehull) 会增加有效的反应能垒
        # 物理逻辑: 结构不稳定性导致界面电荷分布不均，增加脱溶剂化时的静电阻力
        if self.gnome_stability > 0:
            stability_penalty = self.gnome_stability * 2.5 # 放大因子
            delta_G += stability_penalty
        
        # 环境扰动修正
        if self.perturbation is not None and self.perturbation["n_samples"] > 0:
            # MC 采样的无序性降低有效能垒
            disorder_effect = np.std(self.perturbation["mean"]) * 0.5
            delta_G -= disorder_effect
        
        return max(delta_G, 0.01)  # 保证物理合理

    def adapt_heterogeneous_matrix(self, n_atoms: int) -> Dict:
        """
        SDQE 核心算法：异构矩阵动态适配
        
        策略：根据体系规模与纠缠特征调整计算矩阵。
        1. 角蛋白/长链分子体系 (n > 1000): 赋予 0.92 高稀疏度。
        2. LFP/香料分子 (n ~ 45): 赋予致密矩阵 (0.0 稀疏度) 以维持反应精度。
        """
        if n_atoms > 1000:
            sparsity = 0.92
            weight_mask = "sparse_tensor"
        elif n_atoms > 50:
            sparsity = 0.4
            weight_mask = "adaptive_grid"
        else:
            sparsity = 0.0  # 致密矩阵
            weight_mask = "dense_matrix"
            
        print(f"[SDQE-Adaptation] 矩阵适配完成: 维度 {n_atoms}, 稀疏度 {sparsity}, 适配模式 {weight_mask}")
        return {"sparsity": sparsity, "weight_mask": weight_mask}

    def get_qubo_matrix(self) -> np.ndarray:
        """
        转换为 QUBO (Quadratic Unconstrained Binary Optimization) 矩阵。
        
        将 Ising σ∈{-1,+1} 转换为 QUBO x∈{0,1}:
        σ_i = 2x_i - 1
        
        Q_ij = 4·J_ij
        Q_ii = -2·h_i - 2·Σ_j J_ij
        """
        if self.ising_params is None:
            raise ValueError("请先设置 Ising 参数")
        
        n = self.ising_params["n_spins"]
        J = self.ising_params["J_matrix"]
        h = self.ising_params["h_field"]
        
        Q = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i + 1, n):
                Q[i, j] = 4 * J[i, j]
                Q[j, i] = Q[i, j]
        
        for i in range(n):
            Q[i, i] = -2 * h[i] - 2 * np.sum(J[i, :])
        
        return Q

    def estimate_spectral_gap(self) -> float:
        """
        估算哈密顿量的谱间隙（用于判断绝热演化所需时间）。
        
        绝热定理: T_adiabatic >> ℏ / Δ²
        谱间隙决定了绝热扫频的最小速度。
        """
        if self.ising_params is None:
            return 0.0
        
        J = self.ising_params["J_matrix"]
        h = self.ising_params["h_field"]
        
        nonzero_J = np.abs(J[J != 0])
        nonzero_h = np.abs(h[h != 0])
        
        min_J = nonzero_J.min() if len(nonzero_J) > 0 else float("inf")
        min_h = nonzero_h.min() if len(nonzero_h) > 0 else float("inf")
        
        gap_estimate = min(min_J, min_h)
        print(f"[SDQE-Hamiltonian] 谱间隙估计: {gap_estimate:.6f} eV")
        return gap_estimate

    def compute_adiabatic_time(self) -> float:
        """
        估算满足绝热条件的最小演化时间。
        
        T_min = ε_max / Δ_min²
        其中 ε_max 是哈密顿量变化速率, Δ_min 是最小谱间隙
        """
        gap = self.estimate_spectral_gap()
        if gap < 1e-10:
            return float("inf")
        
        # ε_max ≈ max(J) (参数变化范围)
        J = self.ising_params["J_matrix"]
        epsilon_max = np.abs(J).max()
        
        # T_min (eV·s / eV²) → 需要换算
        from config import HBAR
        T_min_s = HBAR * epsilon_max / (gap ** 2)
        T_min_us = T_min_s * 1e6
        
        return T_min_us

    def summary(self) -> Dict:
        """返回哈密顿量的摘要统计"""
        if self.full_hamiltonian is None:
            return {"status": "not_built"}
        
        H = self.full_hamiltonian
        return {
            "n_qubits": H["n_qubits"],
            "type": H["type"],
            "J_max_eV": float(np.abs(H["J_matrix_eV"]).max()),
            "J_mean_eV": float(np.abs(
                H["J_matrix_eV"][H["J_matrix_eV"] != 0]).mean()
            ) if np.any(H["J_matrix_eV"] != 0) else 0.0,
            "h_range_eV": [float(H["h_field_eV"].min()), 
                          float(H["h_field_eV"].max())],
            "omega_MHz": H["global_omega_MHz"],
            "delta_G_desolv_eV": H["delta_G_desolv_eV"],
            "spectral_gap_eV": self.estimate_spectral_gap(),
            "has_perturbation": H["has_perturbation"],
        }
