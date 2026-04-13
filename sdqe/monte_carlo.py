"""
随机性背景模拟器 — Stochastic Environment
==========================================
采用 Metropolis Monte Carlo 模拟低温下电解质溶剂的无序排布。
计算环境电场对活性空间能级的扰动和随机势场项。
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    SDQE_CONFIG, TEMPERATURE_RANGE, SOLVENT_MOLECULES,
    BOLTZMANN_KB, ELECTRON_CHARGE
)


class SolventMolecule:
    """溶剂分子数据类"""
    
    def __init__(self, mol_type: str, position: np.ndarray, 
                 orientation: np.ndarray):
        self.mol_type = mol_type
        self.position = position.copy()
        self.orientation = orientation.copy()  # 偶极矩方向 (单位矢量)
        self.props = SOLVENT_MOLECULES[mol_type]
        self.dipole_moment = self.props["dipole_moment"]
    
    def get_dipole_vector(self) -> np.ndarray:
        """返回偶极矩矢量 (Debye)"""
        return self.dipole_moment * self.orientation
    
    def get_electric_field_at(self, point: np.ndarray) -> np.ndarray:
        """
        计算该偶极子在指定点产生的电场 (V/Å)
        
        E(r) = (1/4πε₀) [3(p·r̂)r̂ - p] / r³
        """
        r_vec = point - self.position
        r = np.linalg.norm(r_vec)
        
        if r < 1.0:  # 避免奇点
            return np.zeros(3)
        
        r_hat = r_vec / r
        p = self.get_dipole_vector()
        
        # 转换 Debye → eÅ (1 Debye = 0.20819 eÅ)
        p_eA = p * 0.20819
        
        # 电场 (eV/(eÅ)) 
        prefactor = 14.3996  # e/(4πε₀) in eV·Å/e
        E = prefactor * (3.0 * np.dot(p_eA, r_hat) * r_hat - p_eA) / (r ** 3)
        
        return E


class StochasticEnvironment:
    """
    低温电解质随机环境模拟器
    
    使用 Metropolis-Hastings Monte Carlo 对溶剂分子的
    位置和取向进行采样，生成统计力学配体分布。
    
    功能:
    - 初始化溶剂分子包围层
    - MC 采样低温平衡构型
    - 计算环境场对活性空间的扰动
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or SDQE_CONFIG
        self.molecules: List[SolventMolecule] = []
        self.mc_samples: List[List[SolventMolecule]] = []
        self.perturbation_potentials: List[np.ndarray] = []
        
    def initialize_solvent_shell(self, center: np.ndarray,
                                  inner_radius: float = 3.0,
                                  outer_radius: float = 15.0,
                                  n_molecules: int = 50,
                                  composition: Optional[Dict[str, float]] = None,
                                  seed: int = 42) -> List[SolventMolecule]:
        """
        在活性区域外围初始化溶剂分子壳层。
        
        Args:
            center: 壳层中心 (Å)
            inner_radius: 内径 (Å), 应大于活性空间半径
            outer_radius: 外径 (Å)
            n_molecules: 总分子数
            composition: 溶剂组成比例, 如 {"EC": 0.3, "DMC": 0.5, "EA": 0.2}
            seed: 随机种子
        """
        rng = np.random.RandomState(seed)
        
        if composition is None:
            composition = {"EC": 0.3, "DMC": 0.5, "EA": 0.2}
        
        self.molecules = []
        
        # 按比例分配溶剂分子
        mol_types = []
        for mol_type, fraction in composition.items():
            n = int(round(n_molecules * fraction))
            mol_types.extend([mol_type] * n)
        # 补齐（或截断）
        while len(mol_types) < n_molecules:
            mol_types.append(list(composition.keys())[0])
        mol_types = mol_types[:n_molecules]
        rng.shuffle(mol_types)
        
        for mol_type in mol_types:
            # 球壳内均匀采样
            while True:
                r = inner_radius + (outer_radius - inner_radius) * rng.random() ** (1/3)
                theta = np.arccos(2 * rng.random() - 1)
                phi = 2 * np.pi * rng.random()
                
                pos = center + r * np.array([
                    np.sin(theta) * np.cos(phi),
                    np.sin(theta) * np.sin(phi),
                    np.cos(theta),
                ])
                break
            
            # 随机取向
            orient = rng.randn(3)
            orient /= np.linalg.norm(orient)
            
            self.molecules.append(SolventMolecule(mol_type, pos, orient))
        
        print(f"[SDQE-MC] 溶剂壳层初始化: {n_molecules} 分子")
        self._print_composition()
        return self.molecules

    def run_metropolis_mc(self, temperature_K: float,
                          n_steps: int = None,
                          n_equilibration: int = None,
                          seed: int = 42) -> Dict:
        """
        运行 Metropolis Monte Carlo 模拟。
        
        在指定温度下采样溶剂分子平衡构型。
        每步尝试移动一个随机分子的位置或取向。
        
        Args:
            temperature_K: 温度 (K)
            n_steps: 总步数
            n_equilibration: 平衡步数
            seed: 随机种子
            
        Returns:
            {energies, acceptance_rate, sampled_configs}
        """
        rng = np.random.RandomState(seed)
        n_steps = n_steps or self.config["mc_num_samples"]
        n_equilibration = n_equilibration or self.config["mc_equilibration_steps"]
        
        beta = 1.0 / (BOLTZMANN_KB * temperature_K)
        
        # 当前能量
        current_energy = self._compute_total_energy()
        energies = []
        accepted = 0
        sampled_configs = []
        
        print(f"[SDQE-MC] 开始 MC 模拟: T={temperature_K:.1f}K "
              f"({temperature_K - 273.15:.1f}°C), 步数={n_steps}")
        
        for step in range(n_steps):
            # 随机选择一个分子
            mol_idx = rng.randint(len(self.molecules))
            mol = self.molecules[mol_idx]
            
            # 保存旧状态
            old_pos = mol.position.copy()
            old_orient = mol.orientation.copy()
            
            # 提议新状态 (位置 + 取向)
            if rng.random() < 0.5:
                # 移动位置
                displacement = rng.randn(3) * 0.5  # 0.5 Å 步长
                mol.position += displacement
            else:
                # 旋转取向
                delta_orient = rng.randn(3) * 0.3
                mol.orientation += delta_orient
                mol.orientation /= np.linalg.norm(mol.orientation)
            
            # 计算新能量
            new_energy = self._compute_total_energy()
            delta_E = new_energy - current_energy
            
            # Metropolis 准则
            if delta_E < 0 or rng.random() < np.exp(-beta * delta_E):
                current_energy = new_energy
                accepted += 1
            else:
                # 拒绝，恢复旧状态
                mol.position = old_pos
                mol.orientation = old_orient
            
            energies.append(current_energy)
            
            # 平衡后采样
            if step >= n_equilibration and step % 100 == 0:
                sampled_configs.append(self._snapshot())
        
        acceptance_rate = accepted / n_steps
        
        print(f"[SDQE-MC] MC 完成: 接受率={acceptance_rate:.3f}, "
              f"最终能量={current_energy:.4f} eV")
        
        self.mc_samples = sampled_configs
        
        return {
            "energies": np.array(energies),
            "acceptance_rate": acceptance_rate,
            "final_energy": current_energy,
            "n_samples": len(sampled_configs),
            "temperature_K": temperature_K,
        }

    def run_temperature_scan(self, seed: int = 42) -> List[Dict]:
        """
        在完整温度范围 (-40°C ~ -20°C) 上扫描 MC。
        """
        temps = np.linspace(
            TEMPERATURE_RANGE["min_K"],
            TEMPERATURE_RANGE["max_K"],
            TEMPERATURE_RANGE["steps"]
        )
        
        results = []
        for t in temps:
            res = self.run_metropolis_mc(t, seed=seed)
            results.append(res)
        
        return results

    def compute_perturbation_field(self, orbital_centers: np.ndarray) -> np.ndarray:
        """
        计算当前溶剂构型在各轨道中心产生的扰动势。
        
        Args:
            orbital_centers: 轨道中心坐标 (N_orb, 3)
            
        Returns:
            扰动势数组 (N_orb,), 单位 eV
        """
        n_orb = len(orbital_centers)
        V_perturbation = np.zeros(n_orb)
        
        for i in range(n_orb):
            point = orbital_centers[i]
            total_potential = 0.0
            
            for mol in self.molecules:
                # 偶极场贡献
                r_vec = point - mol.position
                r = np.linalg.norm(r_vec)
                
                if r < 1.0:
                    continue
                
                # 偶极-电荷相互作用势
                p = mol.get_dipole_vector() * 0.20819  # Debye → eÅ
                potential = -14.3996 * np.dot(p, r_vec) / (r ** 3)
                total_potential += potential
            
            V_perturbation[i] = total_potential
        
        return V_perturbation

    def compute_ensemble_perturbation(self, orbital_centers: np.ndarray) -> Dict:
        """
        对所有 MC 采样构型计算扰动势的系综平均。
        
        Returns:
            {mean: 平均扰动, std: 标准差, all_perturbations: 全部数据}
        """
        all_V = []
        
        # 临时保存当前状态
        current_mols = self.molecules
        
        for config in self.mc_samples:
            self.molecules = config
            V = self.compute_perturbation_field(orbital_centers)
            all_V.append(V)
        
        # 恢复当前状态
        self.molecules = current_mols
        
        all_V = np.array(all_V)
        
        result = {
            "mean": np.mean(all_V, axis=0),
            "std": np.std(all_V, axis=0),
            "all_perturbations": all_V,
            "n_samples": len(all_V),
        }
        
        print(f"[SDQE-MC] 系综扰动计算: {len(all_V)} 构型")
        print(f"  平均扰动: [{result['mean'].min():.4f}, {result['mean'].max():.4f}] eV")
        print(f"  标准差: [{result['std'].min():.4f}, {result['std'].max():.4f}] eV")
        
        return result

    def _compute_total_energy(self) -> float:
        """计算当前构型的总势能 (Lennard-Jones + 偶极-偶极)"""
        energy = 0.0
        n = len(self.molecules)
        
        for i in range(n):
            for j in range(i + 1, n):
                mol_i = self.molecules[i]
                mol_j = self.molecules[j]
                
                r_vec = mol_j.position - mol_i.position
                r = np.linalg.norm(r_vec)
                
                if r < 0.5:
                    energy += 100.0  # 硬核排斥
                    continue
                
                # Lennard-Jones (σ=3.5Å, ε=0.01 eV)
                sigma = 3.5
                epsilon = 0.01
                sr6 = (sigma / r) ** 6
                energy += 4 * epsilon * (sr6 ** 2 - sr6)
                
                # 偶极-偶极相互作用
                p_i = mol_i.get_dipole_vector() * 0.20819
                p_j = mol_j.get_dipole_vector() * 0.20819
                r_hat = r_vec / r
                
                dip_energy = 14.3996 * (
                    np.dot(p_i, p_j) / r**3 
                    - 3 * np.dot(p_i, r_hat) * np.dot(p_j, r_hat) / r**3
                )
                energy += dip_energy
        
        return energy

    def _snapshot(self) -> List[SolventMolecule]:
        """创建当前分子构型的快照"""
        return [
            SolventMolecule(m.mol_type, m.position.copy(), m.orientation.copy())
            for m in self.molecules
        ]

    def _print_composition(self):
        """输出溶剂组成"""
        from collections import Counter
        comp = Counter(m.mol_type for m in self.molecules)
        comp_str = ", ".join(f"{k}: {v}" for k, v in sorted(comp.items()))
        print(f"  溶剂组成: {comp_str}")
