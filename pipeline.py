"""
SDQE-NFTT LFP 端到端集成流水线
================================
从物理建模到硬件执行的完整闭环路径。
"""

import numpy as np
import json
import time
from typing import Dict, Optional


# SDQE 模块
from sdqe.lattice import LFPLattice
from sdqe.active_space import ActiveSpaceExtractor
from sdqe.monte_carlo import StochasticEnvironment
from sdqe.ising_mapper import IsingMapper
from sdqe.hamiltonian import HamiltonianBuilder

# Rydberg 模块
from rydberg.trap_array import TrapArrayConfig
from rydberg.blockade import RydbergBlockade
from rydberg.pulse_sequence import PulseSequenceDesigner
from rydberg.simulator import RydbergSimulator
from rydberg.hqe import HQEEngine

# NFTT 模块
from nftt.tensor_train import TensorTrainDecomposer
from nftt.neural_freq import NeuralFrequencyAnalyzer
from nftt.feedback import ClosedLoopFeedback

from config import RYDBERG_CONFIG


class SDQENFTTPipeline:
    """
    SDQE-NFTT 端到端流水线
    
    完整执行路径:
    ┌─────────────────────────────────────────────┐
    │ Phase 1: SDQE 空间嵌入                       │
    │  LFP 晶格 → 活性空间 → MC 环境 → Ising 映射  │
    ├─────────────────────────────────────────────┤
    │ Phase 2: Rydberg 量子模拟                     │
    │  阵列配置 → 阻塞控制 → 脉冲设计 → 量子演化    │
    ├─────────────────────────────────────────────┤
    │ Phase 3: NFTT 后处理                         │
    │  TT 降维 → 频率分析 → 闭环反馈               │
    └─────────────────────────────────────────────┘
    """

    def __init__(self, n_atoms_limit: int = 12):
        """
        Args:
            n_atoms_limit: 精确模拟的原子数上限 (建议 ≤16)
        """
        self.n_atoms_limit = n_atoms_limit
        self.results: Dict = {}
        self.timing: Dict = {}

    def run_full_pipeline(self, 
                           supercell: tuple = (2, 1, 2),
                           temperature_K: float = 243.15,
                           mc_steps: int = 2000,
                           n_shots: int = 500,
                           run_quench: bool = True) -> Dict:
        """
        执行完整的端到端流水线。
        
        Args:
            supercell: 超胞尺寸
            temperature_K: 模拟温度 (K)
            mc_steps: Monte Carlo 步数
            n_shots: 量子测量次数
            run_quench: 是否执行量子淬火
        """
        total_start = time.time()
        
        print("=" * 70)
        print("  SDQE-NFTT LFP 低温电解质优化平台 — 端到端流水线")
        print("=" * 70)
        print(f"  温度: {temperature_K:.1f} K ({temperature_K - 273.15:.1f}°C)")
        print(f"  超胞: {'×'.join(map(str, supercell))}")
        print("=" * 70)
        
        # ============================================================
        # Phase 1: SDQE 空间嵌入
        # ============================================================
        print("\n" + "─" * 50)
        print("  Phase 1: SDQE 空间嵌入引擎")
        print("─" * 50)
        
        t0 = time.time()
        
        # 1.1 构建 LFP 晶格
        lattice = LFPLattice()
        lattice.build_unit_cell()
        lattice.create_supercell(*supercell)
        defect_sites = lattice.inject_antisite_defects()
        
        # 1.2 提取活性空间
        extractor = ActiveSpaceExtractor()
        active_atoms = extractor.extract_active_region(
            lattice.atoms, defect_sites
        )
        extractor.build_orbital_basis()
        # SDQE 核心：执行拓扑重标记 (Relabeling)
        topological_map = extractor.topological_relabeling()
        h1e = extractor.compute_one_electron_integrals()
        
        # 1.3 Monte Carlo 环境采样
        mc_env = StochasticEnvironment()
        center = np.mean([a["cart_coords"] for a in active_atoms], axis=0)
        mc_env.initialize_solvent_shell(center, n_molecules=30)
        mc_result = mc_env.run_metropolis_mc(temperature_K, n_steps=mc_steps)
        
        # 计算扰动场
        orbital_centers = np.array([o["center"] for o in extractor.orbital_basis])
        if mc_env.mc_samples:
            perturbation = mc_env.compute_ensemble_perturbation(orbital_centers)
        else:
            perturbation = {"mean": np.zeros(len(orbital_centers)), 
                           "std": np.zeros(len(orbital_centers)),
                           "n_samples": 0, "all_perturbations": np.array([])}
        
        # 1.4 Ising 映射
        mapper = IsingMapper()
        spin_data = mapper.map_li_sites_to_spins(lattice.atoms)
        
        # 限制自旋数
        n_spins = min(spin_data["n_spins"], self.n_atoms_limit)
        if n_spins < spin_data["n_spins"]:
            print(f"\n[Pipeline] ⚠ 自旋数 {spin_data['n_spins']} → 截断到 {n_spins}")
            mapper.n_spins = n_spins
            mapper.spin_positions = mapper.spin_positions[:n_spins]
            mapper.spin_labels = mapper.spin_labels[:n_spins]
        
        coupling = mapper.compute_coupling_matrix(
            perturbation_field=perturbation["mean"][:n_spins] 
            if len(perturbation["mean"]) >= n_spins else None
        )
        ising_params = mapper.get_ising_hamiltonian()
        
        
        # 1.5 NFTT 物理预处理：纹理切分 (Texture Segmentation)
        # 利用张量网络识别经典背景与量子奇点
        tt_pre = TensorTrainDecomposer()
        # 预模拟/拓扑分析以识别奇点 (模拟逻辑)
        texture_data = tt_pre.segment_textures()
        singularities = texture_data["singularities"]
        
        # 1.6 构建哈密顿量与异构矩阵适配
        ham_builder = HamiltonianBuilder()
        ham_builder.set_ising_parameters(ising_params)
        ham_builder.set_perturbation(perturbation)
        ham_builder.set_singularities(singularities)
        
        rydberg_ham = ham_builder.build_rydberg_hamiltonian(
            transverse_field=0.001, temperature_K=temperature_K
        )
        
        self.timing["phase1_sdqe"] = time.time() - t0
        
        # ============================================================
        # Phase 2: Rydberg 量子模拟
        # ============================================================
        print("\n" + "─" * 50)
        print("  Phase 2: Rydberg 中性原子量子模拟")
        print("─" * 50)
        
        t0 = time.time()
        
        # 2.1 配置光镊阵列
        trap = TrapArrayConfig()
        trap.configure_from_crystal(spin_data["positions"][:n_spins])
        trap_report = trap.validate_layout()
        
        # 2.2 Rydberg 阻塞
        blockade = RydbergBlockade()
        V_matrix = blockade.compute_interaction_matrix(trap.positions_um)
        blockade_graph = blockade.get_blockade_graph(trap.positions_um)
        
        # 2.3 脉冲序列 (100时间步，平衡精度与速度)
        pulse_designer = PulseSequenceDesigner()
        pulse_designer.n_steps = 100  # 降低步数从1000→100
        pulse_designer.design_adiabatic_sweep()
        adiabatic_pulse = pulse_designer.get_pulse_sequence()
        
        # 2.4 量子模拟 — 绝热演化
        sim = RydbergSimulator(max_exact_qubits=self.n_atoms_limit)
        sim.setup(n_spins, V_matrix)
        adiabatic_result = sim.run_adiabatic_evolution(adiabatic_pulse, n_shots)
        
        # 2.5 量子模拟 — 量子淬火 (可选)
        quench_result = None
        if run_quench:
            pulse_designer.n_steps = 100  # 淬火同样100步
            pulse_designer.design_quantum_quench()
            quench_pulse = pulse_designer.get_pulse_sequence()
            quench_result = sim.run_quantum_quench(quench_pulse, n_shots)
        
        # 2.6 HQE 混合动力引擎：GPU 与 QPU 的协同执行
        # GPU 处理 99% 的经典区域 (lattice.atoms), QPU 处理 1% 的奇点 (n_spins)
        hqe = HQEEngine(n_total=len(lattice.atoms), n_singularities=n_spins)
        hqe_results = hqe.execute_hybrid_dynamics(rydberg_ham)
        # 将结果存入临时缓存，最终汇总到 self.results
        self.temp_hqe_results = hqe_results
        
        self.timing["phase2_rydberg"] = time.time() - t0
        
        # SDQE 核心：模拟幻影门重编译 (Phantom Gate Recompilation)
        # 这一步展示了在测量后通过重标记代替实地调整，实现零开销状态演化
        if adiabatic_result is not None:
            raw_measurement = np.array(list(adiabatic_result["most_probable_config"]))
            # 模拟置换矩阵 (Relabeling 向量)
            permutation = list(range(n_spins))[::-1]  # 反转序列示例
            phantom_state = mapper.phantom_gate_recompile(raw_measurement, permutation)
            print(f"[Pipeline] SDQE 幻影演化结果: {raw_measurement} -> {phantom_state}")
        
        # ============================================================
        # Phase 3: NFTT 后处理
        # ============================================================
        print("\n" + "─" * 50)
        print("  Phase 3: NFTT 神经频率张量处理" )
        print("─" * 50)
        
        t0 = time.time()
        
        # 3.1 TT 降维
        tt = TensorTrainDecomposer()
        tt.decompose_quantum_state(adiabatic_result["probabilities"], n_spins)
        tt_stats = tt.get_statistics()
        
        # 3.2 神经频率分析
        freq_analyzer = NeuralFrequencyAnalyzer()
        
        # 准备轨迹数据
        if quench_result is not None and "site_occupations" in quench_result:
            trajectory = quench_result["site_occupations"]
            if trajectory.shape[0] > 10:
                dt_us = RYDBERG_CONFIG["evolution_time_us"] / trajectory.shape[0]
                freq_result = freq_analyzer.analyze_trajectory(trajectory, dt_us)
                barriers = freq_analyzer.extract_energy_barriers()
            else:
                freq_result = {"peaks": [], "n_peaks": 0}
                barriers = []
        else:
            freq_result = {"peaks": [], "n_peaks": 0}
            barriers = []
        
        # 3.3 闭环反馈
        feedback = ClosedLoopFeedback()
        eis_ref = feedback.generate_eis_reference()
        
        exp_barriers = np.array([eis_ref["energy_barrier_eV"]])
        if barriers:
            pred_barriers = np.array([barriers[0]["barrier_eV"]])
        else:
            pred_barriers = np.array([0.3])  # 默认预测
        
        sdqe_params = np.array([0.0] * 5)  # [介电, 弹性, 温度偏置, 缺陷, 溶剂]
        feedback.lr = 0.01  # 提高学习率加速收敛
        feedback_result = feedback.run_feedback_loop(
            pred_barriers, exp_barriers, sdqe_params,
            temperature_K=temperature_K
        )
        
        self.timing["phase3_nftt"] = time.time() - t0
        
        # ============================================================
        # 汇总报告
        # ============================================================
        total_time = time.time() - total_start
        self.timing["total"] = total_time
        
        self.results = {
            "pipeline_version": "SDQE-NFTT v1.0",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "temperature_K": temperature_K,
            "temperature_C": temperature_K - 273.15,
            
            # Phase 1 结果
            "sdqe": {
                "n_atoms_total": len(lattice.atoms),
                "n_defects": len(defect_sites),
                "n_active_atoms": len(active_atoms),
                "n_orbitals": len(extractor.orbital_basis),
                "n_spins": n_spins,
                "mc_acceptance_rate": mc_result["acceptance_rate"],
                "mc_final_energy": mc_result["final_energy"],
                "ising_J_max": float(np.abs(coupling).max()),
                "hamiltonian_summary": ham_builder.summary(),
            },
            
            # Phase 2 结果
            "rydberg": {
                "n_atoms": n_spins,
                "trap_layout": trap.layout_type,
                "trap_valid": trap_report["valid"],
                "blockade_pairs": blockade_graph["n_blocked"],
                "mis_bound": blockade_graph["max_independent_set_bound"],
                "ground_state_config": adiabatic_result["most_probable_config"],
                "ground_state_prob": adiabatic_result["most_probable_prob"],
                "transport_probability": quench_result["transport_probability"] 
                    if quench_result else None,
                "entanglement_entropy": float(quench_result["entanglement_entropy"][-1])
                    if quench_result and len(quench_result["entanglement_entropy"]) > 0 
                    else None,
            },
            
            # HQE 混合动力结果
            "hqe": self.temp_hqe_results,
            
            # Phase 3 结果
            "nftt": {
                "tt_compression_ratio": tt_stats["compression_ratio"],
                "tt_max_rank": tt_stats["max_rank"],
                "tt_reconstruction_error": tt_stats["reconstruction_error"],
                "n_frequency_peaks": freq_result["n_peaks"],
                "energy_barriers": [b["barrier_eV"] for b in barriers][:5],
                "feedback_converged": feedback_result["converged"],
                "feedback_iterations": feedback_result["n_iterations"],
                "feedback_final_error": feedback_result["final_max_error_eV"],
                "eis_reference_barrier": float(eis_ref["energy_barrier_eV"]),
            },

            # 性能
            "timing_seconds": self.timing,
        }
        
        self._print_summary()
        
        return self.results

    def _print_summary(self):
        """打印最终摘要"""
        r = self.results
        print("\n" + "=" * 70)
        print("  SDQE-NFTT 流水线执行完成 — 结果摘要")
        print("=" * 70)
        
        print(f"\n  【物理系统】")
        print(f"    温度: {r['temperature_C']:.1f}°C")
        print(f"    总原子数: {r['sdqe']['n_atoms_total']}")
        print(f"    缺陷数: {r['sdqe']['n_defects']}")
        print(f"    量子比特: {r['rydberg']['n_atoms']}")
        
        print(f"\n  【量子模拟】")
        print(f"    基态构型: {r['rydberg']['ground_state_config']}")
        print(f"    基态概率: {r['rydberg']['ground_state_prob']:.4f}")
        if r['rydberg']['transport_probability'] is not None:
            print(f"    传输概率: {r['rydberg']['transport_probability']:.4f}")
        if r['rydberg']['entanglement_entropy'] is not None:
            print(f"    纠缠熵: {r['rydberg']['entanglement_entropy']:.4f}")
        
        print(f"\n  【NFTT 分析】")
        print(f"    TT 压缩比: {r['nftt']['tt_compression_ratio']:.4%}")
        print(f"    频率峰数: {r['nftt']['n_frequency_peaks']}")
        if r['nftt']['energy_barriers']:
            print(f"    能垒 (前5): {[f'{b:.4f}' for b in r['nftt']['energy_barriers']]}")
        print(f"    反馈收敛: {'✓' if r['nftt']['feedback_converged'] else '✗'}")
        print(f"    EIS 参考: {r['nftt']['eis_reference_barrier']:.4f} eV")
        
        print(f"\n  【计时】")
        for phase, t in self.timing.items():
            print(f"    {phase}: {t:.2f}s")
        
        print("=" * 70)

    def export_results(self, filepath: str = "pipeline_results.json"):
        """导出结果为 JSON"""
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            return obj
        
        serializable = json.loads(json.dumps(self.results, default=convert))
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        
        print(f"\n[Pipeline] 结果已导出: {filepath}")


# ============================================================
# 快速入口
# ============================================================
def main():
    """快速执行示例"""
    pipeline = SDQENFTTPipeline(n_atoms_limit=8)
    results = pipeline.run_full_pipeline(
        supercell=(2, 1, 2),
        temperature_K=243.15,  # -30°C
        mc_steps=500,
        n_shots=200,
        run_quench=True,
    )
    pipeline.export_results("pipeline_results.json")
    return results


if __name__ == "__main__":
    main()
