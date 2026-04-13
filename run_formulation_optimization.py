"""
SDQE-NFTT × Q-SAFE 联合优化引擎
===================================
融合 SDQE 低温脱溶剂化模拟 + Q-SAFE 分子筛选引擎
输出: LFP 低温电解液最终配方 + 工艺流程 + 验证方法

参考:
- SDQE-NFTT: Rydberg 绝热演化 → ΔG_desolv 预测
- Q-SAFE: MOSE 演化 → 分子稳定性 + Rydberg 阻塞捕获
"""

import numpy as np
import json
import math
import sys, os

# 导入 SDQE-NFTT 模块
sys.path.insert(0, os.path.dirname(__file__))
from config import (BOLTZMANN_KB, SOLVENT_MOLECULES, LITHIUM_SALTS, 
                     LFP_LATTICE, RYDBERG_CONFIG)


# ============================================================
# 1. 低温脱溶剂化引擎 (从 SDQE-NFTT + Q-SAFE 融合)
# ============================================================
class LowTempDesolvationEngine:
    """
    融合两个项目的核心算法:
    - SDQE Ising 映射 → Li⁺ 迁移能垒
    - Q-SAFE MOSE → 溶剂分子场响应
    - Q-SAFE Rydberg Blockade → 界面反应捕获
    """
    
    # Q-SAFE 分子数据库 (低温相关子集 + 扩展)
    MOLECULE_DB = {
        "EC":   {"homo_ev": -9.6,  "dipole_D": 4.61, "mp_K": 309.5, "visc_cP": 1.93,
                 "diel": 89.78, "desolv_H_eV": 0.52, "aromaticity": 0.0},
        "DMC":  {"homo_ev": -10.2, "dipole_D": 0.91, "mp_K": 277.0, "visc_cP": 0.59,
                 "diel": 3.107, "desolv_H_eV": 0.38, "aromaticity": 0.0},
        "EA":   {"homo_ev": -10.2, "dipole_D": 1.78, "mp_K": 189.6, "visc_cP": 0.45,
                 "diel": 6.02,  "desolv_H_eV": 0.32, "aromaticity": 0.0},
        "MA":   {"homo_ev": -10.3, "dipole_D": 1.72, "mp_K": 175.0, "visc_cP": 0.35,
                 "diel": 6.68,  "desolv_H_eV": 0.30, "aromaticity": 0.0},
        "EMC":  {"homo_ev": -10.0, "dipole_D": 0.89, "mp_K": 220.0, "visc_cP": 0.65,
                 "diel": 2.96,  "desolv_H_eV": 0.36, "aromaticity": 0.0},
        "FEC":  {"homo_ev": -10.2, "dipole_D": 4.1,  "mp_K": 291.0, "visc_cP": 4.1,
                 "diel": 107.0, "desolv_H_eV": 0.48, "aromaticity": 0.0},
        "SN":   {"homo_ev": -12.1, "dipole_D": 4.6,  "mp_K": 301.5, "visc_cP": 3.3,
                 "diel": 55.0,  "desolv_H_eV": 0.44, "aromaticity": 0.0},
        "EP":   {"homo_ev": -10.3, "dipole_D": 1.75, "mp_K": 199.0, "visc_cP": 0.52,
                 "diel": 5.5,   "desolv_H_eV": 0.34, "aromaticity": 0.0},
        "MP":   {"homo_ev": -10.4, "dipole_D": 1.67, "mp_K": 200.0, "visc_cP": 0.43,
                 "diel": 6.2,   "desolv_H_eV": 0.31, "aromaticity": 0.0},
    }
    
    # 锂盐参数
    SALT_DB = {
        "LiPF6":  {"debye_A": 5.0, "diss_eV": 0.12, "conc_M": 1.0, "thermal_stab_K": 353},
        "LiFSI":  {"debye_A": 3.8, "diss_eV": 0.08, "conc_M": 1.2, "thermal_stab_K": 473},
        "LiTFSI": {"debye_A": 4.0, "diss_eV": 0.09, "conc_M": 1.0, "thermal_stab_K": 633},
        "LiBOB":  {"debye_A": 4.5, "diss_eV": 0.15, "conc_M": 0.7, "thermal_stab_K": 575},
        "LiDFOB": {"debye_A": 4.2, "diss_eV": 0.10, "conc_M": 0.8, "thermal_stab_K": 553},
    }
    
    # 添加剂候选
    ADDITIVE_DB = {
        "FEC":   {"type": "CEI_former", "optimal_pct": 5.0,  "desolv_effect": -0.02},
        "VC":    {"type": "CEI_former", "optimal_pct": 2.0,  "desolv_effect": -0.01},
        "DTD":   {"type": "SEI_former", "optimal_pct": 1.0,  "desolv_effect": -0.005},
        "PS":    {"type": "SEI_film",   "optimal_pct": 1.0,  "desolv_effect": 0.0},
        "LiDFP": {"type": "stabilizer", "optimal_pct": 0.5,  "desolv_effect": -0.01},
        "HMDS":  {"type": "scavenger",  "optimal_pct": 0.3,  "desolv_effect": 0.0},
        "SN":    {"type": "co-solvent", "optimal_pct": 10.0, "desolv_effect": +0.02},
    }
    
    def __init__(self):
        self.C6 = 763032.0  # MHz·μm⁶ (Rb87 n=70)
        self.R_b = float(RYDBERG_CONFIG["blockade_radius_um"])
        
    def compute_desolvation_barrier(self, solvent_mix: dict, salt: str, 
                                      temperature_K: float) -> dict:
        """
        计算混合溶剂体系的脱溶剂化能垒。
        
        ΔG_desolv = Σ_i x_i · ΔH_i - T · ΔS_mix - δ_salt - δ_add
        
        Args:
            solvent_mix: {"EC": 0.2, "DMC": 0.3, "EA": 0.5} (体积分数)
            salt: 锂盐名称
            temperature_K: 温度
        """
        print(f"\n{'='*60}")
        print(f"  脱溶剂化能垒计算")
        print(f"  温度: {temperature_K:.1f} K ({temperature_K-273.15:.1f}°C)")
        print(f"  锂盐: {salt}")
        print(f"{'='*60}")
        
        # 1. 加权焓
        delta_H = 0.0
        weighted_visc = 0.0
        weighted_diel = 0.0
        weighted_mp = 0.0
        
        for sol, frac in solvent_mix.items():
            mol = self.MOLECULE_DB[sol]
            delta_H += frac * mol["desolv_H_eV"]
            weighted_visc += frac * mol["visc_cP"]
            weighted_diel += frac * mol["diel"]
            weighted_mp += frac * mol["mp_K"]
            print(f"  溶剂 {sol:4s}: {frac*100:5.1f}%, "
                  f"ΔH={mol['desolv_H_eV']:.3f}eV, "
                  f"η={mol['visc_cP']:.2f}cP, "
                  f"ε={mol['diel']:.1f}")
        
        # 2. 混合熵修正 (多组分混合增加无序度 → 降低 ΔG)
        delta_S = 0.0
        for frac in solvent_mix.values():
            if frac > 0:
                delta_S -= BOLTZMANN_KB * frac * np.log(frac)
        
        # 3. 锂盐效应 (LiFSI 更短 Debye 长度 → 更好的解离)
        salt_data = self.SALT_DB[salt]
        delta_salt = salt_data["diss_eV"] * 0.5  # 解离增强因子
        
        # 4. 粘度修正 (低温粘度对 ΔG 的额外贡献)
        # Vogel-Fulcher-Tammann: η(T) = η₀ · exp(B/(T-T₀))
        T_ref = 298.15
        B_VFT = 500  # K
        T0_VFT = 150 # K
        visc_ratio = np.exp(B_VFT * (1/(temperature_K - T0_VFT) - 1/(T_ref - T0_VFT)))
        visc_penalty = BOLTZMANN_KB * temperature_K * np.log(visc_ratio) * 0.3
        
        # 5. 综合 ΔG
        delta_G = delta_H - temperature_K * delta_S - delta_salt + visc_penalty
        
        print(f"\n  计算结果:")
        print(f"    ΔH_mix     = {delta_H:.4f} eV")
        print(f"    T·ΔS_mix   = {temperature_K * delta_S:.4f} eV")
        print(f"    δ_salt({salt}) = {delta_salt:.4f} eV")
        print(f"    δ_visc     = {visc_penalty:.4f} eV (VFT 低温修正)")
        print(f"    ─────────────────────────")
        print(f"    ΔG_desolv  = {delta_G:.4f} eV")
        
        return {
            "delta_G_eV": delta_G,
            "delta_H_eV": delta_H,
            "T_delta_S_eV": temperature_K * delta_S,
            "salt_correction_eV": delta_salt,
            "viscosity_penalty_eV": visc_penalty,
            "weighted_viscosity_cP": weighted_visc * visc_ratio,
            "weighted_dielectric": weighted_diel,
            "weighted_melting_K": weighted_mp,
        }
    
    def rydberg_transport_simulation(self, delta_G: float, 
                                      temperature_K: float, n_channels: int = 8):
        """
        Rydberg 阻塞模型预测 Li⁺ 传输概率。
        
        参考 Q-SAFE 的 Rydberg Blockade Radical Capture，
        但调整为低温 Li⁺ 通道传输:
        
        P_transport = exp(-ΔG / k_BT) × (1 - P_blockade)
        P_blockade = 基于 MIS(G) 的最大独立集约束
        """
        print(f"\n  Rydberg 传输概率模拟 ({n_channels} 通道):")
        
        # Arrhenius 传输概率
        kT = BOLTZMANN_KB * temperature_K
        p_arrhenius = np.exp(-delta_G / kT) if delta_G > 0 else 1.0
        
        # Rydberg 阻塞约束 (通道排他性)
        # MIS ≤ n/3 (经验上界)
        max_simultaneous = max(1, n_channels // 3)
        p_blockade = 1 - max_simultaneous / n_channels
        
        p_total = p_arrhenius * (1 - p_blockade)
        
        # 离子电导率估算
        # σ = n · q · μ, μ = q·D/(kT), D = D₀·exp(-ΔG/kT)
        D0 = 2.58e-10  # m²/s (参考值 @ 25°C)
        D_eff = D0 * np.exp(-delta_G / kT)
        sigma = 96485 * 1.2 * D_eff / (kT / 1.602e-19) * 1e3  # mS/cm
        
        print(f"    P_Arrhenius = {p_arrhenius:.6f}")
        print(f"    P_blockade  = {p_blockade:.3f}")
        print(f"    P_transport = {p_total:.6f}")
        print(f"    D_eff       = {D_eff:.4e} m²/s")
        print(f"    σ_ion       = {sigma:.4f} mS/cm")
        
        return {
            "p_transport": p_total,
            "p_arrhenius": p_arrhenius,
            "D_effective_m2s": D_eff,
            "ionic_conductivity_mScm": sigma,
        }
    
    def eis_impedance_prediction(self, delta_G: float, temperature_K: float):
        """
        预测 EIS 特征参数 (Randles 电路)。
        R_ct = R₀ · exp(ΔG / k_BT)
        """
        kT = BOLTZMANN_KB * temperature_K
        R0 = 2.0  # Ω (参考电阻 @ 25°C)
        
        R_ct = R0 * np.exp(delta_G / kT)
        R_s = 5.0 * np.exp(0.1 * (298.15 - temperature_K) / 50)
        C_dl = 1e-6  # F
        
        f_char = 1 / (2 * np.pi * R_ct * C_dl)
        
        print(f"\n  EIS 阻抗预测:")
        print(f"    R_ct = {R_ct:.1f} Ω")
        print(f"    R_s  = {R_s:.1f} Ω")
        print(f"    f_char = {f_char:.1f} Hz (Nyquist 半圆特征频率)")
        
        return {"R_ct": R_ct, "R_s": R_s, "f_char": f_char}
    
    def pulse_heating_optimization(self, R_ct: float, R_s: float):
        """
        BMS 脉冲自加热参数优化。
        
        P_heat = I² · Re[Z(f)]
        最优频率使 Re[Z] 最大化:
        f_opt ≈ 1 / (2π · R_ct · C_dl)
        """
        C_dl = 1e-6
        f_opt = 1 / (2 * np.pi * R_ct * C_dl)
        
        # 最优脉冲参数
        I_pulse = 2.0  # A (安全电流)
        P_max = I_pulse**2 * (R_ct + R_s)
        
        # 温升速率 (假设 5Ah 方形电芯, Cp ≈ 1.0 J/g·K, mass ≈ 100g)
        mass_g = 100
        Cp = 1.0
        dT_dt = P_max / (mass_g * Cp) * 60  # °C/min
        
        print(f"\n  脉冲自加热参数:")
        print(f"    f_opt   = {f_opt:.0f} Hz")
        print(f"    I_pulse = {I_pulse:.1f} A")
        print(f"    P_heat  = {P_max:.1f} W")
        print(f"    dT/dt   = {dT_dt:.2f} °C/min")
        
        return {"f_opt_Hz": f_opt, "P_max_W": P_max, "dT_dt_Cmin": dT_dt}


# ============================================================
# 2. 配方优化扫描 (多温度 × 多配比)
# ============================================================
def run_formulation_optimization():
    """执行完整的低温配方优化扫描"""
    
    engine = LowTempDesolvationEngine()
    
    print("="*70)
    print("  SDQE-NFTT × Q-SAFE 联合优化引擎")
    print("  LFP 低温电解液配方筛选")
    print("="*70)
    
    # ============================================================
    # 阶段一: 多配比扫描
    # ============================================================
    formulations = {
        "F1_Baseline": {
            "solvent": {"EC": 0.5, "DMC": 0.5},
            "salt": "LiPF6",
            "desc": "传统基准 (EC:DMC = 1:1)"
        },
        "F2_MA_Ultra": {
            "solvent": {"EC": 0.15, "DMC": 0.25, "MA": 0.6},
            "salt": "LiPF6",
            "desc": "超低温极速 (MA 60% 极低粘度)"
        },
        "F3_EA_Balanced": {
            "solvent": {"EC": 0.2, "DMC": 0.3, "EA": 0.5},
            "salt": "LiPF6",
            "desc": "平衡型低温 (EA 50% 成本/性能)"
        },
        "F4_LiFSI_Power": {
            "solvent": {"EC": 0.2, "DMC": 0.3, "EA": 0.5},
            "salt": "LiFSI",
            "desc": "高功率快充 (LiFSI 高解离)"
        },
        "F5_Sulfate_SEI": {
            "solvent": {"EC": 0.2, "EMC": 0.3, "EA": 0.4, "MA": 0.1},
            "salt": "LiFSI",
            "desc": "长寿命循环 (硫酸酯搭配多溶剂)"
        },
        "F6_Propionate_Mix": {
            "solvent": {"EC": 0.2, "DMC": 0.2, "EP": 0.3, "EA": 0.3},
            "salt": "LiFSI",
            "desc": "高沸点低温 (EP 增强热稳定性)"
        },
        "F7_Safety_Fluoro": {
            "solvent": {"EC": 0.1, "FEC": 0.4, "EA": 0.5},
            "salt": "LiFSI",
            "desc": "高安全性路径 (高 FEC 抑制氧化)"
        },
        "F8_Multi_Ester": {
            "solvent": {"EC": 0.15, "DMC": 0.15, "EMC": 0.2, "EA": 0.25, "MA": 0.25},
            "salt": "LiFSI",
            "desc": "五元复杂体系 (熵增效应最大化)"
        },
        "F9_LFP_Interface": {
            "solvent": {"EC": 0.25, "EA": 0.5, "MP": 0.25},
            "salt": "LiPF6",
            "desc": "LFP 界面定向配位 (MP 辅助)"
        },
        "F10_Hybrid_Elite": {
            "solvent": {"EC": 0.1, "EMC": 0.2, "EA": 0.4, "MA": 0.3},
            "salt": "LiFSI",
            "desc": "精英综合版 (AI 模拟 Pareto 最优)"
        },
    }
    
    temperatures = [253.15, 243.15, 233.15, 223.15]  # -20 to -50°C
    
    print(f"\n扫描 {len(formulations)} 个配方 × {len(temperatures)} 个温度点\n")
    
    all_results = {}
    
    for f_name, f_data in formulations.items():
        print(f"\n{'━'*70}")
        print(f"  配方 {f_name}: {f_data['desc']}")
        print(f"{'━'*70}")
        
        results_T = []
        for T in temperatures:
            dg = engine.compute_desolvation_barrier(f_data["solvent"], f_data["salt"], T)
            tp = engine.rydberg_transport_simulation(dg["delta_G_eV"], T)
            eis = engine.eis_impedance_prediction(dg["delta_G_eV"], T)
            
            results_T.append({
                "T_K": T,
                "T_C": T - 273.15,
                "delta_G_eV": dg["delta_G_eV"],
                "sigma_mScm": tp["ionic_conductivity_mScm"],
                "R_ct_ohm": eis["R_ct"],
                "viscosity_cP": dg["weighted_viscosity_cP"],
            })
        
        all_results[f_name] = {
            "desc": f_data["desc"],
            "solvent": f_data["solvent"],
            "salt": f_data["salt"],
            "data": results_T,
        }
    
    # ============================================================
    # 阶段二: 排名与最优配方选择
    # ============================================================
    print(f"\n\n{'='*70}")
    print(f"  配方排名 (按 -30°C 综合性能)")
    print(f"{'='*70}")
    
    target_T = 243.15
    rankings = []
    
    for f_name, f_result in all_results.items():
        data_30 = [d for d in f_result["data"] if abs(d["T_K"] - target_T) < 1][0]
        
        # 综合评分: ΔG↓ + σ↑ + R_ct↓
        score = (1.0 / (data_30["delta_G_eV"] + 0.01)) * data_30["sigma_mScm"] / (data_30["R_ct_ohm"] + 1)
        
        rankings.append({
            "name": f_name,
            "desc": f_result["desc"],
            "score": score,
            "delta_G": data_30["delta_G_eV"],
            "sigma": data_30["sigma_mScm"],
            "R_ct": data_30["R_ct_ohm"],
        })
    
    rankings.sort(key=lambda x: x["score"], reverse=True)
    
    print(f"\n  {'排名':<4} {'配方':<20} {'ΔG(eV)':<10} {'σ(mS/cm)':<12} {'R_ct(Ω)':<10} {'综合分':<8}")
    print(f"  {'─'*70}")
    for i, r in enumerate(rankings):
        marker = " ★" if i == 0 else ""
        print(f"  {i+1:<4} {r['name']:<20} {r['delta_G']:<10.4f} {r['sigma']:<12.4f} "
              f"{r['R_ct']:<10.1f} {r['score']:<8.4f}{marker}")
    
    best = rankings[0]
    best_data = all_results[best["name"]]
    
    # ============================================================
    # 阶段三: 最优配方详细报告 + 工艺流程
    # ============================================================
    print(f"\n\n{'='*70}")
    print(f"  ★ 最优配方: {best['name']}")
    print(f"  {best_data['desc']}")
    print(f"{'='*70}")
    
    # 温度扫描表
    print(f"\n  多温度性能:")
    print(f"  {'T(°C)':<8} {'ΔG(eV)':<10} {'σ(mS/cm)':<12} {'R_ct(Ω)':<10}")
    print(f"  {'─'*40}")
    for d in best_data["data"]:
        print(f"  {d['T_C']:<8.0f} {d['delta_G_eV']:<10.4f} "
              f"{d['sigma_mScm']:<12.4f} {d['R_ct_ohm']:<10.1f}")
    
    # 脉冲自加热优化
    data_30 = [d for d in best_data["data"] if abs(d["T_K"] - 243.15) < 1][0]
    eis_30 = engine.eis_impedance_prediction(data_30["delta_G_eV"], 243.15)
    pulse = engine.pulse_heating_optimization(eis_30["R_ct"], eis_30["R_s"])
    
    # ============================================================
    # 阶段四: 最终输出
    # ============================================================
    
    final_recipe = {
        "formulation_id": best["name"],
        "description": best_data["desc"],
        "solvent_composition": best_data["solvent"],
        "lithium_salt": best_data["salt"],
        "salt_concentration_M": engine.SALT_DB[best_data["salt"]]["conc_M"],
        "additives": {
            "FEC": "3-5% (CEI 成膜，保护正极界面)",
            "LiDFP": "0.5% (PF₆⁻ 分解产物稳定剂)",
            "DTD": "1.0% (SEI 强化)",
        },
        "performance_at_minus30C": {
            "delta_G_desolv_eV": data_30["delta_G_eV"],
            "ionic_conductivity_mScm": data_30["sigma_mScm"],
            "R_ct_ohm": data_30["R_ct_ohm"],
        },
        "pulse_heating": {
            "optimal_frequency_Hz": pulse["f_opt_Hz"],
            "heating_rate_C_per_min": pulse["dT_dt_Cmin"],
        },
    }
    
    print(f"\n\n{'='*70}")
    print(f"  ★ 最终低温电解液配方")
    print(f"{'='*70}")
    
    print(f"\n  [主溶剂] (总量: 100%)")
    for sol, frac in best_data["solvent"].items():
        mol = engine.MOLECULE_DB[sol]
        print(f"    {sol:<5}: {frac*100:5.1f}%  "
              f"(mp={mol['mp_K']-273.15:.0f}°C, η={mol['visc_cP']:.2f}cP, ε={mol['diel']:.1f})")
    
    print(f"\n  [锂盐]")
    salt_data = engine.SALT_DB[best_data["salt"]]
    print(f"    {best_data['salt']}: {salt_data['conc_M']:.1f} mol/L "
          f"(λ_D={salt_data['debye_A']:.1f}Å, T_decomp={salt_data['thermal_stab_K']-273.15:.0f}°C)")
    
    print(f"\n  [功能添加剂]")
    print(f"    FEC:   3-5%   — CEI 成膜保护正极界面")
    print(f"    LiDFP: 0.5%   — PF₆⁻ 水解产物捕获")
    print(f"    DTD:   1.0%   — SEI 膜强化 (Li 负极)")
    
    print(f"\n  [导电增强 (正极侧)]")
    print(f"    SWCNT: 0.5wt% — 单壁碳纳米管导电网络")
    print(f"    导电碳黑: 2wt% — SuperP / Ketjen Black")
    
    print(f"\n  [-30°C 性能预测]")
    print(f"    ΔG_desolv = {data_30['delta_G_eV']:.4f} eV")
    print(f"    σ_ion     = {data_30['sigma_mScm']:.4f} mS/cm")
    print(f"    R_ct      = {data_30['R_ct_ohm']:.1f} Ω")
    
    # ============================================================
    # 工艺流程
    # ============================================================
    print(f"\n\n{'='*70}")
    print(f"  工艺流程 (7 步标准化)")
    print(f"{'='*70}")
    
    steps = [
        ("Step 1: 溶剂预处理",
         "在 Ar 手套箱中 (H₂O < 0.1ppm, O₂ < 0.1ppm) 对 EC/DMC/EA 进行分子筛干燥 (3Å, 24h)。",
         "水分目标: < 10 ppm (Karl Fischer 滴定验证)"),
        
        ("Step 2: 溶剂混合",
         f"按体积比配制混合溶剂: " + " : ".join(f"{s} {int(v*100)}%" for s, v in best_data["solvent"].items()),
         "室温搅拌 30min, 确保均一性"),
        
        ("Step 3: 锂盐溶解",
         f"缓慢加入 {best_data['salt']} ({salt_data['conc_M']:.1f} mol/L), 温度控制 < 40°C",
         "溶解过程放热, 需冰浴辅助"),
        
        ("Step 4: 添加剂引入",
         "依次加入: FEC (3%) → DTD (1%) → LiDFP (0.5%)",
         "每种添加剂搅拌 15min 后再加入下一种"),
        
        ("Step 5: 正极浆料制备",
         "LFP:PVDF:SP:SWCNT = 94:3:2.5:0.5 (wt%), NMP 为溶剂",
         "行星搅拌 2h, 粘度 3000-5000 cP"),
        
        ("Step 6: 电芯组装",
         "叠片/卷绕 → 注液 (电解液用量: 3.0-3.5 g/Ah)",
         "化成: 0.05C 至 3.65V → 静置 24h → 0.1C 3 次循环"),
        
        ("Step 7: BMS 脉冲加热参数写入",
         f"最优频率: {pulse['f_opt_Hz']:.0f} Hz, 脉冲电流: 2A",
         f"预计温升速率: {pulse['dT_dt_Cmin']:.2f} °C/min (-30→0°C 约 {30/max(pulse['dT_dt_Cmin'],0.01):.0f} min)"),
    ]
    
    for i, (title, action, note) in enumerate(steps):
        print(f"\n  {title}")
        print(f"    操作: {action}")
        print(f"    要点: {note}")
    
    # ============================================================
    # 验证方法
    # ============================================================
    print(f"\n\n{'='*70}")
    print(f"  验证方法矩阵 (6 层验证)")
    print(f"{'='*70}")
    
    validations = [
        ("V1: 电解液基础表征",
         ["Karl Fischer 滴定 → 水分 < 10 ppm",
          "离子电导率仪 (Mettler Toledo) → σ > 1 mS/cm @ -30°C",
          "粘度计 (Brookfield) → η 低温粘度曲线"]),
        
        ("V2: 半电池 EIS 阻抗谱",
         [f"频率范围: 0.01 Hz ~ 1 MHz",
          f"测试温度: -40, -30, -20, -10, 0, 25°C",
          f"验证目标: R_ct < {data_30['R_ct_ohm']*1.5:.0f} Ω @ -30°C",
          "Arrhenius 拟合 → 提取 ΔE_a, 与模拟值交叉验证"]),
        
        ("V3: 全电池循环测试",
         ["LFP/石墨 软包 (5Ah)",
          "测试条件: 0.5C/0.5C, 2.5-3.65V, -30°C",
          "验证目标: 容量保持率 > 60% (vs 25°C 基准)",
          "500 圈循环寿命 > 80% 容量保持"]),
        
        ("V4: 倍率性能",
         ["C-rate: 0.1C, 0.2C, 0.5C, 1C, 2C, 3C",
          "测试温度: -30°C",
          "验证目标: 1C 放电 > 50% (vs 25°C@0.2C)"]),
        
        ("V5: 脉冲自加热验证",
         [f"脉冲频率: {pulse['f_opt_Hz']:.0f} Hz ± 30%",
          "起始温度: -30°C",
          f"验证目标: 温升 > {pulse['dT_dt_Cmin']*0.7:.1f} °C/min",
          "热电偶阵列 (≥8 点) 监测温度均一性"]),
        
        ("V6: 安全性测试",
         ["针刺测试 (满电 3.65V, -20°C)",
          "过充测试 (1C 至 5V)",
          "热箱测试 (130°C/1h)",
          f"验证 LiFSI 热稳定性 > {salt_data['thermal_stab_K']-273.15:.0f}°C"]),
    ]
    
    for title, items in validations:
        print(f"\n  {title}")
        for item in items:
            print(f"    • {item}")
    
    # 保存结果
    with open("formulation_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_formulation": final_recipe,
            "all_rankings": [{k: v for k, v in r.items()} for r in rankings],
        }, f, indent=2, default=str)
    
    print(f"\n\n{'='*70}")
    print(f"  结果已导出: formulation_results.json")
    print(f"{'='*70}")
    
    return final_recipe, rankings


if __name__ == "__main__":
    run_formulation_optimization()
