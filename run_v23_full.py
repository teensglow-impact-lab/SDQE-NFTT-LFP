"""
SDQE-NFTT 配方优化引擎 v2.3 (完整集成版)
=========================================
合并 v2.2 + DB Patch v2.3:
  - 23 种溶剂数据库 (16原有 + 7新增)
  - 6 种锂盐 (含复合盐)
  - 25 种配方 (20原有 + 5新增 F21-F25)
  - BayesianCalibrator (30条训练数据)
  - 多维度评分 (性能/成本/工艺)
"""

import sys, os, json, time
import numpy as np
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(__file__))
from config import BOLTZMANN_KB, RYDBERG_CONFIG
from run_formulation_optimization_v22 import (
    EXTENDED_MOLECULE_DB, EXTENDED_SALT_DB, EXTENDED_ADDITIVE_DB,
    BayesianCalibrator, LowTempDesolvationEngine, FORMULATIONS_V22
)
from db_patch_v23 import (
    DB_PATCH_SOLVENTS, EIS_LITERATURE_DATASET, FORMULATIONS_V23_PATCH
)


# ── 合并数据库 ─────────────────────────────────────────────
MOLECULE_DB_V23 = {**EXTENDED_MOLECULE_DB, **DB_PATCH_SOLVENTS}
FORMULATIONS_V23 = {**FORMULATIONS_V22, **FORMULATIONS_V23_PATCH}

print(f"[DB v2.3] 溶剂: {len(MOLECULE_DB_V23)} 种 | 配方: {len(FORMULATIONS_V23)} 种")


def run_v23():
    """v2.3 完整运行: 25 种配方 + 扩充训练集 + 多维排名"""

    print("\n" + "=" * 75)
    print("  SDQE-NFTT × Q-SAFE  v2.3 — 25 种配方全局筛选")
    print("=" * 75)

    # ── Phase 0: 贝叶斯校准（扩充训练集至 30 条）─────────────
    print("\n[Phase 0] 贝叶斯校准 — 文献训练集 30 条")
    calibrator = BayesianCalibrator()

    # 加载 VLab 证书
    calibrator.load_vlab_results()

    # 加载 v2.3 扩充文献数据集
    for p in EIS_LITERATURE_DATASET:
        sol = p["s"]
        # 统一替换不存在的溶剂键（DEC 等可能未在旧引擎内）
        valid_sol = {k: v for k, v in sol.items() if k in MOLECULE_DB_V23}
        if valid_sol:
            calibrator.add_observation(valid_sol, p["salt"], p["T"], p["dG"], p["src"])

    print(f"  训练集总量: {len(calibrator.training_data)} 条")

    # 两轮校准提升精度
    calibrator.update_posteriors(n_samples=500)
    calibrator.update_posteriors(n_samples=500)
    calibrator.report()

    # ── Phase 1: 扫描 25 种配方 ────────────────────────────
    print(f"\n[Phase 1] 扫描 {len(FORMULATIONS_V23)} 种配方 × 5 温度点")
    engine = LowTempDesolvationEngine(calibrator=calibrator)
    # 修正引擎使用完整数据库
    engine_molecule_db = MOLECULE_DB_V23

    temperatures = [263.15, 253.15, 243.15, 233.15, 223.15]

    all_results = {}
    for f_id, f_data in FORMULATIONS_V23.items():
        results_T = []
        for T in temperatures:
            # 调用引擎（过滤未知溶剂）
            valid_sol = {k: v for k, v in f_data["s"].items() if k in engine_molecule_db}
            if not valid_sol:
                continue
            dg  = engine.compute_desolvation_barrier(valid_sol, f_data["salt"], T)
            tp  = engine.rydberg_transport_simulation(dg["delta_G_eV"], T)
            eis = engine.eis_impedance_prediction(dg["delta_G_eV"], T)
            cost = engine.compute_cost_index(valid_sol, f_data["salt"], f_data.get("adds"))
            results_T.append({
                "T_K": T, "T_C": T - 273.15,
                "delta_G_eV": dg["delta_G_eV"],
                "sigma_mScm": tp["ionic_conductivity_mScm"],
                "R_ct_ohm": eis["R_ct"],
                "viscosity_cP": dg["weighted_viscosity_cP"],
                "MA_LiFSI_synergy_eV": dg["MA_LiFSI_synergy_eV"],
                "quantum_corr_eV": dg["quantum_correction_eV"],
                "total_cost_cny_L": cost["total_cost_cny_L"],
                "process_score": cost["process_feasibility_score"],
            })
        all_results[f_id] = {
            "desc": f_data["desc"], "solvent": f_data["s"],
            "salt": f_data["salt"], "data": results_T
        }

    # ── Phase 2: 多维排名 ───────────────────────────────────
    print(f"\n[Phase 2] 多维度排名 (-30°C，完整 25 种)")
    target_T = 243.15
    rankings = []
    for f_id, f_result in all_results.items():
        d30 = [x for x in f_result["data"] if abs(x["T_K"] - target_T) < 1]
        if not d30:
            continue
        d = d30[0]
        perf  = (1.0 / (d["delta_G_eV"] + 0.01))
        cost  = 1.0 / (d["total_cost_cny_L"] + 1)
        proc  = d["process_score"]
        composite = 0.50 * perf / 4.5 + 0.30 * cost * 50 + 0.20 * proc
        rankings.append({
            "id": f_id, "desc": f_result["desc"],
            "delta_G": d["delta_G_eV"], "sigma": d["sigma_mScm"],
            "R_ct": d["R_ct_ohm"], "cost": d["total_cost_cny_L"],
            "process": d["process_score"],
            "synergy": d["MA_LiFSI_synergy_eV"],
            "composite": composite,
            "is_new": f_id in FORMULATIONS_V23_PATCH,
        })
    rankings.sort(key=lambda x: x["composite"], reverse=True)

    header = f"  {'排名':<4} {'配方':<24} {'ΔG(eV)':<9} {'成本¥/L':<9} {'工艺分':<7} {'综合':<8} {'新增?'}"
    print(f"\n{header}")
    print(f"  {'─'*76}")
    for i, r in enumerate(rankings):
        tag = " [NEW]" if r["is_new"] else ""
        star = " ★★★" if i < 3 else (" ★★" if i < 7 else "")
        print(f"  {i+1:<4} {r['id']:<24} {r['delta_G']:<9.4f} "
              f"{r['cost']:<9.1f} {r['process']:<7.3f} {r['composite']:<8.4f}{star}{tag}")

    # 打印 Top 5 详情
    print(f"\n  [Top 5 详情]")
    for r in rankings[:5]:
        print(f"  {'─'*55}")
        print(f"  {r['id']}: {r['desc']}")
        print(f"    ΔG={r['delta_G']:.4f}eV | 成本¥{r['cost']:.1f}/L | "
              f"工艺{r['process']:.3f} | 协同{r['synergy']:.4f}eV | 综合{r['composite']:.4f}")

    # ── 导出 ───────────────────────────────────────────────
    out_path = "research_output/reports/formulation_v23_results.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    output = {
        "version": "v2.3",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_solvents": len(MOLECULE_DB_V23),
        "n_formulations": len(FORMULATIONS_V23),
        "training_samples": len(calibrator.training_data),
        "calibration_rmse": calibrator.rmse_history[-1] if calibrator.rmse_history else None,
        "calibrated_params": calibrator.get_calibrated_params(),
        "rankings": [{k: (float(v) if isinstance(v, (np.floating, float)) else v)
                      for k, v in r.items()} for r in rankings],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[完成] v2.3 结果保存至: {out_path}")
    return rankings, calibrator


if __name__ == "__main__":
    run_v23()
