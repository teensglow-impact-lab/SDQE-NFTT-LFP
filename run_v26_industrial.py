"""
SDQE-NFTT-HQE v2.6 INDUSTRIAL RUNNER
=======================================
目标: 扫描 30 种高性能低价 LFP 电解液配方
引擎: MD-Solv + Transfer-Learned NNP (v2.6)
输出: 帕累托最优 Top 30 + 工业工艺 SOP
"""

import numpy as np
import json, os, time
from config import SOLVENT_DATABASE, LITHIUM_SALTS
from md_solv_model import compute_delta_G_MD
from nnp_model import NeuralNetworkPotential, compute_symmetry_functions, N_FEATURES

class IndustrialV26Engine:
    def __init__(self):
        # 加载 v2.6 迁移学习模型
        try:
            self.nnp = NeuralNetworkPotential.load("research_output/nnp_model_v26.json")
            print("[v2.6] 迁移学习 NNP 引擎就绪 ✅")
        except:
            print("[v2.x] 警告: 未找到 NNP 模型，使用前馈物理模型模式")
            self.nnp = None
        
        # 扩展 30 种配方库 (工业级)
        self.formulations = self._init_industrial_db()

    def _init_industrial_db(self):
        # 基础 25 种 + 新增 5 种 (高极性与极端成本)
        from db_patch_v23 import FORMULATIONS_V23_PATCH
        from run_formulation_optimization_v22 import FORMULATIONS_V22
        db = {**FORMULATIONS_V22, **FORMULATIONS_V23_PATCH}
        
        # 新增 F26-F30 (v2.6 专属)
        db["F26_BC_LowVisc"] = {"s": {"BC":0.10, "MA":0.50, "DEC":0.40}, "salt":"LiFSI", "adds":{"FEC":3}, "desc":"BC 体系低粘度选型"}
        db["F27_IPAc_Budget"] = {"s": {"EC":0.20, "IPAc":0.50, "DMC":0.30}, "salt":"LiPF6", "adds":{"FEC":2}, "desc":"IPAc 酯类极致成本选型"}
        db["F28_GN_Safety"] = {"s": {"BC":0.10, "GN":0.30, "MA":0.40, "DMC":0.20}, "salt":"LiFSI", "adds":{"FEC":5}, "desc":"高安全性极低温选型"}
        db["F29_Triple_Ester"] = {"s": {"EC":0.15, "MA":0.30, "EA":0.30, "EP":0.25}, "salt":"LiFSI", "adds":{"FEC":3}, "desc":"三元酯熵增平衡型"}
        db["F30_Ultimate_Star"] = {"s": {"FEC":0.05, "MA":0.45, "TFEC":0.25, "BC":0.10, "DMC":0.15}, "salt":"LiFSI_LiDFOB_blend", "adds":{"DTD":1}, "desc":"v2.6 综合性能天花板"}
        return db

    def run_scan(self, T_K=243.15):
        print(f"\n[Run] 正在执行 v2.6 工业级扫描 @ -30°C...")
        results = []
        for f_id, f_data in self.formulations.items():
            # 1. MD-Solv 基础计算
            md_res = compute_delta_G_MD(f_data["s"], f_data["salt"], T_K)
            dG = md_res["delta_G_eV"]
            
            # 2. NNP 迁移学习修正 (v2.7: 动态键维耦合)
            if self.nnp:
                # 获取环境参数集
                dominant = max(f_data["s"], key=f_data["s"].get)
                feats = compute_symmetry_functions(dominant, T_K, SOLVENT_DATABASE)
                
                # 构建 v2.7 物理环境特征包
                phys_params = {
                    "kappa": np.sqrt(f_data.get("conc_M", 1.0) / 10.0), # 离子强度屏蔽
                    "diel": SOLVENT_DATABASE.get(dominant, {}).get("diel", 10.0),
                    "T_K": T_K
                }
                
                # 耦合计算: NNP 内部将自动判定 chi_eff
                dG_nnp = self.nnp.forward(feats, phys_params=phys_params)
                
                # 耦合: 40% MD + 60% NNP (包含动态纠缠修正)
                dG = 0.4 * dG + 0.6 * dG_nnp

            # 3. 成本与工业指标
            cost = self._calc_cost(f_data)
            safety = self._calc_safety_score(f_data)
            process = self._calc_process_score(f_data)
            
            # 综合评分 (50% 性能 + 20% 成本 + 15% 安全 + 15% 工艺)
            perf_score = max(0, (0.42 - dG) / 0.20)
            cost_score = max(0, (180 - cost) / 130)
            composite = 0.5 * perf_score + 0.2 * cost_score + 0.15 * safety + 0.15 * process

            results.append({
                "id": f_id, "desc": f_data["desc"], "dG": dG, "cost": cost,
                "composite": composite, "f_data": f_data
            })
        
        results.sort(key=lambda x: x["composite"], reverse=True)
        return results

    def _calc_cost(self, f_data):
        # 简化版成本计算 ¥/L
        s_cost = sum(v * SOLVENT_DATABASE.get(k, {}).get("cost", 10) for k, v in f_data["s"].items())
        salt_data = LITHIUM_SALTS.get(f_data["salt"], {"cost": 400})
        salt_cost = salt_data["cost"] * 0.12
        return (s_cost + salt_cost) * 1.1

    def _calc_safety_score(self, f_data):
        score = 0.9
        if "MA" in f_data["s"] or "MF" in f_data["s"]: score -= 0.1 # 低闪点
        if "TFEC" in f_data["s"] or "FEC" in f_data["s"]: score += 0.05 # 阻燃/成膜
        return score

    def _calc_process_score(self, f_data):
        score = 0.95
        if len(f_data["s"]) > 4: score -= 0.05 # 组分过多
        if "BC" in f_data["s"]: score -= 0.02 # 固态风险
        return score

def generate_process_sop():
    sop = """
# LFP 极低温电解液工业生产规范 (SOP v2.6)

## 1. 环境控制
- **车间环境**: 干燥房, 露点工艺温度 < -45°C。
- **气氛控制**: 高纯氩气 (99.999%), $H_2O < 10ppm$, $O_2 < 1ppm$。

## 2. 投料顺序 (Sequence of Addition)
1. **溶剂混合步**: 先投高沸点溶剂 (EC/PC), 再投低粘度共溶剂 (DMC/EMC), 最后投极低温酯类 (MA/MF/EF)。
   - *注意*: 开启夹套循环水, 维持混合液温度在 10°C - 15°C, 严禁超过 25°C 以免 MA 挥发。
2. **锂盐溶解步**: 分 3-4 批次缓慢加入锂盐 (LiFSI/LiPF6), 维持搅拌速度 150-200 rpm。
   - *注意*: 锂盐溶解为放热过程, 需严控内温 < 30°C。
3. **添加剂精调步**: 待锂盐完全溶解后, 加入 FEC/DTD/TMSP 等功能添加剂。

## 3. 后处理与储存
- **过滤**: 使用 0.22 μm 特氟龙滤芯进行精密过滤。
- **罐装**: 避光、密封、充氩保护储存。
- **保质期**: 15°C 以下储存 6 个月。
"""
    return sop

if __name__ == "__main__":
    engine = IndustrialV26Engine()
    results = engine.run_scan()
    
    print("\n" + "="*80)
    print(f"  SDQE v2.6 工业配方优化报告 (Top 30)")
    print("="*80)
    print(f"  {'排名':<4} {'配方 ID':<25} {'ΔG (eV)':<10} {'成本(¥/L)':<10} {'综合评分'}")
    print("  " + "─"*74)
    for i, r in enumerate(results[:30]):
        print(f"  {i+1:<4} {r['id']:25s} {r['dG']:<10.4f} {r['cost']:<10.1f} {r['composite']:.4f}")
    
    # 保存结果
    with open("research_output/reports/v26_industrial_30_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    # 保存 SOP
    with open("research_output/reports/V26_MANUFACTURING_SOP.md", "w", encoding="utf-8") as f:
        f.write(generate_process_sop())
    
    print(f"\n[完成] 30 种优化配方与 SOP 工艺流程已生成。")
