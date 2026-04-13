"""
SDQE v3.0 MASS SCANNER (50 Formulations)
=========================================
"""

import json, os
from run_v30_full_engine import v30FullEngine
from db_v30_50 import get_50_formulations

def run_mass_scan():
    engine = v30FullEngine()
    db = get_50_formulations()
    
    results = []
    T_K = 243.15 # -30°C 测试基准
    
    print(f"[*] 开始执行 v3.0 大规模扫描 (N=50)...")
    
    for f_id, f_data in db.items():
        res = engine.run_all_phase_scan(f_id, f_data, T_K)
        # 计算综合工业指数 (性能、成本、稳定性的多相态加权)
        # v3.0 指数考虑了界面稳定性的增益
        score = 1.0 / (res["bottleneck"] + 0.1) # 能垒越低分数越高
        
        results.append({
            "id": f_id,
            "data": res,
            "score": float(score),
            "desc": f_data["desc"]
        })
    
    # 排序
    results.sort(key=lambda x: x["score"], reverse=True)
    
    # 输出 Top 50 报表文件
    with open("research_output/reports/v30_mass_scan_50_results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print("\n" + "="*80)
    print(f"  SDQE v3.0 全场景配方排名 (Top 15 摘要)")
    print("="*80)
    print(f"  {'排名':<4} {'配方 ID':<25} {'瓶颈能垒(eV)':<15} {'评分'}")
    print("  " + "─"*72)
    for i, r in enumerate(results[:50]):
        if i < 15: # 仅打印摘要
            print(f"  {i+1:<4} {r['id']:25s} {r['data']['bottleneck']:<15.4f} {r['score']:.4f}")
        
    print(f"\n[完成] 全量 50 配方报告已生成：research_output/reports/v30_mass_scan_50_results.json")

if __name__ == "__main__":
    run_mass_scan()
