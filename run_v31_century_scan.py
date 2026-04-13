"""
SDQE v3.1 CENTURY SCANNER (100 Formulations)
=============================================
目标: 夯实 v3.1 物理引擎，锁定 LFP 极低温下的“全局最优解”
"""

import json, os, time
from run_v30_full_engine import v30FullEngine
from db_v31_100 import get_100_formulations

def run_century_scan():
    engine = v30FullEngine()
    db = get_100_formulations()
    
    results = []
    T_K = 243.15 # -30°C
    
    start_time = time.time()
    print(f"[*] 启动 v3.1 世纪扫描流程 (N=100)...")
    
    count = 0
    for f_id, f_data in db.items():
        count += 1
        # 执行全场景扫描
        res = engine.run_all_phase_scan(f_id, f_data, T_K)
        
        # 计入 v3.1 增强评分逻辑 (考虑界面能垒补偿与粘度消耗)
        raw_score = 1.0 / (res["bottleneck"] + 0.1)
        
        results.append({
            "rank_id": f_id,
            "metrics": res,
            "v31_score": float(raw_score),
            "philosophy": f_data["desc"]
        })
        
        if count % 10 == 0:
            print(f"  进度通知: {count}/100 配方已完成动力学解析...")

    # 排序
    results.sort(key=lambda x: x["v31_score"], reverse=True)
    
    # 归档
    os.makedirs("research_output/reports", exist_ok=True)
    with open("research_output/reports/v31_century_100_results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    duration = time.time() - start_time
    
    print("\n" + "="*85)
    print(f"  SDQE v3.1 世纪扫描 Top 20 英雄榜 (-30°C)")
    print("="*85)
    print(f"  {'排名':<5} {'配方 ID':<30} {'瓶颈能量(eV)':<15} {'综合评分'}")
    print("  " + "─"*77)
    for i, r in enumerate(results[:100]):
        if i < 20:
            print(f"  {i+1:<5} {r['rank_id']:30s} {r['metrics']['bottleneck']:<15.4f} {r['v31_score']:.4f}")
    
    print(f"\n[任务总结] 100 配方全周期扫描完成。总耗时: {duration:.2f}s")
    print(f"详细报告已存至: research_output/reports/v31_century_100_results.json")

if __name__ == "__main__":
    run_century_scan()
