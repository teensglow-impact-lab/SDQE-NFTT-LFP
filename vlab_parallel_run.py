"""
Virtual Lab Validation Phase Launcher — 虚拟实验室验证阶段启动器
==============================================================
执行大规模、多参数、高并行的量子仿真验证。
"""

import sys, os
sys.path.insert(0, os.getcwd())

from vlab.manager import VirtualLabManager

def main():
    print("\n" + "#"*80)
    print("#  SDQE-NFTT-HQE 虚拟实验室大规模验证阶段 (Virtual Lab Validation)")
    print("#"*80 + "\n")

    # 初始化管理器 (自动检测 CPU 核心)
    vlab = VirtualLabManager()
    
    # 阶段 1: 批处理配置 (2 种配方 × 3 个温度点 × 2 次重复 = 12 次模拟)
    # 为了演示速度，这里将重复次数设为 2
    temperatures = [253.15, 243.15, 233.15] # -20, -30, -40 °C
    formulations = [
        {"name": "Standard_EC_DMC", "desc": "基准电解液 (1:1)"},
        {"name": "HighPerf_EA_MA_LiFSI", "desc": "高保真极低温配方"}
    ]
    
    tasks = vlab.setup_batch(
        temperatures=temperatures,
        formulations=formulations,
        n_seeds=2 # 统计稳定性验证
    )
    
    # 阶段 2-5: 并行执行与频谱分析
    # 注意：在本地环境下，这将启动多进程
    results = vlab.run_parallel_validation(tasks)
    
    # 阶段 6: 稳定性分析与数据聚合
    print("\n" + "─"*50)
    print("  正在执行阶段 6: 批处理稳定性分析 (Stability Analysis)")
    print("─"*50)
    summary = vlab.analyze_stability()
    
    # 打印简要总结
    print(f"\n  [统计摘要]")
    for s in summary.get("batch_summary", []):
        print(f"    • 配方: {s['formulation']:20s} | T: {s['temperature_K']-273.15:4.0f}°C | "
              f"ΔG: {s['energy_barrier_mean']:.4f}±{s['energy_barrier_std']:.4f} eV | "
              f"隧穿率: {s['transport_prob_mean']:.2%} | 置信度: {s['confidence_score']:.2%}")

    # 阶段 7: 签发验证证书
    print("\n" + "─"*50)
    print("  正在执行阶段 7: 签发虚拟实验室验证证书 (Certification)")
    print("─"*50)
    cert_path = vlab.generate_validation_certificate(summary)
    
    print("\n" + "#"*80)
    print(f"#  大规模并行仿真验证完成。证书已生成于: {cert_path}")
    print("#"*80 + "\n")

if __name__ == "__main__":
    main()
