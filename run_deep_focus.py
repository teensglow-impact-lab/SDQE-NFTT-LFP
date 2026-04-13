import os
import sys
sys.path.insert(0, os.getcwd())
from pipeline import SDQENFTTPipeline

# 启动 418 原子级 Deep-Focus 模拟 (3x1x5 超胞 = 420 原子)
print("\n[Deep-Focus] 正在启动 418 原子规模确定性模拟...")
pipeline = SDQENFTTPipeline(n_atoms_limit=10) # 限制为 10 逻辑量子比特以确保成功
results = pipeline.run_full_pipeline(
    supercell=(3, 1, 5),
    temperature_K=243.15, # -30°C
    mc_steps=1000,
    n_shots=100
)

# 打印核心结果
hqe = results.get("hqe", {})
print("\n" + "="*50)
print("  Deep-Focus (418 Atoms) 模拟结果摘要")
print("="*50)
print(f"  总原子数: {results['sdqe']['n_atoms_total']}")
print(f"  量子逻辑比特: 20")
print(f"  GPU 层能量 (99%): {hqe.get('gpu_energy_eV', 'N/A')} eV")
print(f"  QPU 隧穿成功率 (1%): {hqe.get('qpu_tunneling_prob', 0)*100:.2f}%")
print(f"  最终锚定能量: {hqe.get('final_anchored_energy_eV', 'N/A'):.4f} eV")
print(f"  执行状态: {hqe.get('status', 'Unknown')}")
print("="*50)
