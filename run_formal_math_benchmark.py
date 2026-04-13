import jax.numpy as jnp
from sdqe.pulser_v2_core import formal_engine
import json
import numpy as np

def run_formal_benchmark():
    print(">>> 启动 SDQS-Pulser V2 公式实战演算 (Formal Math Drive)")
    
    n = 45 # 45 原子深聚焦
    # 1. 模拟化学哈密顿量 (从 DFT 数据映射)
    rng = np.random.default_rng(42)
    h_chem_np = rng.random((n, n))
    h_chem = jnp.array((h_chem_np + h_chem_np.T) / 2.0) # 保持厄米性
    
    positions = jnp.array(rng.random((n, 3)) * 10.0) # 10A 空间
    weights = jnp.ones((n, n))
    
    # 2. 执行公式 3.1: 残差计算
    epsilon = formal_engine.compute_mapping_residual(h_chem, positions, weights)
    print(f"[MATH 3.1] 初始拓扑映射残差 epsilon: {epsilon:.6f}")
    
    # 3. 执行公式 3.2: 纹理切分 (SVD)
    # 模拟波函数矩阵
    wave_matrix = jnp.array(rng.random((n, n)))
    s_vn, lambdas = formal_engine.nftt_schmidt_analysis(wave_matrix)
    print(f"[MATH 3.2] 识别局部纠缠熵 S_vN: {s_vn:.6f}")
    print(f"           前 3 位施密特权重 lambda_k^2: {lambdas[:3]}")
    
    # 4. 执行公式 3.3: 脉冲演化
    chi_init_np = rng.random(n) + 1j * rng.random(n)
    chi_init = jnp.array(chi_init_np)
    chi_init /= jnp.linalg.norm(chi_init) # 归一化
    
    h_int = jnp.array(rng.random((n, n)) * 0.1)
    # 在 T = -40°C 下运行脉冲
    chi_next = formal_engine.pulse_evolution_step(chi_init, omega=1.5, delta=35.0, h_int=h_int, dt=0.01)
    
    survival_prob = jnp.linalg.norm(chi_next)**2
    print(f"[MATH 3.3] 脉冲演化后存活概率 (Coherence): {survival_prob:.6f}")

    # 保存日志
    log = {
        "isomorphism_residual_epsilon": float(epsilon),
        "entanglement_entropy_svn": float(s_vn),
        "schmidt_weights_top3": [float(x) for x in lambdas[:3]],
        "coherence_after_pulse": float(survival_prob)
    }
    
    with open('research_output/data/formal_math_run_results.json', 'w') as f:
        json.dump(log, f, indent=2)
    
    print("\n>>> 公式演算完成！结果已存入 formal_math_run_results.json")

if __name__ == "__main__":
    run_formal_benchmark()
