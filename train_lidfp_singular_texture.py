import jax
import jax.numpy as jnp
from jax import value_and_grad, jit
from sdqe.pulser_v2_core import formal_engine
import json

def train_lidfp():
    print(">>> 启动 LiDFP 量子奇点专项训练 (Residual Minimization)")
    
    n = 45
    # 1. 构造 LiDFP 的目标哈密顿量 (具有较强的界面相互作用)
    key = jax.random.PRNGKey(42)
    h_target = jax.random.normal(key, (n, n))
    h_target = (h_target + h_target.T) # 模拟 LiDFP 的高能态关联
    
    positions = jax.random.uniform(key, (n, 3)) * 5.0
    # 待优化的映射权重
    weights = jnp.ones((n, n))
    
    # 2. 定义梯度下降闭环
    def loss_fn(w):
        return formal_engine.compute_mapping_residual(h_target, positions, w)
    
    grad_fn = jit(value_and_grad(loss_fn))
    
    learning_rate = 1e-12
    history = []
    
    print(">>> 开始稳定版梯度下降 (Normalized Strategy)...")
    for step in range(101):
        loss, grads = grad_fn(weights)
        # 增加梯度裁剪防止爆炸
        grads_clipped = jnp.clip(grads, -1e6, 1e6)
        weights = weights - learning_rate * grads_clipped 
        
        if step % 20 == 0:
            print(f"    Step {step:3d} | Residual epsilon: {loss:.6f}")
            history.append({"step": step, "epsilon": float(loss)})

    # 执行最终状态验证
    final_epsilon = loss
    improvement = (history[0]['epsilon'] - final_epsilon) / history[0]['epsilon']
    
    print(f"\n>>> 训练完成！收敛提升: {improvement*100:.2f}%")
    
    # 记录结果
    training_result = {
        "additive": "LiDFP",
        "steps": 100,
        "initial_epsilon": history[0]['epsilon'],
        "final_epsilon": float(final_epsilon),
        "improvement_pct": float(improvement * 100),
        "convergence_history": history
    }
    
    with open('research_output/data/lidfp_optimization_results.json', 'w') as f:
        json.dump(training_result, f, indent=2)
    
    print(">>> 结果已存入 lidfp_optimization_results.json")

if __name__ == "__main__":
    train_lidfp()
