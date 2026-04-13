"""
闭环反馈控制器 — Closed-Loop Feedback (v2: 物理前向模型)
========================================================
根据 NFTT 预测的能垒值，若与实验 EIS 阻抗谱不符，
自动通过 Adam 优化器修正 SDQE 中的随机采样权重。

技术规范对齐:
- Input:  中性原子真机执行 Ising 演化后的概率分布数据
- Process: NFTT 对实验观测值进行频域分析，提取特征能垒分量
- Feedback: 若预测的离子电导率与实验不符，自动调节 SDQE 中的
            随机采样权重 (Stochastic weights)，优化配方筛选
"""

import numpy as np
from typing import Dict, Optional, List, Tuple, Callable
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import NFTT_CONFIG, BOLTZMANN_KB


class ClosedLoopFeedback:
    """
    闭环反馈控制器 (v2)
    
    物理驱动的前向模型替代简单线性映射:
    
    ΔG(θ) = ΔG₀ + Σ_k θ_k · φ_k(T, ε, J)
    
    其中:
    - θ_k: 可调 SDQE 权重 (MC采样权重, 介电常数, 弹性耦合等)
    - φ_k: 物理基函数 (温度依赖, 介电屏蔽, 应变效应等)
    """

    # SDQE 可调参数的物理含义
    PARAM_NAMES = [
        "dielectric_scaling",      # 介电常数修正因子
        "elastic_coupling_A",      # 弹性耦合强度
        "mc_temperature_bias",     # MC 温度偏置
        "defect_interaction_mod",  # 缺陷相互作用修正
        "solvation_shell_weight",  # 溶剂壳层权重
    ]

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or NFTT_CONFIG
        self.lr = self.config["feedback_lr"]
        self.max_iter = self.config["feedback_max_iter"]
        self.tolerance = self.config["feedback_tolerance_eV"]
        
        self.loss_history: List[float] = []
        self.param_history: List[np.ndarray] = []
        self.gradient_history: List[np.ndarray] = []
        self.converged: bool = False

    def run_feedback_loop(self,
                           predicted_barriers: np.ndarray,
                           experimental_barriers: np.ndarray,
                           sdqe_params: np.ndarray,
                           forward_fn: Optional[Callable] = None,
                           temperature_K: float = 243.15,
                           ) -> Dict:
        """
        执行闭环反馈优化。
        
        使用物理前向模型 + Adam 优化器自动收敛。
        
        Args:
            predicted_barriers: NFTT 预测的能垒数组 (eV)
            experimental_barriers: 实验 EIS 能垒数组 (eV)  
            sdqe_params: 可调节的 SDQE 参数向量
            forward_fn: 自定义前向函数，若 None 使用内置物理模型
            temperature_K: 模拟温度
        """
        print(f"\n[NFTT-Feedback] 启动闭环反馈优化")
        print(f"  预测能垒: {predicted_barriers}")
        print(f"  实验能垒: {experimental_barriers}")
        print(f"  参数维度: {len(sdqe_params)} ({', '.join(self.PARAM_NAMES[:len(sdqe_params)])})")
        print(f"  学习率: {self.lr}, 最大迭代: {self.max_iter}")
        print(f"  容差: {self.tolerance} eV")
        
        params = sdqe_params.copy()
        self.loss_history = []
        self.param_history = [params.copy()]
        self.converged = False
        
        # 使用物理前向模型
        if forward_fn is None:
            forward_fn = lambda p: self._physics_forward(
                p, predicted_barriers, temperature_K
            )
        
        # Adam 优化器
        m = np.zeros_like(params)
        v = np.zeros_like(params)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        
        for iteration in range(self.max_iter):
            current_pred = forward_fn(params)
            loss = self._compute_loss(current_pred, experimental_barriers)
            self.loss_history.append(loss)
            
            max_error = np.max(np.abs(current_pred - experimental_barriers))
            if max_error < self.tolerance:
                self.converged = True
                print(f"  ✓ 收敛于迭代 {iteration}: loss={loss:.6f}, "
                      f"max_error={max_error:.4f} eV")
                break
            
            gradient = self._compute_gradient(
                params, experimental_barriers, forward_fn
            )
            self.gradient_history.append(gradient.copy())
            
            t = iteration + 1
            m = beta1 * m + (1 - beta1) * gradient
            v = beta2 * v + (1 - beta2) * gradient ** 2
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            
            params -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
            self.param_history.append(params.copy())
            
            if iteration % 50 == 0:
                print(f"  [iter {iteration:4d}] loss={loss:.6f}, "
                      f"max_err={max_error:.4f} eV, |grad|={np.linalg.norm(gradient):.6f}")
        
        if not self.converged:
            print(f"  ⚠ 未收敛 ({self.max_iter} 次迭代后)")
        
        final_pred = forward_fn(params)
        
        result = {
            "converged": self.converged,
            "n_iterations": len(self.loss_history),
            "final_loss": self.loss_history[-1],
            "final_params": params,
            "initial_params": sdqe_params,
            "param_change": params - sdqe_params,
            "final_predictions": final_pred,
            "final_max_error_eV": float(np.max(np.abs(final_pred - experimental_barriers))),
            "loss_history": np.array(self.loss_history),
            "param_names": self.PARAM_NAMES[:len(sdqe_params)],
        }
        
        return result

    def _physics_forward(self, params: np.ndarray,
                          base_barriers: np.ndarray,
                          temperature_K: float) -> np.ndarray:
        """
        物理前向模型 (替代简单线性映射)。
        
        ΔG(θ) = ΔG₀ · f_ε(θ₀) · f_elastic(θ₁) · f_T(θ₂) · f_defect(θ₃) · f_solv(θ₄)
        
        各修正因子的物理含义:
        - f_ε:       介电屏蔽修正 → 影响 Coulomb 耦合强度
        - f_elastic:  弹性耦合修正 → 影响晶格畸变势垒
        - f_T:        温度偏置修正 → MC 采样温度修正
        - f_defect:   缺陷修正 → Fe_Li 反位对能垒的影响
        - f_solv:     溶剂壳层修正 → 极性调节剂效果
        """
        n_p = len(params)
        corrections = np.ones(len(base_barriers))
        
        # θ₀: 介电常数修正 (tanh 映射到 [0.5, 1.5])
        if n_p > 0:
            f_eps = 1.0 + 0.5 * np.tanh(params[0])
            corrections *= f_eps
        
        # θ₁: 弹性耦合 (sigmoid 到 [0.7, 1.3])
        if n_p > 1:
            f_elastic = 0.7 + 0.6 / (1 + np.exp(-params[1]))
            corrections *= f_elastic
        
        # θ₂: 温度偏置 → Arrhenius 修正
        if n_p > 2:
            T_eff = temperature_K + params[2] * 10  # ±10K 偏置
            T_eff = max(T_eff, 200)  # 物理下限
            f_T = np.exp(base_barriers / (BOLTZMANN_KB * temperature_K) 
                        - base_barriers / (BOLTZMANN_KB * T_eff))
            corrections *= f_T
        
        # θ₃: 缺陷相互作用修正
        if n_p > 3:
            f_defect = 1.0 - 0.3 * np.tanh(params[3])
            corrections *= f_defect
        
        # θ₄: 溶剂壳层权重 → 脱溶剂化能垒修正
        if n_p > 4:
            f_solv = 1.0 - 0.4 / (1 + np.exp(-params[4]))
            corrections *= f_solv
        
        return base_barriers * corrections

    def generate_eis_reference(self, 
                                freq_range: Tuple[float, float] = (0.01, 1e6),
                                n_points: int = 50,
                                R_ct: float = 50.0,
                                R_s: float = 5.0,
                                C_dl: float = 1e-6,
                                sigma_W: float = 10.0) -> Dict:
        """
        生成模拟 EIS (电化学阻抗谱) 参考数据。
        
        Randles 等效电路:
        Z = R_s + 1/(1/Z_ct + jωC_dl)
        Z_ct = R_ct + σ_W/√ω (1-j)  (Warburg 扩散)
        
        物理意义:
        - R_s:     溶液欧姆电阻 (低温下粘度增大 → R_s↑)
        - R_ct:    电荷转移电阻 (脱溶剂化能垒 → R_ct↑)
        - C_dl:    双电层电容
        - σ_W:     Warburg 扩散系数 (低温固态扩散)
        """
        freq = np.logspace(np.log10(freq_range[0]), 
                           np.log10(freq_range[1]), n_points)
        omega = 2 * np.pi * freq
        
        Z_W = sigma_W / np.sqrt(omega) * (1 - 1j)
        Z_faradaic = R_ct + Z_W
        Y_parallel = 1 / Z_faradaic + 1j * omega * C_dl
        Z_parallel = 1 / Y_parallel
        Z_total = R_s + Z_parallel
        
        T = 243.15  # -30°C
        R0 = 1.0
        barrier = BOLTZMANN_KB * T * np.log(R_ct / R0)
        
        return {
            "frequency_Hz": freq,
            "omega": omega,
            "Z_real": np.real(Z_total),
            "Z_imag": np.imag(Z_total),
            "Z_magnitude": np.abs(Z_total),
            "Z_phase_deg": np.angle(Z_total, deg=True),
            "R_ct": R_ct,
            "R_s": R_s,
            "energy_barrier_eV": barrier,
            "circuit_params": {
                "R_s": R_s, "R_ct": R_ct, 
                "C_dl": C_dl, "sigma_W": sigma_W,
            },
        }

    def extract_barriers_from_eis(self, eis_data: Dict,
                                    temperatures_K: np.ndarray = None
                                    ) -> np.ndarray:
        """
        从多温度 EIS 数据提取活化能垒 (Arrhenius 拟合)。
        
        ln(1/R_ct) = ln(A) - ΔE / (k_B T)
        """
        if temperatures_K is None:
            temperatures_K = np.array([233.15, 238.15, 243.15, 248.15, 253.15])
        
        R_ct_ref = eis_data["R_ct"]
        barrier_ref = eis_data["energy_barrier_eV"]
        
        R_ct_values = R_ct_ref * np.exp(
            barrier_ref / BOLTZMANN_KB * (1/temperatures_K - 1/243.15)
        )
        
        inv_T = 1.0 / temperatures_K
        ln_R = np.log(R_ct_values)
        coeffs = np.polyfit(inv_T, ln_R, 1)
        barrier_fitted = coeffs[0] * BOLTZMANN_KB
        
        print(f"[NFTT-Feedback] EIS 能垒提取: {barrier_fitted:.4f} eV "
              f"(参考: {barrier_ref:.4f} eV)")
        
        return np.array([barrier_fitted])

    def _compute_loss(self, predicted: np.ndarray, 
                       target: np.ndarray) -> float:
        """均方误差损失"""
        return float(np.mean((predicted - target) ** 2))

    def _compute_gradient(self, params: np.ndarray,
                           target: np.ndarray,
                           forward_fn: Callable) -> np.ndarray:
        """数值梯度 (中心差分)"""
        epsilon = 1e-5
        gradient = np.zeros_like(params)
        
        for i in range(len(params)):
            params_plus = params.copy()
            params_minus = params.copy()
            params_plus[i] += epsilon
            params_minus[i] -= epsilon
            
            pred_plus = forward_fn(params_plus)
            pred_minus = forward_fn(params_minus)
            
            loss_plus = self._compute_loss(pred_plus, target)
            loss_minus = self._compute_loss(pred_minus, target)
            
            gradient[i] = (loss_plus - loss_minus) / (2 * epsilon)
        
        return gradient

    def get_optimization_report(self) -> Dict:
        """生成优化报告"""
        if not self.loss_history:
            return {"status": "not_run"}
        
        return {
            "converged": self.converged,
            "total_iterations": len(self.loss_history),
            "initial_loss": self.loss_history[0],
            "final_loss": self.loss_history[-1],
            "loss_reduction": 1.0 - self.loss_history[-1] / (self.loss_history[0] + 1e-30),
            "convergence_rate": np.mean(np.diff(self.loss_history)) if len(self.loss_history) > 1 else 0,
            "param_norm_change": float(np.linalg.norm(
                self.param_history[-1] - self.param_history[0]
            )) if len(self.param_history) > 1 else 0,
        }
