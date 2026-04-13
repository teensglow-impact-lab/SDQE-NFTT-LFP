"""
脉冲序列设计器 — Pulse Sequence Designer
==========================================
编写激光拉比频率 Ω(t) 和失谐 Δ(t) 曲线：
- 绝热演化：搜索低温下的最低能态（最稳脱溶剂化构型）
- 动力学猝灭：测量 Li⁺ 在缺陷位点间的相干传输概率
"""

import numpy as np
from typing import Dict, Optional, List, Tuple, Callable
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import RYDBERG_CONFIG


class PulseSequenceDesigner:
    """
    脉冲序列设计器
    
    生成用于 Rydberg 原子量子计算的激光控制序列：
    
    1. 绝热演化 (Adiabatic Evolution):
       - Ω(t): 0 → Ω_max → 0
       - Δ(t): -Δ_max → 0 → +Δ_max
       - 缓慢变化，保持系统始终处于瞬时基态
       
    2. 量子淬火 (Quantum Quench):
       - 快速改变参数，观察系统动力学响应
       - 测量 Li⁺ 传输概率与相干性
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or RYDBERG_CONFIG
        self.omega_max = self.config["omega_max_MHz"]
        self.delta_max = self.config["delta_max_MHz"]
        self.T_total = self.config["evolution_time_us"]
        self.n_steps = self.config["time_steps"]
        
        self.time_axis: Optional[np.ndarray] = None
        self.omega_profile: Optional[np.ndarray] = None
        self.delta_profile: Optional[np.ndarray] = None
        self.pulse_metadata: Dict = {}

    def design_adiabatic_sweep(self, 
                                omega_max: Optional[float] = None,
                                delta_range: Optional[Tuple[float, float]] = None,
                                T_total: Optional[float] = None,
                                ramp_fraction: Optional[float] = None
                                ) -> Dict:
        """
        设计绝热扫频序列。
        
        用于搜索基态能量构型 = Li⁺ 最稳定脱溶剂化构型。
        
        调度方案:
        Phase 1 (ramp up): Ω 从 0 线性升至 Ω_max, Δ 保持 -Δ_max
        Phase 2 (sweep):   Δ 从 -Δ_max 线性扫到 +Δ_max, Ω 保持
        Phase 3 (ramp down): Ω 线性降至 0, Δ 保持 +Δ_max
        """
        omega_max = omega_max or self.omega_max
        T_total = T_total or self.T_total
        ramp_frac = ramp_fraction or self.config["adiabatic_ramp_fraction"]
        delta_min = -self.delta_max if delta_range is None else delta_range[0]
        delta_max = self.delta_max if delta_range is None else delta_range[1]
        
        t = np.linspace(0, T_total, self.n_steps)
        omega = np.zeros_like(t)
        delta = np.zeros_like(t)
        
        t1 = T_total * ramp_frac          # Phase 1 end
        t2 = T_total * (1 - ramp_frac)    # Phase 2 end
        
        for i, ti in enumerate(t):
            if ti <= t1:
                # Phase 1: Ramp up Ω
                omega[i] = omega_max * (ti / t1)
                delta[i] = delta_min
            elif ti <= t2:
                # Phase 2: Sweep Δ
                omega[i] = omega_max
                frac = (ti - t1) / (t2 - t1)
                delta[i] = delta_min + (delta_max - delta_min) * frac
            else:
                # Phase 3: Ramp down Ω  
                omega[i] = omega_max * (1 - (ti - t2) / (T_total - t2))
                delta[i] = delta_max
        
        self.time_axis = t
        self.omega_profile = omega
        self.delta_profile = delta
        
        self.pulse_metadata = {
            "type": "adiabatic_sweep",
            "omega_max_MHz": omega_max,
            "delta_range_MHz": (delta_min, delta_max),
            "T_total_us": T_total,
            "n_steps": self.n_steps,
            "ramp_fraction": ramp_frac,
            "dt_ns": T_total * 1000 / self.n_steps,
        }
        
        print(f"[Rydberg-Pulse] 绝热扫频设计完成:")
        print(f"  Ω_max = {omega_max:.2f} MHz")
        print(f"  Δ: [{delta_min:.1f}, {delta_max:.1f}] MHz")
        print(f"  T = {T_total:.2f} μs ({self.n_steps} 步, "
              f"dt = {T_total*1000/self.n_steps:.1f} ns)")
        
        return self.pulse_metadata

    def design_quantum_quench(self,
                               omega_initial: float = 0.0,
                               omega_final: Optional[float] = None,
                               delta_initial: Optional[float] = None,
                               delta_final: float = 0.0,
                               quench_time: Optional[float] = None,
                               hold_time: Optional[float] = None
                               ) -> Dict:
        """
        设计量子淬火序列。
        
        快速改变系统参数，观察 Li⁺ 在缺陷位点间的
        相干传输动力学。
        
        调度方案:
        Phase 1 (prepare):  准备初态在 Ω=0, Δ=-Δ_max (所有原子基态)
        Phase 2 (quench):   快速打开 Ω 至 Ω_max, Δ→0
        Phase 3 (hold):     保持参数不变，让系统自由演化
        Phase 4 (readout):  关闭 Ω, 进行测量
        """
        omega_final = omega_final or self.omega_max
        delta_initial = delta_initial or (-self.delta_max)
        quench_time = quench_time or self.config["quench_ramp_time_us"]
        hold_time = hold_time or (self.T_total - 2 * quench_time)
        
        T_total = 2 * quench_time + hold_time
        t = np.linspace(0, T_total, self.n_steps)
        omega = np.zeros_like(t)
        delta = np.zeros_like(t)
        
        t_quench_end = quench_time
        t_hold_end = quench_time + hold_time
        
        for i, ti in enumerate(t):
            if ti <= t_quench_end:
                # Phase 1+2: 快速淬火
                frac = ti / quench_time if quench_time > 0 else 1.0
                omega[i] = omega_initial + (omega_final - omega_initial) * frac
                delta[i] = delta_initial + (delta_final - delta_initial) * frac
            elif ti <= t_hold_end:
                # Phase 3: 保持
                omega[i] = omega_final
                delta[i] = delta_final
            else:
                # Phase 4: 关闭读出
                frac = (ti - t_hold_end) / quench_time if quench_time > 0 else 1.0
                omega[i] = omega_final * (1 - frac)
                delta[i] = delta_final
        
        self.time_axis = t
        self.omega_profile = omega
        self.delta_profile = delta
        
        self.pulse_metadata = {
            "type": "quantum_quench",
            "omega_initial_MHz": omega_initial,
            "omega_final_MHz": omega_final,
            "delta_initial_MHz": delta_initial,
            "delta_final_MHz": delta_final,
            "quench_time_us": quench_time,
            "hold_time_us": hold_time,
            "T_total_us": T_total,
            "n_steps": self.n_steps,
        }
        
        print(f"[Rydberg-Pulse] 量子淬火设计完成:")
        print(f"  淬火: Ω {omega_initial:.1f}→{omega_final:.1f} MHz "
              f"in {quench_time*1000:.0f} ns")
        print(f"  保持: {hold_time:.2f} μs")
        
        return self.pulse_metadata

    def design_variational_ansatz(self, n_layers: int = 5,
                                   parameterized: bool = True) -> Dict:
        """
        设计变分脉冲序列 (QAOA-style)。
        
        交替施加 Ω 和 Δ 脉冲层, 参数可由经典优化器调整。
        """
        T_total = self.T_total
        t = np.linspace(0, T_total, self.n_steps)
        omega = np.zeros_like(t)
        delta = np.zeros_like(t)
        
        layer_time = T_total / (2 * n_layers)
        
        # 初始化参数
        if parameterized:
            gamma_params = np.random.uniform(0, np.pi, n_layers)
            beta_params = np.random.uniform(0, np.pi, n_layers)
        else:
            gamma_params = np.ones(n_layers) * np.pi / 4
            beta_params = np.ones(n_layers) * np.pi / 4
        
        for layer in range(n_layers):
            # 成本层 (Δ 脉冲)
            t_start = 2 * layer * layer_time
            t_end = t_start + layer_time
            mask = (t >= t_start) & (t < t_end)
            delta[mask] = self.delta_max * np.sin(gamma_params[layer])
            
            # 混合层 (Ω 脉冲)
            t_start = (2 * layer + 1) * layer_time
            t_end = t_start + layer_time
            mask = (t >= t_start) & (t < t_end)
            omega[mask] = self.omega_max * np.sin(beta_params[layer])
        
        self.time_axis = t
        self.omega_profile = omega
        self.delta_profile = delta
        
        self.pulse_metadata = {
            "type": "variational_ansatz",
            "n_layers": n_layers,
            "gamma_params": gamma_params.tolist(),
            "beta_params": beta_params.tolist(),
            "T_total_us": T_total,
        }
        
        print(f"[Rydberg-Pulse] 变分脉冲设计: {n_layers} 层 QAOA")
        return self.pulse_metadata

    def get_pulse_sequence(self) -> Dict:
        """返回完整的脉冲序列数据"""
        return {
            "time_us": self.time_axis,
            "omega_MHz": self.omega_profile,
            "delta_MHz": self.delta_profile,
            "metadata": self.pulse_metadata,
        }

    def export_for_hardware(self) -> Dict:
        """
        导出硬件兼容格式。
        转换为离散时间步序列，适配 Pulser / QuEra 格式。
        """
        if self.time_axis is None:
            raise ValueError("请先设计脉冲序列")
        
        dt_ns = (self.time_axis[1] - self.time_axis[0]) * 1000  # μs → ns
        
        # 量化到 4 ns 时间分辨率 (QuEra 硬件)
        dt_quantized = max(4.0, round(dt_ns / 4) * 4)
        
        # 重采样
        n_hw_steps = int(self.T_total * 1000 / dt_quantized)
        t_hw = np.arange(n_hw_steps) * dt_quantized / 1000  # ns → μs
        
        omega_hw = np.interp(t_hw, self.time_axis, self.omega_profile)
        delta_hw = np.interp(t_hw, self.time_axis, self.delta_profile)
        
        # 限幅
        omega_hw = np.clip(omega_hw, 0, self.omega_max)
        delta_hw = np.clip(delta_hw, -self.delta_max, self.delta_max)
        
        hw_sequence = {
            "format": "rydberg_pulse_v1",
            "n_steps": n_hw_steps,
            "dt_ns": dt_quantized,
            "omega_MHz": omega_hw.tolist(),
            "delta_MHz": delta_hw.tolist(),
            "metadata": self.pulse_metadata,
        }
        
        print(f"[Rydberg-Pulse] 硬件导出: {n_hw_steps} 步, dt={dt_quantized:.0f} ns")
        return hw_sequence
