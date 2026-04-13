"""
神经频率分析器 — Neural Frequency Analyzer
=============================================
基于 RNN/Transformer 的频率提取层，
从演化轨迹中识别与离子电导率、界面阻抗相关的
特定能垒震荡频率。
"""

import numpy as np
from typing import Dict, Optional, List, Tuple
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import NFTT_CONFIG


class AttentionHead:
    """简化的自注意力头 (纯 NumPy 实现)"""
    
    def __init__(self, d_model: int, d_head: int, seed: int = 42):
        rng = np.random.RandomState(seed)
        scale = 1.0 / np.sqrt(d_head)
        self.W_q = rng.randn(d_model, d_head) * scale
        self.W_k = rng.randn(d_model, d_head) * scale
        self.W_v = rng.randn(d_model, d_head) * scale
        self.d_head = d_head
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        X: (T, d_model) → (T, d_head)
        """
        Q = X @ self.W_q
        K = X @ self.W_k
        V = X @ self.W_v
        
        scores = (Q @ K.T) / np.sqrt(self.d_head)
        attn = self._softmax(scores)
        return attn @ V
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e_x = np.exp(x - x.max(axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)


class TransformerFrequencyLayer:
    """
    Transformer 频率提取层
    
    使用多头自注意力机制从时间序列中
    提取多尺度频率特征。
    """
    
    def __init__(self, d_model: int = 256, n_heads: int = 8, 
                 seed: int = 42):
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        
        self.heads = [
            AttentionHead(d_model, self.d_head, seed=seed + i)
            for i in range(n_heads)
        ]
        
        rng = np.random.RandomState(seed + 100)
        self.W_o = rng.randn(d_model, d_model) / np.sqrt(d_model)
        
        # LayerNorm 参数
        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        X: (T, d_model) → (T, d_model)
        """
        # Multi-head attention
        head_outputs = [head.forward(X) for head in self.heads]
        concatenated = np.concatenate(head_outputs, axis=-1)
        attn_output = concatenated @ self.W_o
        
        # Residual + LayerNorm
        X = self._layer_norm(X + attn_output)
        return X
    
    def _layer_norm(self, X: np.ndarray) -> np.ndarray:
        mean = X.mean(axis=-1, keepdims=True)
        std = X.std(axis=-1, keepdims=True) + 1e-6
        return self.gamma * (X - mean) / std + self.beta


class NeuralFrequencyAnalyzer:
    """
    神经频率分析引擎
    
    核心功能:
    1. 对量子演化轨迹执行多分辨率频率分析
    2. 使用 Transformer 层提取特征频率
    3. 识别与离子电导率/界面阻抗相关的能垒震荡频率
    
    物理意义:
    - 低频模式 → 离子扩散相关
    - 中频模式 → 界面电荷转移
    - 高频模式 → 溶剂化层重组
    """

    # 频率窗口定义 (MHz)
    FREQUENCY_WINDOWS = {
        "ionic_diffusion": (0.01, 0.5),     # 离子扩散
        "charge_transfer": (0.5, 5.0),      # 电荷转移
        "solvation_dynamics": (5.0, 50.0),  # 溶剂化动力学
        "vibrational": (50.0, 500.0),       # 振动模式
    }

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or NFTT_CONFIG
        self.hidden_dim = self.config["hidden_dim"]
        self.n_layers = self.config["num_layers"]
        self.n_heads = self.config["num_heads"]
        
        # 构建 Transformer 层
        self.layers = [
            TransformerFrequencyLayer(self.hidden_dim, self.n_heads, seed=42 + i)
            for i in range(self.n_layers)
        ]
        
        # 频率分析结果
        self.extracted_frequencies: List[Dict] = []
        self.spectral_features: Optional[np.ndarray] = None

    def analyze_trajectory(self, trajectory: np.ndarray,
                            dt_us: float = 0.004) -> Dict:
        """
        对量子演化轨迹进行频率分析。
        
        Args:
            trajectory: (T, N_features) 时间序列数据
                       可以是位点占据数、能量、纠缠熵等
            dt_us: 时间步长 (μs)
            
        Returns:
            频率分析结果
        """
        T, N = trajectory.shape
        fs = 1.0 / dt_us  # 采样频率 (MHz)
        
        print(f"[NFTT-Freq] 轨迹分析: {T} 步 × {N} 特征, fs={fs:.1f} MHz")
        
        # ================================================
        # Step 1: 多通道 FFT 频率提取
        # ================================================
        freq_axis = np.fft.rfftfreq(T, d=dt_us)  # MHz
        all_spectra = []
        
        for ch in range(N):
            signal = trajectory[:, ch]
            # 去趋势
            signal = signal - np.polyval(np.polyfit(np.arange(T), signal, 1), 
                                          np.arange(T))
            # Hanning 窗
            windowed = signal * np.hanning(T)
            # FFT
            spectrum = np.abs(np.fft.rfft(windowed)) ** 2
            spectrum /= (spectrum.sum() + 1e-30)
            all_spectra.append(spectrum)
        
        spectra_matrix = np.array(all_spectra)  # (N, F)
        
        # ================================================
        # Step 2: Transformer 频率特征提取
        # ================================================
        # 将轨迹嵌入到 hidden_dim 维
        rng = np.random.RandomState(42)
        embedding = rng.randn(N, self.hidden_dim) / np.sqrt(self.hidden_dim)
        
        # 投影: (T, N) @ (N, hidden_dim) → (T, hidden_dim)
        X = trajectory @ embedding
        
        # 添加位置编码
        X = X + self._positional_encoding(T, self.hidden_dim)
        
        # 通过 Transformer 层
        for layer in self.layers:
            X = layer.forward(X)
        
        self.spectral_features = X
        
        # ================================================
        # Step 3: 频率峰值识别
        # ================================================
        self.extracted_frequencies = []
        avg_spectrum = spectra_matrix.mean(axis=0)
        
        # 寻峰
        peaks = self._find_peaks(avg_spectrum, freq_axis)
        
        for peak in peaks:
            freq = peak["frequency_MHz"]
            window = self._classify_frequency(freq)
            
            self.extracted_frequencies.append({
                "frequency_MHz": freq,
                "power": peak["power"],
                "window": window,
                "energy_barrier_eV": self._freq_to_energy_barrier(freq),
            })
        
        # ================================================
        # Step 4: 物理量提取
        # ================================================
        ionic_conductivity = self._estimate_ionic_conductivity(peaks, dt_us)
        interface_impedance = self._estimate_interface_impedance(peaks)
        
        result = {
            "frequency_axis_MHz": freq_axis,
            "power_spectra": spectra_matrix,
            "average_spectrum": avg_spectrum,
            "peaks": self.extracted_frequencies,
            "n_peaks": len(self.extracted_frequencies),
            "transformer_features": X,
            "ionic_conductivity_estimate": ionic_conductivity,
            "interface_impedance_estimate": interface_impedance,
            "dt_us": dt_us,
            "sampling_freq_MHz": fs,
        }
        
        print(f"[NFTT-Freq] 分析完成: {len(peaks)} 个频率峰")
        for p in self.extracted_frequencies[:5]:
            print(f"  f={p['frequency_MHz']:.4f} MHz → "
                  f"ΔE={p['energy_barrier_eV']:.4f} eV ({p['window']})")
        
        return result

    def extract_energy_barriers(self) -> List[Dict]:
        """
        从特征频率提取能垒高度。
        
        能垒 ← Kramers 逃逸率:
        f = f₀ · exp(-ΔE / k_B T)
        → ΔE = k_B T · ln(f₀ / f)
        """
        barriers = []
        for peak in self.extracted_frequencies:
            barriers.append({
                "barrier_eV": peak["energy_barrier_eV"],
                "source_frequency_MHz": peak["frequency_MHz"],
                "process": peak["window"],
                "power": peak["power"],
            })
        
        # 按能垒高度排序
        barriers.sort(key=lambda x: x["barrier_eV"])
        return barriers

    def _positional_encoding(self, T: int, d_model: int) -> np.ndarray:
        """正弦位置编码"""
        PE = np.zeros((T, d_model))
        positions = np.arange(T)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        
        PE[:, 0::2] = np.sin(positions * div_term)
        PE[:, 1::2] = np.cos(positions * div_term[:d_model // 2])
        
        return PE

    def _find_peaks(self, spectrum: np.ndarray, 
                     freq_axis: np.ndarray,
                     min_prominence: float = 0.005) -> List[Dict]:
        """寻找频谱峰值"""
        peaks = []
        n = len(spectrum)
        
        for i in range(1, n - 1):
            if spectrum[i] > spectrum[i-1] and spectrum[i] > spectrum[i+1]:
                # 计算突出度
                left_min = min(spectrum[max(0, i-10):i])
                right_min = min(spectrum[i+1:min(n, i+11)])
                prominence = spectrum[i] - max(left_min, right_min)
                
                if prominence > min_prominence:
                    peaks.append({
                        "frequency_MHz": float(freq_axis[i]),
                        "power": float(spectrum[i]),
                        "prominence": float(prominence),
                        "index": i,
                    })
        
        # 按功率排序
        peaks.sort(key=lambda x: x["power"], reverse=True)
        return peaks[:20]  # 最多 20 个峰

    def _classify_frequency(self, freq_MHz: float) -> str:
        """将频率分类到物理窗口"""
        for window, (fmin, fmax) in self.FREQUENCY_WINDOWS.items():
            if fmin <= freq_MHz < fmax:
                return window
        return "unclassified"

    def _freq_to_energy_barrier(self, freq_MHz: float,
                                 temperature_K: float = 243.15) -> float:
        """
        频率 → 能垒 (Kramers 逃逸率近似)
        
        f = f₀ · exp(-ΔE / k_B T)
        ΔE = k_B T · ln(f₀ / f)
        
        f₀ ~ 10 THz (典型尝试频率)
        """
        from config import BOLTZMANN_KB
        
        f0_MHz = 1e7  # 10 THz in MHz
        if freq_MHz <= 0:
            return 0.0
        
        barrier = BOLTZMANN_KB * temperature_K * np.log(f0_MHz / freq_MHz)
        return max(barrier, 0.0)

    def _estimate_ionic_conductivity(self, peaks: List[Dict],
                                      dt_us: float) -> float:
        """
        从扩散频率估算离子电导率 (S/cm)
        
        σ = n·q²·D / (k_B·T)
        D ≈ f_diff · a² (a = 跳跃距离)
        """
        from config import BOLTZMANN_KB, ELECTRON_CHARGE
        
        diff_peaks = [p for p in peaks 
                     if self._classify_frequency(p["frequency_MHz"]) == "ionic_diffusion"]
        
        if not diff_peaks:
            return 0.0
        
        f_diff = diff_peaks[0]["frequency_MHz"] * 1e6  # MHz → Hz
        a = 3.0e-10     # 跳跃距离 ~3 Å
        n_carrier = 1e28  # 载流子浓度 (m⁻³)
        T = 243.15       # K
        q = ELECTRON_CHARGE
        kB = BOLTZMANN_KB * ELECTRON_CHARGE  # eV/K → J/K
        
        D = f_diff * a ** 2
        sigma = n_carrier * q ** 2 * D / (kB * T)
        sigma_S_cm = sigma * 0.01  # S/m → S/cm
        
        return float(sigma_S_cm)

    def _estimate_interface_impedance(self, peaks: List[Dict]) -> float:
        """
        从电荷转移频率估算界面阻抗 (Ω·cm²)
        
        Z_ct = k_B·T / (n·q·i₀)
        i₀ ∝ exp(-ΔE_ct / k_B·T)
        """
        ct_peaks = [p for p in peaks
                   if self._classify_frequency(p["frequency_MHz"]) == "charge_transfer"]
        
        if not ct_peaks:
            return float("inf")
        
        barrier = self._freq_to_energy_barrier(ct_peaks[0]["frequency_MHz"])
        
        from config import BOLTZMANN_KB
        T = 243.15
        i0 = 1e4 * np.exp(-barrier / (BOLTZMANN_KB * T))  # A/m²
        
        if i0 < 1e-20:
            return float("inf")
        
        Z = BOLTZMANN_KB * T / i0  # Ω·m²
        Z_cm2 = Z * 1e4  # → Ω·cm²
        
        return float(Z_cm2)
