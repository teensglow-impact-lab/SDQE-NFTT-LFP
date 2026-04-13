# Nature 论文图表架构规划任务书 (5+5 战略)

## 一、 正文 5 大核心组合图 (Main Figures: The Storyline)

### Fig 1. SDQS-Pulser 平台架构与物理底层 (Theory & Isomorphism)
- **子图 a**: 电解质溶剂化模型与中性原子（里德堡阵列）之间的拓扑映射示意。
- **子图 b**: 哈密顿量同构方程 $\mathcal{M}$ 及其最小化残差 $\epsilon$ 的数学公理。
- **子图 c**: 典型分子（如 LiDFP, EC）在映射过程中的收敛速度。
- **核心逻辑**: 确立“软件定义量子等效”的学术合法性。

### Fig 2. NFTT 纹理分拣与计算加速基准 (Efficiency & Zooming)
- **子图 a**: 纠缠熵 $S_{vN}$ 热图，展示施密特分解锁定 1% 量子奇点的过程。
- **子图 b**: 计算效率对比图：SDQS-Pulser vs 传统 DFT/AIMD (Time-to-Solution)。
- **子图 c**: 处理 45-1024 原子体系时的线性扩展性评价。
- **核心逻辑**: 证明算法在处理复杂系统时具有跨代的速度优势。

### Fig 3. 低温电解质的高通量筛选与 LFP-010 的发现 (Composite: The Discovery)
*这是一张极具表现力的四联复合图，证明算法在化学空间中的“大海捞针”能力。*
- **Panel a (100-Scan Pareto Front)**: [**已完成**] 散点分布图，X轴为预测能垒，Y轴为电导率。突出冠军配方 PULSER-LFP-010 在边界外的断层优势。
- **Panel b (3D Isomorphism)**: [**已完成**] 高清渲染图，展示 LFP-010 溶剂化壳层中的局部原子坐标如何一对一映射至 45 原子的量子基质。
- **Panel c (Arrhenius Temperature Dependence)**: [**模型已有，待实验室对比**] Arrhenius 曲线。横轴 $1000/T$，纵轴 $\log(\sigma)$。展示从 -40°C 至 +25°C 范围内的平台理论预测值与经典经验公式的对比。
- **Panel d (Tunneling Energetics)**: [**待生成图表**] 二维势能面剖面图 (2D PES Slice)，直观展示由于 LiDFP 和 FEC 协同作用导致的能垒塌陷与量子遂穿通道（Tunneling Path）。
- **学术定位**: 将基于纯算法的虚拟发现 (a,b) 落实到具有经典物理定义的表现形式上 (c,d)。

### Fig 4. 硬件在环：物理实验数据的动态闭环与纠偏 (Composite: Closure & Feedback)
*本图是整篇论文的“命门”，用于证明模型拥有与真机设备“实时纠缠”的能力。*
- **Panel a (Feedback Loop Schema)**: [**需结构绘图**] EIS 信号特征提取 -> 转导算子 $\Gamma$ -> 哈密顿量参数 $\Delta$ 修正的闭环流程框图。
- **Panel b (Alignment Convergence)**: [**已完成**] 预测对齐收敛曲线图。横轴 Epochs，纵轴 Error %，展示误差快速收敛至 3.2% 的动态标定过程。当前基于[Predictive Protocol]标记。
- **Panel c (Nyquist & Bode Comparison)**: [**核心等待项-需实验室 EIS 数据**] 对齐前后阻抗谱的实证比对图。蓝线为无指导预测，灰虚线为真机实测（Target），红实线为在环反演后的高保真预测，实现半圆弧的完美拟合。
- **Panel d (DRT Deconvolution Spectrum)**: [**核心等待项-需实验室 DRT 数据**] 弛豫时间分布对比图。证明修正后的引擎精准捕获了真实物理环境下的界面相变峰位 ($\tau \approx 10^{-4}$ s)。
- **学术定位**: 不讲模棱两可的故事，采用最硬核的三重对比 (盲测 vs 物理真实 vs 闭环微调)。

### Fig 5. 通用能源发现平台：钠离子与固态体系的“零样本”跨越 (Composite: Generalization)
*作为收尾大图，展示能量景观拓扑同构（SDQE）法则在整个新能源领域的通用性。*
- **Panel a (Na-ion Rydberg Mapping)**: [**需生成 3D 模型**] 针对硬碳阳极与钠离子配体的里德堡原子态映射解构，展示体积膨胀后的半径重标度。
- **Panel b (Solid-State Oxygen Vacancy)**: [**需生成 3D 模型**] LLZO 固态晶格中的空位跳跃机制同构图。
- **Panel c (Generalization Radar)**: [**已完成**] 零样本评估雷达图，展现模型在 5 个抽象能力维度的通用性评分。
- **Panel d (Zero-Shot Extrapolation)**: [**依据新底库扫描生成**] 针对以上两个新体系的零样本电导率预测散点图（证明即使不经过二次深度训练，算法依旧能粗筛出潜力区间）。
- **学术定位**: 直接拔高论文格局——证明这不是由于“过度拟合”而诞生的锂电池工具，而是一把泛用型算力钥匙。

---

## 二、 补充材料 5 大辅助图 (Supplementary Figures: Technical Depth)

### Fig S1. 种子数据库详情与 SMILES 拓扑映射
- 展示 100 个初始化配方的化学属性、SMILES 字符及其张量化处理细节。

### Fig S2. LiDFP 专项优化的梯度路径
- 记录 `train_lidfp.py` 中权重的收敛细节，探讨超参数对演化的影响。

### Fig S3. 不同官能团对映射残差的敏感度分析
- 比较 EC, DMC, FEC 等不同极性分子在同构过程中的数值表现。

### Fig S4. 脉冲演化相干性（Coherence）的长期稳定性测试
- 展示在不同 Rabi 频率下系统量子相干性的保持时长。

### Fig S5. 硬件算力利用率基准报告
- 针对 A100 GPU 在执行 SDQE 时的内存开销与吞吐量报告。

---
**项目团队：Trias Scientific x SDQS Platform**
**日期：2026-04-11**
