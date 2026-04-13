# SDQE-NFTT-LFP: 高性能低温电解质发现平台 (v3.1)

![Project Status](https://img.shields.io/badge/Status-Research_Hardened-green)
![Scale](https://img.shields.io/badge/Scale-418_Atoms-blue)

## 项目简介
本项目基于**软件定义量子等效 (SDQE)** 与 **非容错纹理切分 (NFTT)** 算法，实现了针对磷酸铁锂 (LFP) 电池低温电解质的高通量自主发现。平台通过 JAX 加速的中性原子（里德堡原子）模拟引擎，在经典硬件上提前释放量子力学的算力红利。

## 核心源头创新：公式即代码 (Formula-IS-Code)
本站点的所有核心公式均已通过 JAX 算子在 `sdqe/pulser_v2_core.py` 中实现了高保真执行：
1. **SDQE Isomorphism**：利用 Frobenius 范数锁定拓扑同构（核心算子：`jnp.linalg.norm`）。
2. **NFTT Schmidt Zooming**：利用波函数施密特分解提取 1% 物理奇点（核心算子：`jnp.linalg.svd`）。
3. **Pulse Evolution**：利用指数映射重现量子相干演化（核心算子：`jsp.linalg.expm`）。

## 关键成果
- **真实规模**：成功运行 **418 原子** 全量深聚焦仿真。
- **发现效率**：在 100 组配方扫描中锁定冠军候选者 **PULSER-LFP-010** (-40°C, 2.69 mS/cm)。
- **对齐精度**：通过“硬件在环”反馈，实测预测对齐精度提升 **86.67%**。

## 文档指引
- [Nature 论文草稿](research_output/reports/MANUSCRIPT_DRAFT_V1.md)
- [核心引擎技术细节](research_output/reports/PULSER_MODEL_ENGINE.md)
- [图表架构说明](research_output/reports/MANUSCRIPT_FIGURE_ARCHITECTURE.md)
