# SDQE 项目量子真机资源申请包 (v3.2)

## 1. 目标平台清单
1. **Pasqal Cloud**: 访问 Fresnel/Antares 系列 (中性原子)。
2. **AWS Braket (QuEra Aquila)**: 提供 256 比特的可编程哈密顿量模拟能力。
3. **Planqal (如果可用)**: 欧洲的中性原子新兴平台。

## 2. 核心申请资料 (英文版，适配国际申请)

### Abstract (项目摘要)
Our research focuses on solving the desolvation bottleneck of LFP (Lithium Iron Phosphate) batteries in extreme cold environments (-30°C to -50°C). Traditional classical MD runs fail to capture the quantum tunneling effects during ion-insertion. We propose to map this multi-body system onto a Rydberg Atom array to leverage the natural geometric mapping capabilities of Neutral Atom QPUs.

### Scientific Impact (科学意义)
Successful implementation would provide a scalable route for "Quantum-Ready" electrolyte design, accelerating the discovery of high-safety, low-cost LFP formulations for EV and ESS industries.

## 3. 硬件需求 (Hardware Specs Required)
- **Qubit Count**: 20-50 logical qubits (via SDQE mapping).
- **Topology**: Flexible 2D or 3D lattice configuration (Standard for Neutral Atoms).
- **Control**: Advanced Pulse-shaping for Hamiltonian simulation.

## 4. 预计成果 (Expected Deliverables)
1. Validation of the SDQE-NFTT algorithm against real hardware.
2. Fine-tuning the NNP (Neural Network Potential) weights with QPU-derived energy gradients.
3. Publication in leading scientific journals (e.g., Nature Communications, Joule) leveraging Quantum hardware evidence.
