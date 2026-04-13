import json
import numpy as np

def generate_aws_aquila_config(topology_meta_path, output_path):
    """
    将 SDQE 拓扑坐标转换为 Amazon Braket / QuEra Aquila 兼容的原子布局格式。
    用于后期 Figure 4 真实硬件数据采集。
    """
    with open(topology_meta_path, 'r') as f:
        meta = json.load(f)
        
    positions = np.array(meta["node_positions"])
    # QuEra 坐标单位通常为微米 (um)，需进行物理缩放映射
    scaling_factor = 4.0 # 保持里德堡阻锁半径约 4-6 um
    aquila_positions = positions[:, :2] * scaling_factor
    
    # 格式化为 QuEra 提交协议
    aws_config = {
        "device": "arn:aws:braket:us-east-1::device/qpu/quera/Aquila",
        "n_atoms": len(aquila_positions),
        "atom_coordinates": aquila_positions.tolist(),
        "pulse_sequence": {
            "rabi_frequency": 1.5, # rad/us
            "detuning": "dynamic_from_drt_feedback",
            "duration": 2.0 # us
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(aws_config, f, indent=2)
    
    print(f">>> AWS Braket / Aquila 硬件配置文件已生成。")
    print(f">>> 目标文件：{output_path}")

if __name__ == "__main__":
    generate_aws_aquila_config('research_output/data/FIG3B_TOPOLOGY_COORDINATES.json', 'research_output/data/AWS_AQUILA_HARDWARE_JOB.json')
