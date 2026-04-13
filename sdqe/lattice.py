"""
LFP 晶格构建器 — Pnma 空间群 (#62)
====================================
构建 LiFePO4 晶格，注入 Fe_Li 反位缺陷，生成超胞。
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import LFP_LATTICE


class LFPLattice:
    """
    LFP 晶格管理器
    
    功能:
    - 构建 Pnma 空间群对称操作
    - 生成完整单胞坐标
    - 创建 N×M×K 超胞
    - 注入 Fe_Li 反位缺陷
    """

    # Pnma (#62) 对称操作矩阵 (8 个操作)
    PNMA_SYMMETRY_OPS = [
        # (x, y, z)
        (np.array([[1,0,0],[0,1,0],[0,0,1]]), np.array([0,0,0])),
        # (-x, -y, -z)
        (np.array([[-1,0,0],[0,-1,0],[0,0,-1]]), np.array([0,0,0])),
        # (-x+1/2, -y, z+1/2)
        (np.array([[-1,0,0],[0,-1,0],[0,0,1]]), np.array([0.5,0,0.5])),
        # (x+1/2, y, -z+1/2)
        (np.array([[1,0,0],[0,1,0],[0,0,-1]]), np.array([0.5,0,0.5])),
        # (-x, y+1/2, -z)
        (np.array([[-1,0,0],[0,1,0],[0,0,-1]]), np.array([0,0.5,0])),
        # (x, -y+1/2, z)
        (np.array([[1,0,0],[0,-1,0],[0,0,1]]), np.array([0,0.5,0])),
        # (x+1/2, -y+1/2, -z+1/2)
        (np.array([[1,0,0],[0,-1,0],[0,0,-1]]), np.array([0.5,0.5,0.5])),
        # (-x+1/2, y+1/2, z+1/2)
        (np.array([[-1,0,0],[0,1,0],[0,0,1]]), np.array([0.5,0.5,0.5])),
    ]

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or LFP_LATTICE
        self.a = self.config["a"]
        self.b = self.config["b"]
        self.c = self.config["c"]
        
        # 晶格矢量 (正交, Å)
        self.lattice_vectors = np.array([
            [self.a, 0.0, 0.0],
            [0.0, self.b, 0.0],
            [0.0, 0.0, self.c],
        ])
        
        # 存储原子数据
        self.atoms: List[Dict] = []
        self.defect_sites: List[int] = []
        self._supercell_dims = (1, 1, 1)

    def build_unit_cell(self) -> List[Dict]:
        """
        应用 Pnma 对称操作，生成完整单胞中所有原子位置。
        
        Returns:
            原子列表 [{"element": str, "frac_coords": ndarray, "cart_coords": ndarray}, ...]
        """
        self.atoms = []
        basis = self.config["basis_atoms"]
        
        for element, positions in basis.items():
            # 清理元素名 (去除数字后缀 O1, O2, O3 → O)
            clean_element = ''.join(c for c in element if c.isalpha())
            
            for frac_pos in positions:
                frac_pos = np.array(frac_pos, dtype=np.float64)
                generated = set()
                
                for rot_matrix, translation in self.PNMA_SYMMETRY_OPS:
                    new_pos = rot_matrix @ frac_pos + translation
                    # 折叠到 [0, 1) 范围
                    new_pos = new_pos % 1.0
                    # 四舍五入避免浮点误差导致重复
                    key = tuple(np.round(new_pos, decimals=4))
                    
                    if key not in generated:
                        generated.add(key)
                        cart_coords = new_pos @ self.lattice_vectors
                        self.atoms.append({
                            "element": clean_element,
                            "frac_coords": new_pos.copy(),
                            "cart_coords": cart_coords.copy(),
                            "is_defect": False,
                            "original_element": clean_element,
                        })
        
        print(f"[SDQE-Lattice] 单胞构建完成: {len(self.atoms)} 个原子")
        self._print_composition()
        return self.atoms

    def create_supercell(self, nx: int = 2, ny: int = 1, nz: int = 3) -> List[Dict]:
        """
        创建 N×M×K 超胞，适配 LFP 一维锂离子通道 (b轴方向)。
        
        Args:
            nx, ny, nz: 各方向倍增因子
            
        Returns:
            超胞原子列表
        """
        if not self.atoms:
            self.build_unit_cell()
            
        self._supercell_dims = (nx, ny, nz)
        unit_cell_atoms = self.atoms.copy()
        supercell_atoms = []
        
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    offset_frac = np.array([ix, iy, iz], dtype=np.float64)
                    for atom in unit_cell_atoms:
                        new_frac = (atom["frac_coords"] + offset_frac) / np.array([nx, ny, nz])
                        # 超胞晶格矢量
                        supercell_lattice = self.lattice_vectors * np.array([nx, ny, nz])
                        cart_coords = new_frac @ supercell_lattice
                        
                        supercell_atoms.append({
                            "element": atom["element"],
                            "frac_coords": new_frac.copy(),
                            "cart_coords": cart_coords.copy(),
                            "is_defect": False,
                            "original_element": atom["element"],
                            "cell_index": (ix, iy, iz),
                        })
        
        self.atoms = supercell_atoms
        print(f"[SDQE-Lattice] 超胞 {nx}×{ny}×{nz} 构建完成: {len(self.atoms)} 个原子")
        return self.atoms

    def inject_antisite_defects(self, seed: int = 42) -> List[int]:
        """
        注入 Fe_Li 反位缺陷。
        
        将部分 Li 位点替换为 Fe，模拟实际 LFP 中的缺陷结构。
        缺陷概率由 config 中的 antisite_defect_probability 控制。
        
        Returns:
            缺陷位点索引列表
        """
        rng = np.random.RandomState(seed)
        prob = self.config["antisite_defect_probability"]
        self.defect_sites = []
        
        li_indices = [i for i, atom in enumerate(self.atoms) if atom["element"] == "Li"]
        
        for idx in li_indices:
            if rng.random() < prob:
                self.atoms[idx]["element"] = "Fe"
                self.atoms[idx]["is_defect"] = True
                self.defect_sites.append(idx)
        
        print(f"[SDQE-Lattice] 注入 Fe_Li 反位缺陷: {len(self.defect_sites)} 个 "
              f"(概率 {prob:.1%}, Li 总数 {len(li_indices)})")
        return self.defect_sites

    def get_li_sites(self) -> List[Dict]:
        """获取所有 Li 位点（不含被替换的缺陷位点）"""
        return [a for a in self.atoms if a["element"] == "Li" and not a["is_defect"]]

    def get_defect_sites(self) -> List[Dict]:
        """获取所有缺陷位点"""
        return [self.atoms[i] for i in self.defect_sites]

    def get_cartesian_coords(self) -> np.ndarray:
        """返回所有原子的笛卡尔坐标矩阵 (N, 3)"""
        return np.array([a["cart_coords"] for a in self.atoms])

    def compute_distances(self, center_idx: int) -> np.ndarray:
        """计算某原子到所有其他原子的距离"""
        coords = self.get_cartesian_coords()
        center = coords[center_idx]
        return np.linalg.norm(coords - center, axis=1)

    def _print_composition(self):
        """输出当前原子组成统计"""
        from collections import Counter
        comp = Counter(a["element"] for a in self.atoms)
        comp_str = ", ".join(f"{el}: {n}" for el, n in sorted(comp.items()))
        print(f"  组成: {comp_str}")

    def to_dict(self) -> Dict:
        """序列化为字典"""
        return {
            "lattice_params": {"a": self.a, "b": self.b, "c": self.c},
            "supercell_dims": self._supercell_dims,
            "n_atoms": len(self.atoms),
            "n_defects": len(self.defect_sites),
            "atoms": [
                {
                    "element": a["element"],
                    "coords": a["cart_coords"].tolist(),
                    "is_defect": a["is_defect"],
                }
                for a in self.atoms
            ],
        }
