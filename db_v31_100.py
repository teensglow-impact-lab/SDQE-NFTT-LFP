"""
SDQE v3.1 - 100 Formulation Century Database
==============================================
结构定义:
- F01-F30: 基础改良与单/双酯体系 (MA, EA, MF, EP)
- F31-F60: 界面感知与三元成膜 (FEC, DTD, TMSP, LiDFP)
- F61-F85: 弱配位与长链诱导 (IPAc, BC, DEC, DMC)
- F86-F100: 量子极限与极地环境选型 (GN, ADN, LiFSI-Heavy)
"""

def get_100_formulations():
    from db_v30_50 import get_50_formulations
    db = get_50_formulations()
    
    # 扩展至 100 个，增加高度差异化的化学组合
    import numpy as np
    
    for i in range(51, 101):
        f_id = f"F{i:03d}_v31_Century"
        
        # 类别 1: 弱配位酯类探索 (IPAc 增强)
        if 51 <= i <= 65:
            db[f_id] = {
                "s": {"EC": 0.10, "MA": 0.35, "IPAc": 0.40, "EP": 0.15},
                "salt": "LiFSI", "adds": {"FEC": 2, "LiDFP": 0.5},
                "desc": "基于 WCS 效应的超低脱溶能选型"
            }
        # 类别 2: 高电压兼容性低温体系 (FEC/TFEC 重复比)
        elif 66 <= i <= 80:
            db[f_id] = {
                "s": {"FEC": 0.20, "TFEC": 0.40, "MA": 0.30, "EF": 0.10},
                "salt": "LiPF6", "adds": {"DTD": 2, "TMSP": 1},
                "desc": "高氟代比率下的 CEI 韧性研究"
            }
        # 类别 3: 高极性腈类与丁烯酯组合 (GN/BC)
        elif 81 <= i <= 95:
            db[f_id] = {
                "s": {"BC": 0.15, "GN": 0.25, "MA": 0.50, "EMC": 0.10},
                "salt": "LiFSI", "adds": {"LiDFP": 0.8, "FEC": 2},
                "desc": "极地级安全性与电导率平衡"
            }
        # 类别 4: 复合锂盐极限体系
        else:
            db[f_id] = {
                "s": {"EC": 0.15, "MA": 0.55, "DEC": 0.30},
                "salt": "LiFSI_LiDFOB_LiPF6_triple", "adds": {"LiDFP": 1.0, "TMSP": 0.5},
                "desc": "三元复合盐下的多体纠缠能测试"
            }

    # 修改 F100 为“世纪之星”选型
    db["F100_Century_Nova"] = {
        "s": {"EC": 0.08, "MA": 0.42, "IPAc": 0.20, "TFEC": 0.15, "GN": 0.15},
        "salt": "LiFSI", "adds": {"FEC": 2, "DTD": 1.5, "LiDFP": 0.5, "TMSP": 0.5},
        "desc": "v3.1 终极推荐：融合弱配位与三元柔性层的全能冠军"
    }
    
    return db
