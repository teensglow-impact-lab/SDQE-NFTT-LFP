from db_patch_v23 import EIS_LITERATURE_DATASET

print(f"EIS 文献数据集: {len(EIS_LITERATURE_DATASET)} 条")
srcs = {}
for p in EIS_LITERATURE_DATASET:
    s = p["src"]
    srcs[s] = srcs.get(s, 0) + 1
print("按文献来源分布:")
for src, cnt in sorted(srcs.items()):
    print(f"  {src:<22s}: {cnt} 条")

total = len(EIS_LITERATURE_DATASET) + 6
print(f"------")
print(f"VLab 仿真数据  : 6 条 (来自 VLab 认证证书)")
print(f"合计训练集     : {total} 条")
target_ok = total >= 50
print(f"目标 >=50 条   : {'OK 已达到 ✓' if target_ok else '未达到 ✗'}")
