# -*- coding: utf-8 -*-
"""
贡献分解图（ME = A^wa * C_norm^wc * S_norm^ws）绘制工具
- 支持以“对数贡献”（log-space）或“百分比贡献”两种模式绘制堆叠条形图
- 允许用户自定义 (A, Et, Ei, S, U) 以及 (wa, wc, ws) 与常数 (C_min, C_max, S_min, S_max)
- 示例数据在脚本底部，运行即可看到图像
注意：本脚本仅使用 matplotlib，不使用 seaborn；且每次只画一个图。
"""
import math
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import pandas as pd
from dataclasses import dataclass

# --------------------------- 计算函数 ---------------------------
@dataclass
class MEParams:
    A: float
    Et: float
    Ei: float
    S: float
    U: float
    wa: float = 0.5
    wc: float = 0.3
    ws: float = 0.2
    C_min: float = 1e-6
    C_max: float = 10.0
    S_min: float = 1.0
    S_max: float = 1000.0

def _clip(val: float, lo: float, hi: float) -> float:
    eps = 1e-12
    return min(max(val, lo + eps), hi - eps)

def compute_me_and_components(p: MEParams) -> Dict[str, float]:
    """
    返回：
      - ME: 最终综合指标
      - A_term, C_term, S_term: 对数空间的分量 = w * ln(component)
        其中 component ∈ {A, C_norm, S_norm}
      - A_comp, C_comp, S_comp: 归一化分量（原始 component 数值）
    """
    # 有效碳排
    C_eff = p.Et / p.U + p.Ei
    # 夹逼避免极值导致负或零的对数
    C_eff = _clip(C_eff, p.C_min, p.C_max)
    # 归一化
    C_norm = (math.log10(p.C_max) - math.log10(C_eff)) / (math.log10(p.C_max) - math.log10(p.C_min))
    S_norm = (math.log10(p.S_max) - math.log10(p.S)) / (math.log10(p.S_max) - math.log10(p.S_min))
    A_norm = p.A

    # 避免对数为 -inf
    A_norm = _clip(A_norm, 1e-12, 1.0)
    C_norm = _clip(C_norm, 1e-12, 1.0)
    S_norm = _clip(S_norm, 1e-12, 1.0)

    # ME
    ME = (A_norm ** p.wa) * (C_norm ** p.wc) * (S_norm ** p.ws)

    # 对数贡献（自然对数）
    A_term = p.wa * math.log(A_norm)
    C_term = p.wc * math.log(C_norm)
    S_term = p.ws * math.log(S_norm)

    return {
        "ME": ME,
        "A_term": A_term,
        "C_term": C_term,
        "S_term": S_term,
        "A_comp": A_norm,
        "C_comp": C_norm,
        "S_comp": S_norm,
        "C_eff": C_eff
    }

# --------------------------- 绘图函数 ---------------------------
def plot_me_decomposition(
    items: List[Tuple[str, MEParams]],
    mode: str = "log",  # "log" 或 "percent"
    title: str = "ME Contribution Decomposition",
):
    """
    items: [(label, MEParams), ...]
    mode:
      - "log": 画对数贡献（w*ln(component)），可正可负，能真实反映乘法结构的加法分解：ln(ME)=Σ项
      - "percent": 画百分比贡献（基于绝对对数贡献的占比），更直观但丢失正负信息
    """
    # 先计算结果表
    rows = []
    for label, params in items:
        r = compute_me_and_components(params)
        rows.append({
            "label": label,
            "ME": r["ME"],
            "A_term": r["A_term"],
            "C_term": r["C_term"],
            "S_term": r["S_term"],
            "A_comp": r["A_comp"],
            "C_comp": r["C_comp"],
            "S_comp": r["S_comp"],
            "C_eff": r["C_eff"],
        })
    df = pd.DataFrame(rows)

    # 准备绘图数据
    labels = df["label"].tolist()
    if mode == "log":
        # 对数空间：ln(ME) = A_term + C_term + S_term
        A_vals = df["A_term"].values
        C_vals = df["C_term"].values
        S_vals = df["S_term"].values
        # 验证加和（仅提示，不打断）
        df["lnME_check"] = df["A_term"] + df["C_term"] + df["S_term"]
        # 打印表格以方便论文粘贴
        print("Log-space contributions (each bar sums to ln(ME))：")
        print(df[["label","ME","lnME_check","A_term","C_term","S_term","A_comp","C_comp","S_comp","C_eff"]].to_string(index=False))

        plt.figure(figsize=(10, 6))
        bottom = [0.0]*len(labels)
        plt.bar(labels, A_vals, bottom=bottom, label="A (w_a·ln A)")
        bottom = [b + a for b, a in zip(bottom, A_vals)]
        plt.bar(labels, C_vals, bottom=bottom, label="C (w_c·ln C_norm)")
        bottom = [b + c for b, c in zip(bottom, C_vals)]
        plt.bar(labels, S_vals, bottom=bottom, label="S (w_s·ln S_norm)")
        plt.ylabel("Contribution in log-space (natural log)")
        plt.title(title + " [log-space; sum = ln(ME)]")
        plt.legend()
        plt.xticks(rotation=20)
        plt.grid(True, axis='y')

    elif mode == "percent":
        # 将对数贡献取绝对值做归一化占比，展示相对重要性
        A_raw = df["A_term"].abs().values
        C_raw = df["C_term"].abs().values
        S_raw = df["S_term"].abs().values
        total = A_raw + C_raw + S_raw + 1e-12
        A_vals = A_raw / total
        C_vals = C_raw / total
        S_vals = S_raw / total

        # 打印表格
        dfp = pd.DataFrame({
            "label": labels,
            "ME": df["ME"].values,
            "A_%": A_vals,
            "C_%": C_vals,
            "S_%": S_vals,
            "A_comp": df["A_comp"].values,
            "C_comp": df["C_comp"].values,
            "S_comp": df["S_comp"].values,
            "C_eff": df["C_eff"].values
        })
        print("Percent contributions (|log-terms| normalized)：")
        print(dfp.to_string(index=False))

        plt.figure(figsize=(10, 6))
        bottom = [0.0]*len(labels)
        plt.bar(labels, A_vals, bottom=bottom, label="A share")
        bottom = [b + a for b, a in zip(bottom, A_vals)]
        plt.bar(labels, C_vals, bottom=bottom, label="C share")
        bottom = [b + c for b, c in zip(bottom, C_vals)]
        plt.bar(labels, S_vals, bottom=bottom, label="S share")
        plt.ylabel("Share of |log-space| contribution")
        plt.ylim(0, 1.0)
        plt.title(title + " [percentage of |log-terms|]")
        plt.legend()
        plt.xticks(rotation=20)
        plt.grid(True, axis='y')
    else:
        raise ValueError("mode 必须是 'log' 或 'percent'")

    plt.tight_layout()
    plt.show()

# --------------------------- 示例：用户可直接替换 ---------------------------
# 你可以把下面的 items 列表替换为你真实的实验条目。
# label 一般建议包含 (数据集, 模型, 策略)
example_items = [
    ("CIFAR10 | ResNet164 | Pretrain", MEParams(A=0.94, Et=0.069122, Ei=0.002124, S=14, U=100)),
    ("CIFAR10 | ResNet164 | Prune→FT", MEParams(A=0.95, Et=8.507525, Ei=0.001478, S=12, U=100)),
    ("CIFAR10 | ResNet164 | Prune→Distill", MEParams(A=0.94, Et=0.069284, Ei=0.001492, S=11, U=100)),
    ("CIFAR100 | ResNet164 | Pretrain", MEParams(A=0.75, Et=0.080319, Ei=0.000002, S=14, U=100)),
    ("CIFAR100 | ResNet164 | Prune→FT", MEParams(A=0.77, Et=0.079456, Ei=0.000258, S=12, U=100)),
    ("CIFAR100 | ResNet164 | Prune→Distill", MEParams(A=0.76, Et=0.080469, Ei=0.000002, S=12, U=100)),
]

# 画对数贡献分解（严格对应 ln(ME)=Σ项）
plot_me_decomposition(example_items, mode="log", title="ME Contribution Decomposition (Example - Log)")

# 如需画百分比贡献图（更直观比较“谁更重要”），取消下一行注释：
plot_me_decomposition(example_items, mode="percent", title="ME Contribution Decomposition (Example - Percent)")
