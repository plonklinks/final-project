# -*- coding: utf-8 -*-
"""
三档灵敏度（微扰/运营/压力）分析工具：
- A（准确率）使用“绝对百分点”扰动（pp, percentage points），如 ±0.5pp、±1.0pp；
- Et/Ei（训练/推理碳排）使用“相对百分比”扰动（%），如 ±2%、±5%、±10%、±20%；
- 输出每档的结果表，并提供局部弹性估计（数值导数）：
    E_x = d ln(ME) / d ln(x)  for x ∈ {A, Et, Ei}
  注：对 A 的解析弹性在理想情况下为 w_a，但考虑到裁剪与数值稳定，这里统一给出数值弹性。
- 仅使用 matplotlib（无 seaborn），每个图一个子图，不指定颜色。
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------- 基础计算 ---------------------------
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

def show_df(name, df):
    print(f"\n[{name}]")
    print(df.to_string(index=False))

def _clip(x, lo, hi):
    eps = 1e-12
    return min(max(x, lo + eps), hi - eps)

def compute_me(p: MEParams) -> float:
    C_eff = p.Et / p.U + p.Ei
    C_eff = _clip(C_eff, p.C_min, p.C_max)
    C_norm = (math.log10(p.C_max) - math.log10(C_eff)) / (math.log10(p.C_max) - math.log10(p.C_min))
    S_norm = (math.log10(p.S_max) - math.log10(p.S)) / (math.log10(p.S_max) - math.log10(p.S_min))
    A_norm = _clip(p.A, 1e-12, 1.0)

    C_norm = _clip(C_norm, 1e-12, 1.0)
    S_norm = _clip(S_norm, 1e-12, 1.0)
    return (A_norm ** p.wa) * (C_norm ** p.wc) * (S_norm ** p.ws)

def compute_lnme(p: MEParams) -> float:
    """直接返回 ln(ME)，避免先乘后取对数的数值误差。"""
    C_eff = p.Et / p.U + p.Ei
    C_eff = _clip(C_eff, p.C_min, p.C_max)
    C_norm = (math.log10(p.C_max) - math.log10(C_eff)) / (math.log10(p.C_max) - math.log10(p.C_min))
    S_norm = (math.log10(p.S_max) - math.log10(p.S)) / (math.log10(p.S_max) - math.log10(p.S_min))
    A_norm = _clip(p.A, 1e-12, 1.0)

    C_norm = _clip(C_norm, 1e-12, 1.0)
    S_norm = _clip(S_norm, 1e-12, 1.0)
    # ln(ME) = wa*ln(A) + wc*ln(C_norm) + ws*ln(S_norm)
    return p.wa * math.log(A_norm) + p.wc * math.log(C_norm) + p.ws * math.log(S_norm)

# --------------------------- 弹性估计 ---------------------------
def numeric_elasticity(p: MEParams, h_rel: float = 1e-3) -> Dict[str, float]:
    """
    计算 E_x = d ln(ME) / d ln(x) 的数值近似（中心差分）。
    对 A 使用相对微小扰动（避免靠近 1.0 的裁剪影响），必要时缩小 h。对 Et/Ei 直接使用相对扰动。
    """
    base_lnme = compute_lnme(p)
    out = {}

    # A 的相对扰动；若 A 接近 1，缩小步长以避免裁剪
    def perturb_relative(val, rel, lo, hi):
        up = min(val * (1 + rel), hi - 1e-12)
        dn = max(val * (1 - rel), lo + 1e-12)
        return up, dn

    # A
    hA = min(h_rel, 1e-3 if p.A > 0.995 else h_rel)
    A_up, A_dn = perturb_relative(p.A, hA, 1e-12, 1.0)
    p_up = MEParams(**vars(p)); p_up.A = A_up
    p_dn = MEParams(**vars(p)); p_dn.A = A_dn
    dlnME = compute_lnme(p_up) - compute_lnme(p_dn)
    dlnA = math.log(A_up) - math.log(A_dn)
    out["A"] = dlnME / dlnA if dlnA != 0 else float("nan")

    # Et
    Et_up, Et_dn = perturb_relative(p.Et, h_rel, 1e-12, float("inf"))
    p_up = MEParams(**vars(p)); p_up.Et = Et_up
    p_dn = MEParams(**vars(p)); p_dn.Et = Et_dn
    dlnME = compute_lnme(p_up) - compute_lnme(p_dn)
    dlnEt = math.log(Et_up) - math.log(Et_dn)
    out["Et"] = dlnME / dlnEt if dlnEt != 0 else float("nan")

    # Ei
    Ei_up, Ei_dn = perturb_relative(p.Ei, h_rel, 1e-12, float("inf"))
    p_up = MEParams(**vars(p)); p_up.Ei = Ei_up
    p_dn = MEParams(**vars(p)); p_dn.Ei = Ei_dn
    dlnME = compute_lnme(p_up) - compute_lnme(p_dn)
    dlnEi = math.log(Ei_up) - math.log(Ei_dn)
    out["Ei"] = dlnME / dlnEi if dlnEi != 0 else float("nan")

    return out

# --------------------------- 三档灵敏度主流程 ---------------------------
def tier_sensitivity(
    p: MEParams,
    tiers: Dict[str, Dict[str, List[float]]] = None,
    show_plots: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    tiers 的格式：
    {
      "micro": {"A_pp": [±0.5, ±1.0], "Et_pct": [±0.02, ±0.05], "Ei_pct": [±0.02, ±0.05]},
      "ops":   {"A_pp": [±1.0, ±2.0], "Et_pct": [±0.10],        "Ei_pct": [±0.10]},
      "stress":{"A_pp": [±2.0, ±5.0], "Et_pct": [±0.20],        "Ei_pct": [±0.20]}
    }
    A_pp 为“绝对百分点”列表（单位 pp）；Et_pct/Ei_pct 为“相对百分比”列表（0.1 表示 +10%）。
    """
    if tiers is None:
        tiers = {
            "micro": {"A_pp": [-0.5, -1.0, 0.5, 1.0], "Et_pct": [-0.02, -0.05, 0.02, 0.05], "Ei_pct": [-0.02, -0.05, 0.02, 0.05]},
            "ops":   {"A_pp": [-1.0, -2.0, 1.0, 2.0], "Et_pct": [-0.10, 0.10],               "Ei_pct": [-0.10, 0.10]},
            "stress":{"A_pp": [-2.0, -5.0, 2.0, 5.0], "Et_pct": [-0.20, 0.20],               "Ei_pct": [-0.20, 0.20]},
        }

    results = {}
    base_me = compute_me(p)

    for tier_name, cfg in tiers.items():
        recs = []
        # A 扰动（绝对百分点）
        for pp in cfg.get("A_pp", []):
            p2 = MEParams(**vars(p))
            p2.A = _clip(p.A + pp/100.0, 1e-12, 1.0)
            me2 = compute_me(p2)
            recs.append({
                "Tier": tier_name, "Param": "A", "Delta": f"{pp:+.1f}pp",
                "Baseline_ME": base_me, "Perturbed_ME": me2, "Change_%": (me2/base_me-1)*100
            })
        # Et 扰动（相对百分比）
        for pct in cfg.get("Et_pct", []):
            p2 = MEParams(**vars(p)); p2.Et = max(p.Et * (1+pct), 1e-12)
            me2 = compute_me(p2)
            recs.append({
                "Tier": tier_name, "Param": "Et", "Delta": f"{pct:+.0%}",
                "Baseline_ME": base_me, "Perturbed_ME": me2, "Change_%": (me2/base_me-1)*100
            })
        # Ei 扰动（相对百分比）
        for pct in cfg.get("Ei_pct", []):
            p2 = MEParams(**vars(p)); p2.Ei = max(p.Ei * (1+pct), 1e-12)
            me2 = compute_me(p2)
            recs.append({
                "Tier": tier_name, "Param": "Ei", "Delta": f"{pct:+.0%}",
                "Baseline_ME": base_me, "Perturbed_ME": me2, "Change_%": (me2/base_me-1)*100
            })

        df = pd.DataFrame(recs)
        # 展示每档的表格
        show_df("ME Sensitivity — micro", df)
        results[tier_name] = df

        # 可选：画相对变化图（每档一张）
        if show_plots and not df.empty:
            labels = [f"{r['Param']}\n{r['Delta']}" for _, r in df.iterrows()]
            vals = df["Change_%"].values
            plt.figure(figsize=(10, 5))
            plt.bar(labels, vals)
            plt.axhline(0, linewidth=1)
            plt.ylabel("ME change (%)")
            plt.title(f"Relative ME Change — {tier_name}")
            plt.grid(True, axis='y')
            plt.tight_layout()
            plt.show()

    # 弹性估计（全局一张表）
    elast = numeric_elasticity(p, h_rel=1e-3)
    df_elast = pd.DataFrame([{"Param":"A","Elasticity":elast["A"]},
                             {"Param":"Et","Elasticity":elast["Et"]},
                             {"Param":"Ei","Elasticity":elast["Ei"]}])
    show_df("Local Elasticities d ln(ME) / d ln(x)", df_elast)

    return results, df_elast

# --------------------------- 示例调用（可替换为你的任意条目） ---------------------------
example = MEParams(
    A=0.91,
Et = 0.006326,
Ei = 0.000076,
S = 9,      # 模型大小 MB
    U=100.0      # 部署次数
)

# 自定义三档（可按需修改）
tiers_cfg = {
    "micro": {"A_pp": [-0.5, -1.0, 0.5, 1.0], "Et_pct": [-0.02, 0.02, -0.05, 0.05], "Ei_pct": [-0.02, 0.02, -0.05, 0.05]},
    "ops":   {"A_pp": [-1.0, -2.0, 1.0, 2.0], "Et_pct": [-0.10, 0.10],              "Ei_pct": [-0.10, 0.10]},
    "stress":{"A_pp": [-2.0, -5.0, 2.0, 5.0], "Et_pct": [-0.20, 0.20],              "Ei_pct": [-0.20, 0.20]}
}

_ = tier_sensitivity(example, tiers=tiers_cfg, show_plots=True)

print("提示：把 example = MEParams(...) 替换为你的 (A, Et, Ei, S, U)；或把 tiers_cfg 的档位范围改成你论文希望报告的幅度。")
