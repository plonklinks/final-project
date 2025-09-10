import math
import matplotlib.pyplot as plt

def compute_model_score(a, et, ei, s, u,
                        w_a=0.5, w_c=0.3, w_s=0.2):
    """
    计算模型综合评价指标 ME (严格按论文常数)
    """

    # 固定常数
    C_min, C_max = 0.000001, 10.0       # kgCO2eq
    S_min, S_max = 1, 1000.0    # MB

    # 步骤1: 有效碳排放
    C_eff = et / u + ei

    # 步骤2: 归一化
    A_norm = a
    C_norm = (math.log10(C_max) - math.log10(C_eff)) / (math.log10(C_max) - math.log10(C_min))
    S_norm = (math.log10(S_max) - math.log10(s)) / (math.log10(S_max) - math.log10(S_min))

    # 步骤3: 计算 ME
    ME = (A_norm ** w_a) * (C_norm ** w_c) * (S_norm ** w_s)
    return ME


A=0.95
Et=3.729834
Ei=0.000001
S=11
U=100

# 预训练模型
score = compute_model_score(
    a=A,
    et=Et,
    ei=Ei,
    s=S,
    u=U)

print("Prune+Finetune score:", round(score, 2))



