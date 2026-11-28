"""risk.py -- 把「预测未来」翻译成「这个方案有多危险」的三个小函数。

只有 numpy 依赖，可以直接抄进规划器。三个东西：
  · displacement()  逐块、逐帧的归一化位移（单位：块最短边）
  · risk_score()    风险分 = 0.7 × 倒塌概率 + 0.3 × 相对位移
  · rank_candidates()  对同一座塔的若干候选排序

**关键约定**：风险分的第二项是\emph{候选之间}的相对量，分母是这一批候选里
预测最大位移的最大值。所以它只在「同一批候选」内部可比，跨批次比较没有意义。
如果你想要一个绝对尺度，把 `reference` 传成固定常数（例如 3.0 倍最短边）。
"""

from __future__ import annotations

import numpy as np

W_COLLAPSE, W_DISP = 0.7, 0.3


def edge_of(spec):
    """全塔最小边长：与训练/评估里归一化用的量一致。"""
    return float(np.min([min(b["dimensions_m"]) for b in spec["blocks"]]))


def displacement(pos, last_pos, spec):
    """pos [H,n,3]、last_pos [n,3] → [H,n] 的归一化位移（除以全塔最小边）。"""
    edge = edge_of(spec)
    return np.linalg.norm(np.asarray(pos) - np.asarray(last_pos)[None], axis=-1) / edge


def risk_score(p_collapse, max_disp, reference):
    """风险分；reference 是这一批候选里 max_disp 的最大值（或你固定的尺度）。"""
    return W_COLLAPSE * float(p_collapse) + W_DISP * float(max_disp) / max(float(reference), 1e-9)


def rank_candidates(candidates):
    """candidates: [{ 'name', 'p_collapse', 'max_disp' }, ...] → 按风险从低到高排序。

    返回 [(risk, cand), ...]，直接给出「先跑哪一个」的顺序。
    """
    if not candidates:
        return []
    reference = max(c["max_disp"] for c in candidates)
    scored = [(risk_score(c["p_collapse"], c["max_disp"], reference), c) for c in candidates]
    scored.sort(key=lambda x: x[0])
    return scored
