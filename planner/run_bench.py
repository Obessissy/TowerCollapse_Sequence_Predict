"""run_bench.py -- 用仓库自带的 360 个候选复现「用模型当规划先验」的排序质量。

不需要 MuJoCo：每个候选的 1 秒观测窗（61 个状态 @60 Hz）已经预计算在 `planner/bench/` 里，
标签（6 秒内是否倒塌）也在 `bench/labels.jsonl`。

    python planner/run_bench.py                       # 默认用 weights/perc_mix_s0.pt
    python planner/run_bench.py --ckpt weights/p7emp_s0.pt

输出与交付文档一致的三件事：AUC 表、每塔推荐命中率、以及「同一 u 档内部」的 AUC。
"""
import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "seqpred"))

from infer_api import Predictor  # noqa: E402


def auc(score, label):
    """score 越大越危险。返回 (auc, n_pos, n_neg)，与 score_candidates.py 同实现。"""
    score = np.asarray(score, float)
    label = np.asarray(label, int)
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), len(pos), len(neg)
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), float)
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg))), len(pos), len(neg)


def load_bench():
    labels = [json.loads(l) for l in (HERE / "bench" / "labels.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    by_tower = defaultdict(list)
    for row in labels:
        by_tower[row["tid"]].append(row)
    return by_tower


def score_all(p, by_tower, horizon):
    scored = []
    for tid in sorted(by_tower):
        z = np.load(HERE / "bench" / f"t{tid:03d}.npz", allow_pickle=True)
        specs = {int(k): json.loads(s) for k, s in zip(z["ks"], z["specs"])}
        for cand_index, row in enumerate(sorted(by_tower[tid], key=lambda x: x["k"])):
            spec = specs[row["k"]]
            qpos = z["qpos"][cand_index]            # [61, n, 7]
            out = p.predict(spec, qpos, pred_frames=horizon)
            edge = float(np.min([min(b["dimensions_m"]) for b in spec["blocks"]]))
            last = np.asarray(qpos[60])[:, :3]
            disp = np.linalg.norm(out["pos"] - last[None], axis=-1) / edge
            scored.append(dict(tid=tid, k=row["k"], u=row["u"],
                               y=row["collapse_by_6s"],
                               p_collapse=out["collapse"],
                               max_disp=float(disp.max()),
                               margin_top=row["margin_top"],
                               margin_all=row["margin_all"]))
    return scored


def report(scored):
    y = np.array([s["y"] for s in scored])
    pc = np.array([s["p_collapse"] for s in scored], float)
    md = np.array([s["max_disp"] for s in scored], float)
    # 第二项是「候选之间」的相对量：除以整批的最大值，与 score_candidates.py 完全一致
    risk = 0.7 * pc + 0.3 * (md / max(md.max(), 1e-9))
    mt = np.array([-9.9 if s["margin_top"] is None else s["margin_top"] for s in scored], float)
    ma = np.array([-9.9 if s["margin_all"] is None else s["margin_all"] for s in scored], float)

    print(f"\n{len(scored)} 个候选，真值会塌 {int(y.sum())} 个（{y.mean() * 100:.1f}%）")
    print(f"{'打分器':<30}{'AUC':>8}{'n_pos':>8}{'n_neg':>8}")
    for name, score in (("模型 p_collapse", pc),
                        ("模型 风险分 0.7p+0.3disp", risk),
                        ("模型 预测最大位移", md),
                        ("基线 margin_top", -mt),
                        ("基线 margin_all", -ma)):
        value, npos, nneg = auc(score, y)
        print(f"{name:<30}{value:>8.4f}{npos:>8}{nneg:>8}")

    per = defaultdict(list)
    for s, rk in zip(scored, risk):
        per[s["tid"]].append((rk, s))
    hit = total = 0
    for tid, lst in per.items():
        lst.sort(key=lambda x: x[0])
        best = lst[0][1]
        if any(s["y"] == 0 for _, s in lst):
            total += 1
            hit += int(best["y"] == 0)
    print(f"\n每塔推荐（风险最低的那个）：本来存在安全方案的 {total} 个塔里命中 {hit}/{total}")

    print("\n同一 u 档内部的 AUC（用来排除「模型只是在读设计参数」）：")
    for u in sorted({round(s["u"], 2) for s in scored if s["u"] is not None}):
        idx = [i for i, s in enumerate(scored) if s["u"] is not None and round(s["u"], 2) == u]
        if len({y[i] for i in idx}) < 2:
            continue
        value, npos, nneg = auc(pc[idx], y[idx])
        if not np.isnan(value):
            print(f"  u={u:<5} AUC {value:.4f}   (n_pos={npos}, n_neg={nneg})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(REPO / "weights" / "perc_mix_s0.pt"))
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    p = Predictor(a.ckpt, device=a.device, n_max=10)
    print(f"[bench] ckpt={pathlib.Path(a.ckpt).name}  device={p.device}  horizon={a.horizon} 帧")
    report(score_all(p, load_bench(), a.horizon))


if __name__ == "__main__":
    main()
