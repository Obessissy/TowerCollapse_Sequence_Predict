"""score_candidates.py —— 任务三（规划）用的候选打分器。

**这就是"用学习模型当规划先验"的落地形态**：

    MuJoCo 只跑**观测窗口 1 秒**（真值，便宜） → 我们的模型预测之后 3 秒
    → 输出"这个放置方案会不会塌"的风险分 → 给候选排序

比起"每个候选都跑 10 秒完整仿真"，这条链路把每个候选的仿真成本砍到 1/10
（决策基准里实测 0.24 s/候选，主要花在 10 s 上），而排序质量可以用基准里的
真值标签直接检验。

输入：`data/decision_bench/`（40 塔 × 9 候选，含 `index.jsonl` 真值标签）
输出：每个候选的风险分 + 每塔推荐 + 与基准启发式（margin）的 AUC 对比

用法：
    python score_candidates.py                      # 全部 40 塔
    python score_candidates.py --limit-towers 5     # 先试 5 塔
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def to_dataset_spec(sp, mass=None):
    """候选 spec（`dims/pos/yaw` + 物理量）→ 数据集 spec（`seqdata` 要的那套）。

    只做**键名映射与结构补齐**，不改任何数值：两边描述的是同一个场景。
    需要补齐的字段来自 `static_features()` 的读取清单（`block_mass_kg` /
    `physical_profile` / `stress_design_param` / `layers` / `gravity_m_s2`）。
    """
    blocks = [dict(dimensions_m=list(b['dims']),
                   position_m=list(b['pos']),
                   yaw_rad=float(b.get('yaw', 0.0)),
                   id=b.get('id'), layer=int(b.get('layer', 0)))
              for b in sp['blocks']]
    if mass is None:                      # 没给就用密度×体积估算
        rho = float(sp.get('density', 600.0))
        mass = [rho * float(np.prod(b['dims'])) for b in sp['blocks']]
    return dict(
        blocks=blocks,
        block_mass_kg=[float(x) for x in mass],
        physical_profile=dict(density_kg_m3=float(sp.get('density', 600.0)),
                              block_friction=float(sp.get('friction', 0.5)),
                              ground_friction=float(sp.get('ground_friction', 0.5)),
                              material=sp.get('material', 'wood')),
        gravity_m_s2=float(sp.get('gravity', 9.81)),
        layers=int(sp.get('layers', max(b.get('layer', 0) for b in blocks) + 1)),
        stress_design_param=float(sp.get('stress',
                                         (sp.get('cand') or {}).get('u', 0.0))),
    )


def auc(score, label):
    """score 越大越危险。返回 (auc, n_pos, n_neg)。"""
    score = np.asarray(score, float)
    label = np.asarray(label, int)
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan'), len(pos), len(neg)
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), float)
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg))), len(pos), len(neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=str(ROOT / 'data' / 'decision_bench'))
    ap.add_argument('--ckpt', default=str(ROOT / 'runs' / 'perc_mix_s0' / 'best.pt'),
                    help='用干净输入表现最好的权重（这里喂的是真值观测）')
    ap.add_argument('--substeps', type=int, default=8)
    ap.add_argument('--horizon', type=int, default=24)
    ap.add_argument('--limit-towers', type=int, default=0)
    ap.add_argument('--out', default=str(ROOT / 'runs' / 'decision_scores.json'))
    a = ap.parse_args()

    from infer_api import Predictor
    from tower_sim import rollout

    bench = Path(a.bench)
    rows = [json.loads(l) for l in
            (bench / 'index.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    by_tower = defaultdict(list)
    for r in rows:
        by_tower[r['tid']].append(r)
    tids = sorted(by_tower)
    if a.limit_towers:
        tids = tids[:a.limit_towers]
    print(f'[score] {len(tids)} 塔 / {sum(len(by_tower[t]) for t in tids)} 候选，'
          f'ckpt={Path(a.ckpt).name}')

    p = Predictor(a.ckpt)
    scored, skipped = [], 0
    for tid in tids:
        d = bench / 'samples' / f't{tid:03d}'
        for r in sorted(by_tower[tid], key=lambda x: x['k']):
            if r.get('invalid'):
                continue
            f = d / f'cand_{r["k"]}.json'
            if not f.exists():
                skipped += 1
                continue
            with open(f, encoding='utf-8') as fh:
                sp = json.load(fh)
            try:
                qpos, _qvel, mass = rollout(sp, a.substeps)       # [601, n, 7]
                spec = to_dataset_spec(sp, mass)
                out = p.predict(spec, qpos, pred_frames=a.horizon)
            except Exception as ex:
                skipped += 1
                print(f'  [skip] t{tid:03d}/k{r["k"]}: {type(ex).__name__}: {ex}')
                continue

            edge = float(np.min([min(b['dimensions_m']) for b in spec['blocks']]))
            last = np.asarray(qpos[12 * 5])[:, :3]               # 观测窗口最后一帧
            disp = np.linalg.norm(out['pos'] - last[None], axis=-1) / edge
            scored.append(dict(
                tid=tid, k=r['k'], u=r['cand'].get('u'),
                # 主分：模型辅助头直接给的就是"6 秒内会塌"的概率，和基准标签同定义
                p_collapse=out['collapse'],
                max_disp_pred=float(disp.max()),
                mean_disp_pred=float(disp.mean()),
                # 真值（只用于评估，不参与排序）
                collapse_by_6s=r['collapse_by_6s'],
                max_disp_true=r.get('max_disp_3s_m'),
                margin_top=r.get('margin_top'), margin_all=r.get('margin_all'),
            ))
        print(f'  t{tid:03d} 完成（累计 {len(scored)}）', flush=True)

    if not scored:
        raise SystemExit('没有可打分的候选')

    y = np.array([s['collapse_by_6s'] for s in scored])
    pc = np.array([s['p_collapse'] for s in scored], float)
    md = np.array([s['max_disp_pred'] for s in scored], float)
    risk = 0.7 * pc + 0.3 * (md / max(md.max(), 1e-9))     # 概率为主，位移做微调
    mt = np.array([-9.9 if s['margin_top'] is None else s['margin_top'] for s in scored], float)
    ma = np.array([-9.9 if s['margin_all'] is None else s['margin_all'] for s in scored], float)

    print(f'\n[score] {len(scored)} 个候选，真值会塌 {int(y.sum())} 个 ({y.mean() * 100:.1f}%)')
    print(f'{"":<26}{"AUC":>8}{"n_pos":>8}{"n_neg":>8}')
    for name, sc in (('模型 p_collapse', pc),
                     ('模型 风险分(0.7p+0.3disp)', risk),
                     ('模型 预测最大位移', md),
                     ('基线 margin_top', -mt),
                     ('基线 margin_all', -ma)):
        a_, np_, nn_ = auc(sc, y)
        print(f'{name:<26}{a_:>8.4f}{np_:>8}{nn_:>8}')

    # 每塔推荐：风险最低的候选。若该塔存在"安全"候选，推荐它就算对。
    per = defaultdict(list)
    for s, rk in zip(scored, risk):
        per[s['tid']].append((rk, s))
    top1_ok, top1_total, has_safe = 0, 0, 0
    recs = []
    for tid, lst in per.items():
        lst.sort(key=lambda x: x[0])
        best = lst[0][1]
        safe = [s for _, s in lst if s['collapse_by_6s'] == 0]
        if safe:
            has_safe += 1
            top1_total += 1
            top1_ok += int(best['collapse_by_6s'] == 0)
        recs.append(dict(tid=tid, pick_k=best['k'], p_collapse=best['p_collapse'],
                         picked_safe=bool(best['collapse_by_6s'] == 0),
                         tower_has_safe=bool(safe), n_cand=len(lst),
                         u_of_pick=best['u']))
    print(f'\n每塔推荐（风险最低的候选）：{has_safe} 个塔本来存在安全方案，'
          f'推荐命中 {top1_ok}/{top1_total}'
          f'（{top1_ok / max(top1_total, 1) * 100:.0f}%）')

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, n_scored=len(scored), skipped=skipped,
                   auc=dict(model_prob=auc(pc, y)[0], model_risk=auc(risk, y)[0],
                            model_disp=auc(md, y)[0],
                            baseline_margin_top=auc(-mt, y)[0],
                            baseline_margin_all=auc(-ma, y)[0]),
                   top1_hit=top1_ok, top1_total=top1_total,
                   candidates=scored, recommendations=recs),
              open(out, 'w'), indent=1)
    print(f'[score] 写入 {out}')


if __name__ == '__main__':
    main()
