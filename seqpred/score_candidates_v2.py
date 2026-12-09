"""score_candidates_v2.py —— 在 decision_bench 上对 Planner Scorer v2（干净版 & Noisy IPE 版）做零仿真评测。

同时完成三件事：
  1. 对比所有 v2 权重（v2_base / v2_distill / v2_distill_so2）vs 纯几何基线（margin_top / cum_min_margin）
     vs v1 后验参考（需要 1s MuJoCo 仿真，读 runs/decision_scores.json）；
  2. 对独立 Noisy IPE 打分做噪声水平扫描（sigma_xy_frac = 0.02 / 0.04 / 0.08），并统计推理耗时；
  3. （可选 --verify-jitter）用真实 MuJoCo 对各方法选出的 Top-1 方案加实际放置抖动（±3 mm, ±0.03 rad），
     验证 Noisy IPE 挑出的方案在真实物理微扰下是否比干净名义方案更抗抖！
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_api_v2 import PredictorV2, normalize_spec, perturb_spec
from train_v2 import auroc_exact

ROOT = Path(__file__).resolve().parent.parent


def spearman_corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float('nan')
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def summarize_ranking(rows, scores, name):
    """计算全局 AUROC、塔内平均 AUROC、Top-1/Top-2 安全命中率、与真值 3s 位移的 Spearman。"""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.array([r['collapse_by_6s'] for r in rows], dtype=np.int64)
    disp_true = np.array([r.get('max_disp_3s_m', np.nan) for r in rows], dtype=np.float64)

    overall_auc = auroc_exact(scores, labels)
    rho = spearman_corr(scores, disp_true)

    by_tid = defaultdict(list)
    for r, sc in zip(rows, scores):
        by_tid[r['tid']].append((float(sc), r))

    tower_aucs = []
    top1_ok = top2_ok = total_towers = 0
    picks = {}
    for tid, lst in sorted(by_tid.items()):
        lst_sorted = sorted(lst, key=lambda x: x[0])
        sc_t = [x[0] for x in lst]
        lb_t = [x[1]['collapse_by_6s'] for x in lst]
        a_t = auroc_exact(sc_t, lb_t)
        if np.isfinite(a_t):
            tower_aucs.append(a_t)
        has_safe = any(x[1]['collapse_by_6s'] == 0 for x in lst)
        if has_safe:
            total_towers += 1
            top1_ok += int(lst_sorted[0][1]['collapse_by_6s'] == 0)
            top2_ok += int(any(x[1]['collapse_by_6s'] == 0 for x in lst_sorted[:2]))
        picks[tid] = lst_sorted[0][1]['k']

    return dict(
        name=name,
        overall_auc=overall_auc,
        mean_tower_auc=float(np.mean(tower_aucs)) if tower_aucs else float('nan'),
        top1_hit=top1_ok,
        top2_hit=top2_ok,
        top_total=total_towers,
        top1_rate=top1_ok / max(total_towers, 1),
        spearman_disp3s=rho,
        picks=picks,
    )


def verify_picks_under_mujoco_jitter(bench_dir, picks_by_method, n_trials=6,
                                     sigma_xy_frac=0.04, sigma_yaw=0.03, substeps=8):
    """在真实 MuJoCo 中对各方法选出的 Top-1 放置方案施加真实放置噪声，验证抗抖存活率。"""
    from tower_sim import label_trajectory, rollout

    cache_specs = {}
    def get_sp(tid, k):
        key = (tid, k)
        if key not in cache_specs:
            p = bench_dir / 'samples' / f't{tid:03d}' / f'cand_{k}.json'
            cache_specs[key] = json.loads(p.read_text(encoding='utf-8'))
        return cache_specs[key]

    # 对同一 (tid, k) 缓存真值抖动存活率，避免重复仿真
    sim_cache = {}
    def eval_jitter(tid, k):
        key = (tid, k)
        if key in sim_cache:
            return sim_cache[key]
        sp = get_sp(tid, k)
        rng = np.random.default_rng(100000 + tid * 100 + k)
        surv = 0
        for _ in range(n_trials):
            sp_j = json.loads(json.dumps(sp))
            nb = sp_j['blocks'][-1]
            edge = float(min(nb['dims']))
            dxy = rng.normal(0.0, sigma_xy_frac * edge, size=2)
            nb['pos'] = [nb['pos'][0] + float(dxy[0]), nb['pos'][1] + float(dxy[1]), nb['pos'][2]]
            nb['yaw'] = float(nb['yaw'] + rng.normal(0.0, sigma_yaw))
            qpos, _, _ = rollout(sp_j, substeps=substeps)
            lab = label_trajectory(qpos, sp_j)
            surv += int(lab['collapse_by_6s'] == 0)
        rate = surv / float(n_trials)
        sim_cache[key] = rate
        return rate

    report = {}
    for mname, picks in picks_by_method.items():
        rates = [eval_jitter(tid, k) for tid, k in sorted(picks.items())]
        report[mname] = dict(
            mean_jitter_survival=float(np.mean(rates)),
            full_survival_towers=int(sum(1 for r in rates if r >= 1.0 - 1e-9)),
            n_towers=len(rates),
        )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=str(ROOT / 'data' / 'decision_bench'))
    ap.add_argument('--ckpts', nargs='+', required=True,
                    help='格式 name=path/to/best.pt（可给多个）')
    ap.add_argument('--noisy-ckpt', default=None,
                    help='做 Noisy IPE 评测的主权重（默认取第一个 ckpt）')
    ap.add_argument('--noisy-samples', type=int, default=24)
    ap.add_argument('--noisy-sigmas', type=float, nargs='+', default=[0.02, 0.04, 0.08])
    ap.add_argument('--noisy-yaw', type=float, default=0.03)
    ap.add_argument('--v1-scores', default=str(ROOT / 'runs' / 'decision_scores.json'))
    ap.add_argument('--verify-jitter', action='store_true',
                    help='用真实 MuJoCo 验证 Top-1 推荐在真实放置抖动下的存活率')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'planner_v2' / 'decision_bench_v2.json'))
    args = ap.parse_args()

    bench = Path(args.bench)
    rows = [json.loads(l) for l in (bench / 'index.jsonl').read_text(encoding='utf-8').splitlines()
            if l.strip()]
    rows = [r for r in rows if not r.get('invalid')]
    rows.sort(key=lambda r: (r['tid'], r['k']))

    specs = []
    for r in rows:
        f = bench / 'samples' / f't{r["tid"]:03d}' / f'cand_{r["k"]}.json'
        specs.append(json.loads(f.read_text(encoding='utf-8')))
    print(f'[score_v2] 加载 {len(rows)} 候选（{len({r["tid"] for r in rows})} 塔），严格 0 仿真评测')

    summaries = []
    picks_map = {}

    # 1. 非学习基线：margin_top / margin_all / cum_min_margin
    mt = np.array([-9.9 if r.get('margin_top') is None else r['margin_top'] for r in rows], float)
    ma = np.array([-9.9 if r.get('margin_all') is None else r['margin_all'] for r in rows], float)
    from seqdata_v2 import cumulative_com_features
    cum_mins = np.array([cumulative_com_features(normalize_spec(sp))[1] for sp in specs], float)

    for nm, sc in (('baseline_margin_top', -mt),
                   ('baseline_margin_all', -ma),
                   ('baseline_cum_com_margin', -cum_mins)):
        s = summarize_ranking(rows, sc, nm)
        summaries.append(s)
        picks_map[nm] = s['picks']

    # 2. v1 参考（1s MuJoCo 仿真）
    if args.v1_scores and Path(args.v1_scores).exists():
        v1 = json.loads(Path(args.v1_scores).read_text(encoding='utf-8'))
        v1_map = {(c['tid'], c['k']): c for c in v1['candidates']}
        v1_pc = np.array([v1_map[(r['tid'], r['k'])]['p_collapse'] for r in rows], float)
        s_v1 = summarize_ranking(rows, v1_pc, 'v1_posterior_1s_sim_REF')
        summaries.append(s_v1)

    # 3. 逐个评测 v2 权重（Clean 0-sim）
    ckpt_list = []
    for item in args.ckpts:
        if '=' in item:
            nm, pth = item.split('=', 1)
        else:
            pth = item
            nm = Path(pth).parent.name
        ckpt_list.append((nm, pth))

    latency_report = {}
    per_model_details = {}
    for nm, pth in ckpt_list:
        pred = PredictorV2(pth)
        # 预热一次
        _ = pred.predict_batch(specs[:8])
        t0 = time.perf_counter()
        outs = pred.predict_batch(specs)
        dt = time.perf_counter() - t0
        latency_report[nm] = dict(
            total_ms=round(dt * 1000.0, 2),
            ms_per_cand=round(dt * 1000.0 / len(specs), 3),
            ms_per_tower9=round(dt * 1000.0 / len(specs) * 9.0, 2),
        )
        pc = np.array([o['collapse'] for o in outs], float)
        md3 = np.array([o['max_disp_3s'] for o in outs], float)
        md1 = np.array([o['max_disp_1s'] for o in outs], float)
        risk = 0.7 * pc + 0.3 * (md3 / max(md3.max(), 1e-9))

        s_p = summarize_ranking(rows, pc, f'{nm} (p_collapse)')
        s_r = summarize_ranking(rows, risk, f'{nm} (0.7p+0.3disp)')
        summaries.append(s_p)
        summaries.append(s_r)
        picks_map[nm] = s_p['picks']
        per_model_details[nm] = [
            dict(tid=r['tid'], k=r['k'], u=r['cand'].get('u'),
                 collapse_by_6s=r['collapse_by_6s'],
                 p_collapse=float(pc[i]),
                 max_disp_1s=float(md1[i]),
                 max_disp_3s=float(md3[i]),
                 cum_min_margin=float(cum_mins[i]))
            for i, r in enumerate(rows)
        ]

    # 4. 独立 Noisy IPE 打分评测
    noisy_pth = args.noisy_ckpt or ckpt_list[0][1]
    noisy_res = Path(noisy_pth).resolve()
    noisy_name = next((nm for nm, pth in ckpt_list if Path(pth).resolve() == noisy_res), None)
    if noisy_name is None:
        noisy_name = Path(noisy_pth).stem if Path(noisy_pth).stem != 'best' else Path(noisy_pth).parent.name
    pred_n = PredictorV2(noisy_pth)
    noisy_details = {}
    for sig in args.noisy_sigmas:
        t0 = time.perf_counter()
        n_outs = [
            pred_n.predict_noisy(sp, n_samples=args.noisy_samples,
                                 sigma_xy_frac=sig, sigma_yaw=args.noisy_yaw,
                                 perturb_mode='candidate', seed=2026 + i)
            for i, sp in enumerate(specs)
        ]
        dt = time.perf_counter() - t0
        p_mean = np.array([o['p_mean'] for o in n_outs], float)
        p_q90 = np.array([o['p_q90'] for o in n_outs], float)
        r_rob = np.array([o['robust_risk'] for o in n_outs], float)
        frag = np.array([o['fragility'] for o in n_outs], float)

        tag = f'noisy_ipe_{noisy_name}_s{int(round(sig * 100)):02d}'
        s_pm = summarize_ranking(rows, p_mean, f'{tag} (p_mean)')
        s_rb = summarize_ranking(rows, r_rob, f'{tag} (robust_risk)')
        summaries.append(s_pm)
        summaries.append(s_rb)
        picks_map[f'{tag}_pmean'] = s_pm['picks']
        picks_map[f'{tag}_robust'] = s_rb['picks']
        latency_report[tag] = dict(
            total_ms=round(dt * 1000.0, 2),
            ms_per_cand=round(dt * 1000.0 / len(specs), 3),
            ms_per_tower9=round(dt * 1000.0 / len(specs) * 9.0, 2),
        )
        # 比较：clean Top-1 与 noisy Top-1 在多少塔上改变了推荐
        clean_picks = picks_map.get(noisy_name, {})
        changed = sum(1 for tid in clean_picks if clean_picks[tid] != s_rb['picks'][tid])
        noisy_details[f's{int(round(sig * 100)):02d}'] = dict(
            sigma_xy_frac=sig,
            sigma_yaw=args.noisy_yaw,
            n_samples=args.noisy_samples,
            changed_top1_towers=changed,
            mean_fragility=float(frag.mean()),
            p90_fragility=float(np.quantile(frag, 0.90)),
            candidates=[
                dict(tid=rows[i]['tid'], k=rows[i]['k'],
                     collapse_by_6s=rows[i]['collapse_by_6s'], **n_outs[i])
                for i in range(len(rows))
            ],
        )

    # 5. 打印汇总表
    print('\n' + '=' * 92)
    print(f'{"Method":<38} {"AUC":>7} {"T-AUC":>7} {"Top-1":>9} {"Top-2":>9} {"Spearman":>9}')
    print('-' * 92)
    for s in summaries:
        print(f'{s["name"]:<38} {s["overall_auc"]:>7.4f} {s["mean_tower_auc"]:>7.4f} '
              f'{s["top1_hit"]:>3d}/{s["top_total"]:<2d}({s["top1_rate"]*100:3.0f}%) '
              f'{s["top2_hit"]:>3d}/{s["top_total"]:<2d}    '
              f'{s["spearman_disp3s"]:>8.4f}')
    print('=' * 92)
    print('Latency (0-sim GPU):', json.dumps(latency_report, indent=2))

    # 6. 可选：MuJoCo 真实放置抖动抗性检验
    jitter_report = None
    if args.verify_jitter:
        print('\n[score_v2] 运行真实 MuJoCo 放置抖动验证 (sigma_xy=4%, sigma_yaw=0.03rad, 6 trials/tower)...')
        check_methods = {
            k: picks_map[k] for k in (
                'baseline_margin_top',
                'baseline_cum_com_margin',
                noisy_name,
                f'noisy_ipe_{noisy_name}_s04_pmean',
                f'noisy_ipe_{noisy_name}_s04_robust',
            ) if k in picks_map
        }
        jitter_report = verify_picks_under_mujoco_jitter(
            bench, check_methods, n_trials=6, sigma_xy_frac=0.04, sigma_yaw=args.noisy_yaw
        )
        print('[score_v2] 真实物理抖动存活率对比:')
        for m, jr in jitter_report.items():
            print(f'  {m:<36s}: mean_survival={jr["mean_jitter_survival"]*100:.1f}%, '
                  f'100%_safe_towers={jr["full_survival_towers"]}/{jr["n_towers"]}')

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        bench=str(bench),
        n_candidates=len(rows),
        summaries=[{k: v for k, v in s.items() if k != 'picks'} for s in summaries],
        latency=latency_report,
        jitter_verification=jitter_report,
        noisy_details=noisy_details,
        per_model_details=per_model_details,
    )
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'\n[score_v2] 完整结果写入 {out_path}')


if __name__ == '__main__':
    main()
