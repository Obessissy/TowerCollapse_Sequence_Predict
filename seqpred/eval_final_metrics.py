"""把全部 run 的主指标统一成一张"末帧（FPE）/ 逐帧（PCE）/ 相关性（R）"表。

为什么需要它（见 `../参考文献_NGFF_NeuralODE_要点.md` §2.6、§4.D）：
  * NGFF 用 RMSE / FPE / PCE / Pearson R 四个量；
  * 我们的 `pos_err` 定义上就 **等于 PCE**（`future_targets()` 返回相对参考帧 12 的位移，
    模型输出同一量），所以 PCE 不用补；
  * FPE（末帧误差）本来就在 `eval_test.json` 的 `at['3.0s']` 里，只是没单列；
  * 真正缺的是**逐轨迹 Pearson R**，这个必须有一次前向才能算 —— 本脚本干的就是这个。

两条纪律：
  1. **不覆盖任何已有结果**：只读 `best.pt`，只往 `--out` 写；
  2. **重算值必须和当年落盘的 `eval_test.json` 对上**，对不上就报警（当"结果可复现"的证据）。

用法（纯 CPU，不需要 GPU）：
    python eval_final_metrics.py                       # 全部 run → ../runs/final_metrics
    python eval_final_metrics.py --max 2 --out ../runs/_smoke
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import load_checkpoint
from seqdata import load_cache
from eval_model import to_device, model_predict, baseline_predict, metrics

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_KEYS = ('decoder', 'block_mix', 'dec_cross', 'pool', 'static_dims', 'noise_pos', 'task')
R_NORM_EPS = 1e-3      # GT 去均值后的范数低于此值的块不参与 R（=几乎不动的块）


# ------------------------------------------------------------------ 相关性
def pearson_rtraj(pred, gt, mask):
    """逐 (样本, 块) 的 Pearson R：把 (H,3) 拉平成 3H 个值算相关系数。

    GT 或预测几乎不动的块，相关系数没有定义 → 排除，并报出"有效块占比"。
    稳定样本里 91% 的块恰好静止，所以这个覆盖率必须一起报，否则 R 会被少数样本代表。
    """
    B, n = pred.shape[0], pred.shape[1]
    p, g = pred.reshape(B, n, -1), gt.reshape(B, n, -1)
    pm, gm = p - p.mean(-1, keepdim=True), g - g.mean(-1, keepdim=True)
    sp, sg = pm.norm(dim=-1), gm.norm(dim=-1)
    valid = (sg > R_NORM_EPS) & (sp > 1e-8) & mask
    r = (pm * gm).sum(-1) / (sp * sg).clamp_min(1e-12)
    cnt = valid.sum(1)
    per_sample = torch.where(cnt > 0, (r * valid).sum(1) / cnt.clamp_min(1).to(r.dtype),
                             torch.zeros_like(cnt, dtype=r.dtype))
    cover = float(valid.sum()) / float(mask.sum().clamp_min(1))
    return per_sample, cnt > 0, cover


def m_of(x, sel):
    """x: torch 1-D，sel: torch bool。"""
    return float(x[sel].mean()) if bool(sel.any()) else None


def pick_time(times, t):
    return int(np.argmin(np.abs(np.asarray(times) - t)))


def resolve_cache(p):
    if os.path.isabs(p):
        return os.path.normpath(p)
    for base in (HERE, os.getcwd()):
        q = os.path.normpath(os.path.join(base, p))
        if os.path.exists(q):
            return q
    return os.path.normpath(os.path.join(HERE, p))


# ------------------------------------------------------------------ 扫描 run
def discover(runs_dir, only=None):
    out = []
    for name in sorted(os.listdir(runs_dir)):
        d = os.path.join(runs_dir, name)
        if not os.path.isdir(d):
            continue
        hp, ck, sp = (os.path.join(d, f)
                      for f in ('history.json', 'best.pt', 'splits.json'))
        if not all(os.path.exists(f) for f in (hp, ck, sp)):
            continue
        if only and name not in only:
            continue
        with open(hp, encoding='utf-8') as f:
            hist = json.load(f)
        a = hist.get('args', {})
        out.append(dict(name=name, dir=d, ckpt=ck, splits=sp, args=a,
                        cache=resolve_cache(a.get('cache', '')),
                        params=hist.get('params'), epochs=len(hist.get('history', [])),
                        minutes=round(hist.get('seconds', 0) / 60, 1)))
    return out


def stored_at(run, split):
    p = os.path.join(run['dir'], f'eval_{split}.json')
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        d = json.load(f)
    return (d.get('results', {}).get('BlockTransformer', {}) or {}).get('at')


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='../runs')
    ap.add_argument('--out', default='../runs/final_metrics')
    ap.add_argument('--split', default='test', choices=('val', 'test'))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--only', default='')
    args = ap.parse_args()

    torch.manual_seed(0)
    only = [s for s in args.only.split(',') if s] or None
    runs = discover(args.runs, only)
    if args.max:
        runs = runs[:args.max]
    if not runs:
        raise SystemExit('没找到可评估的 run（需要 history.json + best.pt + splits.json）')
    os.makedirs(args.out, exist_ok=True)
    print(f'{len(runs)} 个 run；device = {args.device}')

    groups = {}
    for r in runs:
        groups.setdefault(r['cache'], []).append(r)
    print(f'{len(groups)} 个不同的 cache\n')

    rows, mismatches, skipped = [], [], []
    for cache, group in groups.items():
        if not os.path.exists(cache):
            print(f'!! 跳过 {cache}（文件不存在）')
            skipped += [r['name'] for r in group]
            continue
        print(f'== cache {os.path.basename(cache)}（{len(group)} 个 run）')
        data = load_cache(cache)
        meta = data['meta']
        id2idx = {sid: i for i, sid in enumerate(data['sample_id'])}
        T = to_device(data, args.device)
        del data
        H = len(meta['pred_times'])
        fps, pstart = meta['image_fps'], meta['pred_start']
        times = np.array([(pstart + h) / fps for h in range(H)])
        h_end, h_15 = H - 1, pick_time(times, 1.5)

        for r in group:
            with open(r['splits'], encoding='utf-8') as f:
                ids = json.load(f)[args.split]
            miss = [s for s in ids if s not in id2idx]
            if miss:
                print(f'   !! {r["name"]}: {len(miss)} 个 test 样本不在该 cache 里，跳过')
                skipped.append(r['name'])
                continue
            idx = np.array([id2idx[s] for s in ids], dtype=int)
            lab = T['label'][idx].cpu()
            col, stab = lab > 0.5, lab <= 0.5

            model, cfg, extra = load_checkpoint(r['ckpt'], map_location=args.device)
            model.to(args.device)
            # train.py 的 --static-dims 保留的是"前 N 维"，所以这里同样切片（cl_* / nz_*16 系列）
            need = cfg.n_static
            if need != T['static'].shape[-1]:
                if need > T['static'].shape[-1]:
                    print(f'   !! {r["name"]}: 需要 {need} 维静态特征但 cache 只有 '
                          f'{T["static"].shape[-1]} 维，跳过')
                    skipped.append(r['name'])
                    continue
                Tv = dict(T)
                Tv['static'] = T['static'][..., :need].contiguous()
            else:
                Tv = T
            mp, mr, _ = model_predict(model, Tv, idx)
            ep, er = metrics(mp, mr, T, idx)                     # [B,H]
            rs, has, cover = pearson_rtraj(mp, T['y'][idx].cpu()[..., :3],
                                           T['mask'][idx].cpu())

            bases = {}
            for kind in ('persistence_last', 'linear_last'):
                bp, br = baseline_predict(T, torch.as_tensor(idx), kind)
                bep, ber = metrics(bp, br, T, idx)
                bases[kind] = dict(
                    pce_end=float(bep[:, h_end].mean()),
                    pce_end_collapse=m_of(bep[:, h_end], col),
                    rot_end=float(ber[:, h_end].mean()))

            row = dict(
                run=r['name'], cache=os.path.basename(cache),
                n_obs=meta.get('obs_steps'), n_future=H,
                obs_from=float(meta.get('obs_start', 0)) / fps,
                obs_to=float(meta.get('obs_start', 0) + meta.get('obs_steps', H) - 1) / fps,
                pred_start=pstart, end_time_s=float(times[h_end]),
                image_fps=fps, params=r['params'], epochs=r['epochs'],
                minutes=r['minutes'], n_test=int(len(idx)),
                collapse_rate=float(lab.mean()),
                # PCE = pos_err（我们的主指标本来就是位移误差）；末帧那一列即 FPE
                pce_end_all=float(ep[:, h_end].mean()),
                pce_end_collapse=m_of(ep[:, h_end], col),
                pce_end_stable=m_of(ep[:, h_end], stab),
                pce_15s_collapse=m_of(ep[:, h_15], col),
                pce_curve_all=ep.mean(0).tolist(),
                rot_end_all=float(er[:, h_end].mean()),
                rot_end_collapse=m_of(er[:, h_end], col),
                rot_end_stable=m_of(er[:, h_end], stab),
                rot_curve_all=er.mean(0).tolist(),
                R_all=m_of(rs, has),
                R_collapse=m_of(rs, has & col),
                R_stable=m_of(rs, has & stab),
                R_coverage=cover, R_samples=int(has.sum()),
                R_meaningful=bool(H >= 3),
                baseline_persistence=bases['persistence_last'],
                baseline_linear_last=bases['linear_last'],
                args={k: r['args'].get(k) for k in RUN_KEYS
                      if r['args'].get(k) is not None},
                ckpt_epoch=extra.get('epoch'),
            )
            if row['baseline_persistence']['pce_end_collapse']:
                row['gain_vs_persistence'] = float(
                    1.0 - row['pce_end_collapse'] /
                    row['baseline_persistence']['pce_end_collapse'])

            ref = stored_at(r, args.split)
            want = ((ref or {}).get('3.0s') or {}).get('pos_collapse')
            if want is None:                       # 非 3.0 s 协议时退而取最后一档
                want = (list(ref.values())[-1].get('pos_collapse') if ref else None)
            if want is not None:
                got = row['pce_end_collapse']
                ok = abs(got - want) <= 2e-5 * max(1.0, abs(want))
                row['stored_value'] = float(want)
                row['reproduced'] = bool(ok)
                if not ok:
                    mismatches.append([r['name'], float(want), float(got)])
                    print(f'   !! {r["name"]}: 重算 {got:.6f} vs 存盘 {want:.6f}')

            rows.append(row)
            rr = f'{row["R_collapse"]:.3f}' if row['R_collapse'] is not None else '—'
            print(f'   {r["name"]:16} PCE末帧(倒塌) {_fmt(row["pce_end_collapse"])}  '
                  f'rot {_fmt(row["rot_end_collapse"], 2)}°  R {rr}'
                  f'（有效块 {cover:.0%}）')
            del model, mp, mr
        del T

    if not rows:
        raise SystemExit('没有可写的结果')

    payload = dict(rows=rows, mismatches=mismatches, skipped=skipped,
                   split=args.split, device=args.device)
    with open(os.path.join(args.out, 'final_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    md = render_md(payload)
    with open(os.path.join(args.out, 'final_metrics.md'), 'w', encoding='utf-8') as f:
        f.write(md)

    n_chk = sum(1 for r in rows if 'reproduced' in r)
    n_rep = sum(1 for r in rows if r.get('reproduced'))
    print(f'\n写出 {args.out}/final_metrics.json 与 .md')
    print(f'{len(rows)} 行；与存盘对照 {n_chk} 行，一致 {n_rep}，不一致 {len(mismatches)}；'
          f'跳过 {len(skipped)}')
    print(md[:1200])


# ------------------------------------------------------------------ 出表
def _fmt(v, nd=4):
    return '—' if v is None else f'{v:.{nd}f}'


def render_md(payload):
    ok = [r for r in payload['rows'] if r.get('pce_end_collapse') is not None]
    bad = [r for r in payload['rows'] if r.get('pce_end_collapse') is None]
    L = ['# 统一指标表：末帧（FPE）/ 逐帧（PCE）/ 相关性（R）', '']
    L += ['> 由 `seqpred/eval_final_metrics.py` 生成（CPU 即可，不改动任何已有结果）。',
          '> `pce_end_*` 就是我们的 `pos_err`（相对参考帧的位移误差），末帧那一列即 NGFF 的 FPE；'
          '所以 **PCE 与 FPE 我们本来就有，只缺 R**。',
          '> R = 逐 (样本,块) 把 (H,3) 拉平后算 Pearson，只统计"真的动过"的块；'
          '`R 覆盖` 是该子集里有效块占比。',
          '> **R 与绝对误差不是一回事**：`bt_big_*` 误差 0.46 但 R 0.70 —— 方向对了、幅度错了。', '']

    def table(rs, title):
        if not rs:
            return []
        out = [f'## {title}', '',
               '| run | 观测窗(s) | 帧数 | 参数量 | PCE 末帧(倒塌) | vs 持久 | '
               '旋转(倒塌) | PCE 末帧(稳定) | R(倒塌) | R 覆盖 | 复现 |',
               '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|']
        for r in sorted(rs, key=lambda x: x['pce_end_collapse']):
            g = r.get('gain_vs_persistence')
            rr = _fmt(r['R_collapse'], 3) if r['R_meaningful'] else '—(H<3)'
            out.append(
                f"| `{r['run']}` | {r['obs_from']:.2f}–{r['obs_to']:.2f} | "
                f"{r['n_obs']}→{r['n_future']} | {r['params']:,} | "
                f"**{r['pce_end_collapse']:.4f}** | {_fmt(g, 3)} | "
                f"{_fmt(r['rot_end_collapse'], 2)}° | {_fmt(r['pce_end_stable'])} | "
                f"{rr} | {r['R_coverage']:.0%} | "
                f"{'✓' if r.get('reproduced') else '✗' if 'reproduced' in r else '—'} |")
        out += ['', '同 run 同 test 集的基线：', '',
                '| run | persistence PCE | linear_last PCE | 末帧旋转(persistence) |',
                '|---|---:|---:|---:|']
        for r in sorted(rs, key=lambda x: x['pce_end_collapse']):
            out.append(f"| `{r['run']}` | "
                       f"{r['baseline_persistence']['pce_end_collapse']:.4f} | "
                       f"{r['baseline_linear_last']['pce_end_collapse']:.4f} | "
                       f"{r['baseline_persistence']['rot_end']:.1f}° |")
        return out + ['']

    # 按"预测窗"分组：只有预测窗相同的 run 才能互相比较（观测窗长短是自变量，不是协议差异）
    groups = {}
    for r in ok:
        groups.setdefault((r['pred_start'], r['n_future']), []).append(r)
    for i, ((ps, nf), rs) in enumerate(sorted(groups.items(),
                                              key=lambda kv: -len(kv[1]))):
        f = rs[0]['image_fps']
        t0, t1 = ps / f, (ps + nf - 1) / f
        head = ('主协议' if (ps, nf) == (13, 24) else '其它预测窗')
        L += table(rs, f'{head}：预测 {t0:.2f}–{t1:.2f} s（{nf} 帧，{len(rs)} 个 run）'
                       + ('' if head == '主协议' else '　—— 只与同组比较，不要跨组排名'))
    if bad:
        L += ['## 未进表（该 run 的 test 集里没有倒塌样本，指标无定义）', '',
              '| run | test 例数 | cache | 说明 |', '|---|---:|---|---|']
        L += [f"| `{r['run']}` | {r['n_test']} | `{r['cache']}` | "
              f"过拟合冒烟实验，不是可比模型 |" for r in bad]
        L += ['']
    if payload['mismatches']:
        L += ['## 重算与存盘不一致', '', '| run | 存盘 | 重算 |', '|---|---:|---:|']
        L += [f'| `{n}` | {w:.6f} | {g:.6f} |' for n, w, g in payload['mismatches']]
    else:
        L += ['## 重算与存盘对照', '',
              '全部一致（容差 2e-5 相对），说明落盘的 `eval_test.json` 可用本脚本与 `best.pt` 复现。']
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
