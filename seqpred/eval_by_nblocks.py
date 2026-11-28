"""eval_by_nblocks.py —— 实验 A 的核心分析：**预测误差随块数怎么变**。

这是"复杂塔"真正要回答的问题，不是"能不能跑通"，而是：
  * 模型在 12–18 块上还准吗？
  * 误差随块数是线性恶化、还是某个块数之后崩掉？
  * 只在 ≤9 块上训练过的模型，直接拿来测 12+ 块会掉多少？（模型对块数没有 embedding，
    所以这个"零样本迁移"是能测的）

输出三张表：按块数分档的 err_pos / 按层数分档 / 以及与原块数分布的对比。

用法：
    python eval_by_nblocks.py --cache ..\\data\\cache\\v5_tall_k13_h24_g2.npz \\
        --splits ..\\data\\cache\\splits_v5tall.json --ckpt ..\\runs\\v5tall_s0\\best.pt
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--splits', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--nblocks-file', default=None,
                    help='数据集 index.jsonl，用于把 sample_id 映射到块数/层数')
    ap.add_argument('--root', nargs='+', default=None,
                    help='数据集根（可多个，各含 index.jsonl）')
    ap.add_argument('--json-out', default=str(ROOT / 'runs' / 'eval_by_nblocks.json'))
    a = ap.parse_args()

    import torch
    from block_transformer import load_checkpoint
    from eval_model import match_static, metrics, model_predict, to_device
    from seqdata import load_cache

    _lc = load_cache(a.cache)
    cache = _lc[0] if isinstance(_lc, tuple) else _lc
    with open(a.splits, encoding='utf-8') as f:
        sp = json.load(f)
    names = set(map(str, sp[a.split] if isinstance(sp, dict) else sp))
    ids = [str(s) for s in cache['sample_id']]
    idx = np.asarray([i for i, s in enumerate(ids) if s in names], int)
    if len(idx) == 0:
        raise SystemExit('split 里没有样本落在 cache 中')

    # sample_id -> (n_blocks, layers)
    info = {}
    if a.root:
        roots = a.root if isinstance(a.root, (list, tuple)) else [a.root]
        for root in roots:
            p = Path(root) / 'index.jsonl'
            if not p.exists():
                continue
            for line in p.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get('status') == 'ok':
                    info[r['sample_id']] = (int(r['n_blocks']), int(r['layers']))
    if not info:
        raise SystemExit('需要 --root 提供 index.jsonl（拿块数/层数）')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, cfg, _ = load_checkpoint(a.ckpt, map_location='cpu')
    model.to(device).eval()
    T = to_device(match_static(cache, cfg), device)
    T = {k: (v[idx] if k in ('static', 'obs', 'adj', 'edge_feat', 'mask', 'y', 'label')
             else v) for k, v in T.items()}
    pp, pr, _ = model_predict(model, T, np.arange(len(idx)))
    ep, _er = metrics(pp, pr, T, np.arange(len(idx)))     # [B,H]
    ep = ep.cpu().numpy() if hasattr(ep, 'cpu') else np.asarray(ep)

    rows = []
    lab = None
    try:
        lab = np.asarray(T['label'].cpu()).reshape(-1)
    except Exception:
        lab = np.zeros(len(idx))
    for k, i in enumerate(idx):
        sid = ids[i]
        nb, ly = info.get(sid, (0, 0))
        rows.append((nb, ly, float(ep[k].mean()), float(ep[k][-1]),
                     int(lab[k]) if lab is not None else -1))

    # 块数与"会不会塌"是**纠缠**的：块越多塔越高越容易塌，而塌的样本本来就难。
    # 所以每档必须同时报崩塌率与"只看塌的"误差，否则会把难度误当成规模效应。
    print(f'{len(rows)} 个测试样本，ckpt={Path(a.ckpt).parent.name}')
    print(f'\n{"块数":>4}{"样本":>7}{"崩塌率":>8}{"误差(全部)":>12}'
          f'{"误差(仅塌)":>12}{"误差(仅稳)":>12}{"末帧":>9}')
    by_nb = defaultdict(list)
    for nb, ly, e, el, y in rows:
        by_nb[nb].append((e, el, y))
    for nb in sorted(by_nb):
        v = by_nb[nb]
        e = np.array([x[0] for x in v])
        el = np.array([x[1] for x in v])
        y = np.array([x[2] for x in v])
        col = e[y == 1].mean() if (y == 1).any() else float('nan')
        stb = e[y == 0].mean() if (y == 0).any() else float('nan')
        print(f'{nb:>4}{len(v):>7}{y.mean() * 100:>7.0f}%{e.mean():>12.4f}'
              f'{col:>12.4f}{stb:>12.4f}{el.mean():>9.4f}')

    print(f'\n{"层数":>4}{"样本":>7}{"误差(全时程)":>14}')
    by_ly = defaultdict(list)
    for nb, ly, e, el, y in rows:
        by_ly[ly].append(e)
    for ly in sorted(by_ly):
        print(f'{ly:>4}{len(by_ly[ly]):>7}{np.mean(by_ly[ly]):>14.4f}')

    # 与"≤9 块"（原数据集规模）对比，看外推代价
    small = [e for nb, ly, e, el, y in rows if nb <= 9]
    big = [e for nb, ly, e, el, y in rows if nb >= 12]
    print(f'\n≤9 块: n={len(small)} 误差 {np.mean(small):.4f}' if small else '\n≤9 块: 无样本')
    print(f'≥12 块: n={len(big)} 误差 {np.mean(big):.4f}' if big else '≥12 块: 无样本')
    if small and big:
        print(f'外推代价: {np.mean(big) / np.mean(small):.2f}×')

    out = Path(a.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _sub(v, want):
        """该档里只取 collapse==want 的样本的误差均值（没有就 NaN）。"""
        sel = [x[0] for x in v if x[2] == want]
        return float(np.mean(sel)) if sel else float('nan')

    json.dump(dict(ckpt=a.ckpt, n=len(rows),
                   by_nblocks={int(k): dict(n=len(v),
                                            collapse=float(np.mean([x[2] for x in v])),
                                            err_all=float(np.mean([x[0] for x in v])),
                                            err_collapse=_sub(v, 1),
                                            err_stable=_sub(v, 0),
                                            err_last=float(np.mean([x[1] for x in v])))
                               for k, v in by_nb.items()},
                   by_layers={int(k): dict(n=len(v), err_all=float(np.mean(v)))
                              for k, v in by_ly.items()}),
              open(out, 'w'), indent=2)
    print(f'\n[写] {out}')


if __name__ == '__main__':
    main()
