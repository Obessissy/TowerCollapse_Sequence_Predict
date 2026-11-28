"""按配额从完整候选池里抽一个平衡子集（对齐 V7/V8 的"配额采样"做法）。

协议要求：候选池不预先指定标签，只有在标签确定后才按配额抽样。本脚本正是这一步。

用法：
    python balance.py --data ../data/v1 --rate 0.4
产出：
    <data>/index_balanced.jsonl
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--rate', type=float, default=0.4, help='目标阳性率')
    ap.add_argument('--cap', type=int, default=0, help='每档最多抽多少（0=不限）')
    ap.add_argument('--seed', type=int, default=20261113)
    args = ap.parse_args()

    root = os.path.abspath(args.data)
    rows = []
    with open(os.path.join(root, 'index.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('status') == 'ok':
                rows.append(r)

    rng = random.Random(args.seed)
    picked = []
    for tier in ('simple', 'medium', 'complex'):
        pos = [r for r in rows if r['tier'] == tier and r['collapse_by_6s'] == 1]
        neg = [r for r in rows if r['tier'] == tier and r['collapse_by_6s'] == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        # 在 rate 约束下取尽量多的样本：n_pos = rate*n_total 且 n_pos <= |pos|
        n_total = min(len(neg) + len(pos), int(min(len(pos) / max(args.rate, 1e-6),
                                                  len(neg) / max(1 - args.rate, 1e-6))))
        if args.cap:
            n_total = min(n_total, args.cap)
        n_pos = int(round(n_total * args.rate))
        n_neg = n_total - n_pos
        picked += pos[:n_pos] + neg[:n_neg]
        print(f'{tier:8s} pool pos={len(pos):4d} neg={len(neg):4d} -> '
              f'picked pos={n_pos:4d} neg={n_neg:4d}')

    picked.sort(key=lambda r: r['seed'])
    out = os.path.join(root, 'index_balanced.jsonl')
    with open(out, 'w', encoding='utf-8') as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    n_pos = sum(r['collapse_by_6s'] for r in picked)
    print(f'\n总 {len(picked)} 条，阳性 {n_pos}（{n_pos / len(picked):.1%}）-> {out}')


if __name__ == '__main__':
    main()
