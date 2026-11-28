"""按材质 / 难度档 / 重力 拆分误差（不需要重训，纯评估）。

用法：
    python eval_by_group.py --cache ../data/cache/v3v4_k13_h24_g.npz \
        --ckpt ../runs/bt_k13_struct/best.pt --data ../data/v3_scale3 --out ../runs/bt_k13_struct
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import load_checkpoint
from eval_model import metrics, match_static, model_predict, to_device
from seqdata import load_cache


def load_meta(root):
    out = {}
    with open(os.path.join(root, 'index.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('status') == 'ok':
                out[r['sample_id']] = dict(material=r['material'], tier=r['tier'],
                                           gravity=r['gravity'], layers=r['layers'],
                                           n_blocks=r['n_blocks'],
                                           label=int(r['collapse_by_6s']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', nargs='+', required=True, help='数据集目录（读 index.jsonl 拿分组信息）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False

    meta_all = {}
    for d in args.data:
        meta_all.update(load_meta(d))
    data = load_cache(args.cache)
    T = to_device(data, args.device)
    splits = json.load(open(os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                                         'splits.json'), encoding='utf-8'))
    id2idx = {sid: i for i, sid in enumerate(data['sample_id'])}
    idx = np.array([id2idx[s] for s in splits['test']], dtype=int)
    labels = data['label'][idx]

    model, cfg, extra = load_checkpoint(args.ckpt, map_location=args.device)
    model.to(args.device)
    T = match_static(T, cfg)              # 老 run 只用前 N 维静态特征
    pp, pr, _ = model_predict(model, T, idx)
    ep, er = metrics(pp, pr, T, idx)          # [B,H]
    pos3 = ep[:, -1].numpy()
    rot3 = er[:, -1].numpy()

    rows = []
    for j, si in enumerate(idx):
        sid = str(data['sample_id'][si])
        # meta 里也有 label，用缓存里的 label 覆盖它，避免 dict() 关键字重复
        rec = dict(meta_all.get(sid, {}))
        rec.update(sample_id=sid, label=int(labels[j]), pos3=float(pos3[j]),
                   rot3=float(rot3[j]))
        rows.append(rec)

    def group(key, only_collapse=True):
        buckets = defaultdict(list)
        for r in rows:
            if only_collapse and r['label'] != 1:
                continue
            v = r.get(key)
            if v is None:
                continue
            if key == 'gravity':
                # index.jsonl 里的 gravity 单位是 m/s²，先换成重力倍数再分桶
                g = v / 9.81
                v = '低(<0.95g)' if g < 0.95 else ('中(0.95-1.05g)' if g < 1.05 else '高(>1.05g)')
            buckets[v].append(r)
        return buckets

    out = dict(run=os.path.abspath(args.ckpt), epoch=extra.get('epoch'),
               n_test=int(len(idx)), collapse=int(labels.sum()))
    print(f'test {len(idx)} 例（阳性 {int(labels.sum())}），3.0 s 仅倒塌子集：\n')
    for key, title in (('material', '材质'), ('tier', '难度档'), ('gravity', '重力'),
                       ('n_blocks', '块数')):
        buckets = group(key)
        if not buckets:
            continue
        print(f'【{title}】')
        print(f'  {"分组":14s} {"样本":>5} {"位置误差":>9} {"旋转(度)":>9}')
        stat = {}
        for name in sorted(buckets, key=lambda x: str(x)):
            g = buckets[name]
            pos = float(np.mean([r['pos3'] for r in g]))
            rot = float(np.mean([r['rot3'] for r in g]))
            stat[str(name)] = dict(n=len(g), pos=pos, rot=rot)
            print(f'  {str(name):14s} {len(g):5d} {pos:9.4f} {rot:9.2f}')
        out[key] = stat
        print()

    with open(os.path.join(args.out, 'eval_by_group.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, key, title in ((axes[0], 'material', '按材质'), (axes[1], 'tier', '按难度档'),
                           (axes[2], 'gravity', '按重力')):
        stat = out.get(key, {})
        if not stat:
            continue
        names = list(stat)
        vals = [stat[n]['pos'] for n in names]
        ax.bar([str(n) for n in names], vals, color='tab:blue', alpha=0.8)
        for i, v in enumerate(vals):
            ax.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        ax.set_title(f'{title}（3.0 s，仅倒塌）')
        ax.set_ylabel('位置误差（÷块最短边）')
        ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    p = os.path.join(args.out, 'eval_by_group.png')
    fig.savefig(p, dpi=140)
    plt.close(fig)
    print('saved', p)


if __name__ == '__main__':
    main()
