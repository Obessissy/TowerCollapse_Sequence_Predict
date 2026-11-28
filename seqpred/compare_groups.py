"""把多个 run 的分组评估（`eval_by_group.json`）并成一张对比表。

用来回答"新加的静态特征到底帮到了谁"：材质 / 难度档 / 重力 / 块数 四个切面，
每格是该子集在 3.0 s 处的平均位置误差（仅倒塌样本），括号里是相对基准 run 的变化。

用法：
    python compare_groups.py --runs g2_s16 g2_s24 g2_s25 g2_s28
    python compare_groups.py --runs g2_s16 g2_s25 --ref g2_s16 --out ../runs/g2_ab.md
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = (('material', '材质'), ('tier', '难度档'), ('gravity', '重力'),
        ('n_blocks', '块数'))


def load_run(runs_dir, name):
    d = os.path.join(runs_dir, name)
    g = os.path.join(d, 'eval_by_group.json')
    e = os.path.join(d, 'eval_test.json')
    out = dict(name=name, groups=None, overall=None)
    if os.path.exists(g):
        with open(g, encoding='utf-8') as f:
            out['groups'] = json.load(f)
    if os.path.exists(e):
        with open(e, encoding='utf-8') as f:
            r = json.load(f)
        bt = (r.get('results', {}).get('BlockTransformer') or {})
        at = (bt.get('at') or {}).get('3.0s') or {}
        out['overall'] = dict(pos_all=at.get('pos_all'),
                              pos_collapse=at.get('pos_collapse'),
                              rot_collapse=at.get('rot_collapse'),
                              n_test=r.get('n_samples'),
                              collapse_rate=r.get('collapse_rate'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--runs-dir', default=os.path.join(HERE, '..', 'runs'))
    ap.add_argument('--ref', default=None, help='相对谁算变化（默认第一个 run）')
    ap.add_argument('--out', default='', help='把 markdown 写到这个文件')
    args = ap.parse_args()

    runs = [load_run(args.runs_dir, n) for n in args.runs]
    ref_name = args.ref or runs[0]['name']
    ref = next((r for r in runs if r['name'] == ref_name), runs[0])

    L = ['# 分组对比：' + ' / '.join(r['name'] for r in runs), '',
         f'> 数值 = 3.0 s 处平均位置误差（÷块最短边，仅倒塌样本）；'
         f'括号内为相对 `{ref_name}` 的变化。', '']

    # 总体
    L += ['## 总体', '',
          '| run | test 例数 | 3.0s 全体 | 3.0s 仅倒塌 | 3.0s 旋转(倒塌) | 相对变化 |',
          '|---|---:|---:|---:|---:|---:|']
    for r in runs:
        o = r['overall'] or {}
        refv = (ref['overall'] or {}).get('pos_collapse')
        v = o.get('pos_collapse')
        d = (f'{100 * (v / refv - 1):+.1f}%' if (v and refv) else '—')
        L.append(f"| `{r['name']}` | {o.get('n_test', '—')} | "
                 f"{_f(o.get('pos_all'))} | **{_f(v)}** | {_f(o.get('rot_collapse'), 2)}° | {d} |")
    L.append('')

    # 各切面
    for key, title in KEYS:
        rows = []
        for r in runs:
            st = (r['groups'] or {}).get(key) or {}
            if st:
                rows.append((r['name'], st))
        if not rows:
            continue
        names = []
        for _, st in rows:
            for k in st:
                if k not in names:
                    names.append(k)
        names.sort(key=str)
        L += [f'## 按{title}', '',
              '| 分组 | n | ' + ' | '.join(f'`{n}`' for n, _ in rows) + ' |',
              '|---|---:|' + '---:|' * len(rows)]
        for nm in names:
            n = next((st[nm]['n'] for _, st in rows if nm in st), '—')
            cells = []
            for rn, st in rows:
                if nm not in st:
                    cells.append('—')
                    continue
                v = st[nm]['pos']
                r0 = (dict(rows)[ref_name] if ref_name in dict(rows) else rows[0][1]).get(nm)
                if r0 and r0['pos']:
                    cells.append(f'{v:.4f} ({100 * (v / r0["pos"] - 1):+.1f}%)')
                else:
                    cells.append(f'{v:.4f}')
            L.append(f'| {nm} | {n} | ' + ' | '.join(cells) + ' |')
        L.append('')

    text = '\n'.join(L)
    print(text)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
        print(f'\n写出 {args.out}')


def _f(v, nd=4):
    return '—' if v is None else f'{v:.{nd}f}'


if __name__ == '__main__':
    main()
