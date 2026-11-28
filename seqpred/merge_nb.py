"""merge_nb.py -- average the per-block-count tables over several seeds.

Takes several eval_by_nblocks.py json outputs and prints mean +- std per bucket,
so the reportable numbers carry seed spread instead of a single run.
"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np


def main():
    paths = sys.argv[1:] or sorted(glob.glob('runs/eval_nb_tall3_s*.json'))
    runs = [json.load(open(p, encoding='utf-8')) for p in paths]
    print(f'{len(runs)} 个种子：' + ', '.join(p.split('/')[-1] for p in paths))

    # 每档收集各 seed 的指标
    bucket = defaultdict(lambda: defaultdict(list))
    for r in runs:
        for nb, d in r['by_nblocks'].items():
            nb = int(nb)
            for k in ('err_all', 'err_last', 'err_stable', 'err_collapse'):
                v = d.get(k)
                if v is not None and v == v:        # 跳过 NaN
                    bucket[nb][k].append(v)
            bucket[nb]['n'].append(d['n'])
            if 'collapse' in d:
                bucket[nb]['collapse'].append(d['collapse'])

    def ms(v):
        v = np.asarray(v, float)
        return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)

    print(f'\n{"块数":>4}{"样本":>6}{"崩塌率":>8}'
          f'{"误差(全部)":>10}{"±std":>8}{"误差(仅稳定)":>13}{"误差(仅倒塌)":>13}')
    for nb in sorted(bucket):
        b = bucket[nb]
        n = int(np.mean(b['n']))
        col = f'{np.mean(b["collapse"]) * 100:>7.0f}%' if b['collapse'] else '      -'
        m, s = ms(b['err_all'])
        stb = np.mean(b['err_stable']) if b['err_stable'] else float('nan')
        colm = np.mean(b['err_collapse']) if b['err_collapse'] else float('nan')
        print(f'{nb:>4}{n:>6}{col}{m:>10.4f}{s:>8.4f}'
              f'{stb:>13.4f}{colm:>13.4f}')


if __name__ == '__main__':
    main()
