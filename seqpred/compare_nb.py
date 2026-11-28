"""compare_nb.py -- side-by-side per-block-count comparison of two models.

Used for the capacity experiment: baseline arch vs scaled-up arch on the SAME
cache/split, so the only difference is model size.

    python compare_nb.py runs/eval_nb_tall4_base.json runs/eval_nb_tall4_big.json
"""
import json
import sys


def load(p):
    return json.load(open(p, encoding='utf-8'))


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    na = sys.argv[1].split('/')[-1].replace('eval_nb_tall4_', '').replace('.json', '')
    nb = sys.argv[2].split('/')[-1].replace('eval_nb_tall4_', '').replace('.json', '')
    A, B = a['by_nblocks'], b['by_nblocks']
    keys = sorted(set(map(int, A)) | set(map(int, B)))

    print(f'A = {na}   B = {nb}')
    print(f'\n{"块数":>4}{"样本":>6}{"崩塌率":>8}'
          f'{"A 全部":>10}{"B 全部":>10}{"变化":>9}'
          f'{"A 仅塌":>9}{"B 仅塌":>9}{"变化":>9}')
    tot = {'a': 0.0, 'b': 0.0, 'na': 0, 'nb': 0}
    for k in keys:
        dA, dB = A.get(str(k)), B.get(str(k))
        if not dA or not dB:
            continue
        n = dA['n']
        col = dA.get('collapse', float('nan'))
        ea, eb = dA['err_all'], dB['err_all']
        ca = dA.get('err_collapse')
        cb = dB.get('err_collapse')
        def f(x):
            return f'{x:>9.4f}' if isinstance(x, float) and x == x else f'{"-":>9}'
        def rel(x, y):
            if not (isinstance(x, float) and isinstance(y, float)) or x != x or y != y:
                return f'{"-":>9}'
            return f'{(y - x) / max(x, 1e-9) * 100:>8.1f}%'
        print(f'{k:>4}{n:>6}{col * 100:>7.0f}%{ea:>10.4f}{eb:>10.4f}{rel(ea, eb)}'
              f'{f(ca)}{f(cb)}{rel(ca, cb)}')
        tot['a'] += ea * n
        tot['b'] += eb * n
        tot['na'] += n
        tot['nb'] += n

    pa, pb = a.get('n', 0), b.get('n', 0)
    print(f'\n整体 test err_pos: {na} = {a["by_nblocks"] and ""}', end='')
    ta = sum(v['err_all'] * v['n'] for v in A.values()) / max(sum(v['n'] for v in A.values()), 1)
    tb = sum(v['err_all'] * v['n'] for v in B.values()) / max(sum(v['n'] for v in B.values()), 1)
    print(f'{ta:.4f}  →  {nb} = {tb:.4f}  ({(tb - ta) / max(ta, 1e-9) * 100:+.1f}%)')


if __name__ == '__main__':
    main()
