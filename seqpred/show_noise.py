"""把 noise_sweep.json 打印成便于粘贴进报告的表格（含相对退化倍数）。"""
import json
import sys

ORDER = ['attn16', 'attn24', 'gnn24', 'indep16', 'ode24',
         'nz_a16', 'nz_a24', 'nz_g16', 'nz_g24', 'nz_i16',
         'cl_a16', 'cl_na16', 'cl_i16', 'nz_na16',
         'linear_last', 'persistence_last']


def ordered(names):
    """先按已知顺序，再把 JSON 里出现但没登记的名字追加在后面（不会漏模型）。"""
    return ([m for m in ORDER if m in names]
            + [m for m in names if m not in ORDER])


def main(path):
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    for sw in d['sweeps']:
        r = d['sweeps'][sw]
        v = r['values']
        order = ordered(list(r['models']))
        print(f'\n== {sw}  (扫描 {r["key"]}) 值 = {[f"{x:g}" for x in v]}')
        for m in order:
            ser = r['models'][m]
            cells = '  '.join(f"{s['pos_collapse_last']:.4f}" for s in ser)
            deg = ser[-1]['pos_collapse_last'] / max(1e-9, ser[0]['pos_collapse_last'])
            print(f'  {m:16s} {cells}   {deg:.2f}x')
        # 同一列里最好的
        for j, x in enumerate(v):
            cand = [(r['models'][m][j]['pos_collapse_last'], m) for m in order
                    if m not in ('linear_last', 'persistence_last')]
            best = min(cand)
            print(f'    最好 @ {r["key"]}={x:g}: {best[1]} = {best[0]:.4f}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '../runs/noise_phase2/noise_sweep.json')
