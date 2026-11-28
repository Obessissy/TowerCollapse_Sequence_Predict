"""train_val_gap.py -- compare train vs val loss / timing between runs.

history.json layout: {'history': [...], 'params', 'best_val_state', 'seconds',
                      'noise', 'args', 'meta'}.
If the bigger model ends with a much lower train loss but a higher val loss, the
bottleneck is data volume, not capacity -- that decides the next move.
"""
import json
import pathlib


def summarize(tag, path):
    h = json.load(open(path, encoding='utf-8'))
    eps = h.get('history') or []
    if not eps:
        print(f'{tag}: history 为空')
        return
    keys = list(eps[0].keys())
    print(f'{tag}: {len(eps)} epochs, 总 {h.get("seconds", 0) / 60:.1f} 分钟, '
          f'参数 {h.get("params")}')
    print(f'   字段: {keys}')

    def col(*names):
        for n in names:
            if n in keys:
                v = [e[n] for e in eps if isinstance(e.get(n), (int, float))]
                return v
        return []

    tr = col('train', 'train_loss', 'loss')
    va = col('val', 'val_loss')
    if tr:
        print(f'   train loss 首 {tr[0]:.4f} → 末 {tr[-1]:.4f} 最低 {min(tr):.4f}')
    if va:
        print(f'   val   loss 首 {va[0]:.4f} → 末 {va[-1]:.4f} 最低 {min(va):.4f}')
    if tr and va:
        print(f'   **末轮 gap = {va[-1] - tr[-1]:+.4f}**（越大越过拟合）')
    tkey = next((k for k in ('sec', 'time', 'dt') if k in keys), None)
    if tkey:
        ts = [e[tkey] for e in eps if e.get(tkey)]
        print(f'   每轮 {sorted(ts)[len(ts) // 2]:.1f}s（中位）')


for tag, p in [('baseline 1.4M', 'runs/v5tall4_base/history.json'),
               ('big      8.2M', 'runs/v5tall4_big/history.json')]:
    if pathlib.Path(p).exists():
        summarize(tag, p)
        print()
