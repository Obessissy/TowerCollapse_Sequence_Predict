"""train_speed.py -- report epoch time / progress of the running training jobs."""
import json
import pathlib
import time

for d in ['v5tall4_base', 'v5tall4_big']:
    p = pathlib.Path('runs') / d / 'history.json'
    if not p.exists():
        print(f'{d}: 还没有 history.json（仍在第 1 轮或尚未开始）')
        continue
    h = json.load(open(p, encoding='utf-8'))
    eps = h.get('epochs') if isinstance(h, dict) else h
    if not eps:
        print(f'{d}: history 为空')
        continue
    keys = list(eps[-1].keys())
    tkey = next((k for k in ('sec', 'time', 'dt', 'epoch_sec', 'wall_s') if k in keys), None)
    ts = [float(e[tkey]) for e in eps if e.get(tkey)] if tkey else []
    print(f'{d}: {len(eps)} epochs' + (f' | 每轮中位 {sorted(ts)[len(ts)//2]:.1f}s, 最近 {ts[-1]:.1f}s' if ts else ''))
    if ts:
        print(f'   估计总时长: 每轮 {sorted(ts)[len(ts)//2]:.1f}s × 90 轮 ≈ {sorted(ts)[len(ts)//2]*90/60:.0f} 分钟（按早停 ~90 轮算）')
    print(f'   记录字段: {keys[:10]}')
    print(f'   最新 val: ' + ', '.join(f'{k}={v:.5f}' for k, v in eps[-1].items()
                                  if isinstance(v, (int, float)) and 'val' in k.lower()))
    mtime = time.strftime('%H:%M:%S', time.localtime(p.stat().st_mtime))
    print(f'   最后写入 {mtime}')
