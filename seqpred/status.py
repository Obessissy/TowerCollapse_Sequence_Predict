"""status.py -- one command to see every training run at a glance.

Wraps the log parsing from watch_val.py and adds:
  * auto-discovery of all runs under runs/
  * "still running?" detection (log touched in the last 120 s)
  * ETA estimate from the measured sec/epoch and the early-stop rule
  * a compact table so several arms can be compared side by side

Usage:
    python status.py                 # 所有 run 一览
    python status.py --run v5tall6_struct   # 单个 run 的细节
    python status.py --watch 30      # 每 30 秒刷新
"""
import argparse
import pathlib
import re
import time

RUNS = pathlib.Path(__file__).resolve().parent.parent / 'runs'
LINE = re.compile(
    r'ep\s+(\d+).*?train\s+([\d.]+).*?val\s+([\d.]+).*?误差\s+([\d.]+)\s*edge.*?([\d.]+)s\s*(\*?)')


def read_text_any(path):
    """PowerShell `*>` 写的是 UTF-16LE，python 重定向是 UTF-8；两种都要能吃。"""
    b = pathlib.Path(path).read_bytes()
    if b[:2] in (b'\xff\xfe', b'\xfe\xff'):
        return b.decode('utf-16', errors='replace')
    for enc in ('utf-8-sig', 'utf-8', 'gbk'):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode('utf-8', errors='replace')


def parse(log):
    if not pathlib.Path(log).exists():
        return []
    rows = []
    for line in read_text_any(log).splitlines():
        m = LINE.search(line)
        if m:
            rows.append(dict(ep=int(m.group(1)), train=float(m.group(2)),
                             val=float(m.group(3)), err=float(m.group(4)),
                             sec=float(m.group(5)), star=m.group(6) == '*'))
    return rows


def alive(log, secs=120):
    p = pathlib.Path(log)
    return p.exists() and (time.time() - p.stat().st_mtime) < secs


def summary(name, patience=30):
    log = RUNS / f'{name}.log'
    rows = parse(log)
    if not rows:
        return None
    cur = rows[-1]
    best = min(rows, key=lambda r: r['val'])
    since = cur['ep'] - best['ep']
    live = alive(log)
    eta = ''
    if live:
        left = max(patience - since, 0)
        eta = f'{left * cur["sec"] / 60:.0f}'
    return dict(name=name, ep=cur['ep'], val=cur['val'], err=cur['err'],
                best_val=best['val'], best_ep=best['ep'], best_err=None,
                sec=cur['sec'], since=since, live=live, eta=eta)


def detail(name, patience):
    s = summary(name, patience)
    if s is None:
        print(f'{name}: 还没有带 epoch 的行（可能仍在第 1 轮）')
        return
    log = RUNS / f'{name}.log'
    rows = parse(log)
    print(f'--- {name} ---')
    print(f'  当前   ep {s["ep"]:>3}  train {rows[-1]["train"]:.4f}  '
          f'val {s["val"]:.4f}  误差 {s["err"]:.4f}  ({s["sec"]:.0f}s/轮)')
    print(f'  最优   ep {s["best_ep"]:>3}  val {s["best_val"]:.4f}')
    print(f'  距最优 {s["since"]} 轮   patience {patience} → '
          f'{"还需 ≤ " + s["eta"] + " 分钟" if s["live"] else "已结束"}')
    tail = rows[-8:]
    print('  最近 8 轮 误差: ' + '  '.join(f'{r["err"]:.4f}{"*" if r["star"] else ""}'
                                         for r in tail))
    ev = RUNS / name / 'best_eval.json'
    if ev.exists():
        import json
        j = json.load(open(ev, encoding='utf-8'))
        t = j.get('test') or {}
        print(f'  [已出结果] test err_pos={t.get("err_pos"):.4f}  '
              f'err_rot={t.get("err_rot"):.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--watch', type=float, default=0)
    a = ap.parse_args()

    while True:
        if a.watch > 0:
            print('\033[2J\033[H', end='')
        print(f'== {time.strftime("%H:%M:%S")}  '
              f'（* = 刷新最优；活着的判据 = 日志 120 秒内被写过）')
        if a.run:
            detail(a.run, a.patience)
        else:
            names = sorted({p.stem for p in RUNS.glob('*.log')})
            cols = []
            for n in names:
                s = summary(n, a.patience)
                if s:
                    cols.append(s)
            cols.sort(key=lambda s: (not s['live'], s['name']))
            print(f'{"run":<26}{"轮数":>5}{"val":>9}{"误差":>9}{"最优val":>10}'
                  f'{"@ep":>5}{"s/轮":>6}{"距最优":>7}{"ETA(min)":>9}  状态')
            for s in cols:
                print(f'{s["name"]:<26}{s["ep"]:>5}{s["val"]:>9.4f}{s["err"]:>9.4f}'
                      f'{s["best_val"]:>10.4f}{s["best_ep"]:>5}{s["sec"]:>6.0f}'
                      f'{s["since"]:>7}{s["eta"]:>9}  '
                      f'{"训练中" if s["live"] else "结束"}')
        if a.watch <= 0:
            break
        time.sleep(a.watch)


if __name__ == '__main__':
    main()
