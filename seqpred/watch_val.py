"""watch_val.py -- live view of a training run's validation loss.

`history.json` is only written when training ends, so the live source is the log
file (stdout redirect), whose epoch lines look like:

    ep  10 | lr 3.00e-04 | train 0.5609 | val 0.4464 (pos 0.2639 rot 0.1825) | 误差 0.534 edge / 20.3° | 66.1s *

`*` marks a new best. This script parses those and answers the only question that
matters mid-run: is val still improving, and how many epochs until early stop?

Usage:
    python watch_val.py --run v5tall5_big            # one-shot report
    python watch_val.py --run v5tall5_big --watch 20 # refresh every 20 s
    python watch_val.py --log ..\\runs\\x.log
"""
import argparse
import pathlib
import re
import time

# ep  10 | lr ... | train 0.5609 | val 0.4464 (pos ... rot ...) | 误差 0.534 edge / 20.3° | 66.1s *
LINE = re.compile(
    r'ep\s+(\d+).*?train\s+([\d.]+).*?val\s+([\d.]+).*?误差\s+([\d.]+)\s*edge.*?([\d.]+)s\s*(\*?)')


def read_text_any(path):
    """PowerShell 的 `*>` 重定向会把输出写成 UTF-16LE；python 的 stdout 重定向是 UTF-8。
    两种都可能，所以按 BOM/内容嗅探，别让编码问题把监控脚本搞瞎。"""
    b = pathlib.Path(path).read_bytes()
    if b[:2] in (b'\xff\xfe', b'\xfe\xff'):
        return b.decode('utf-16', errors='replace')
    for enc in ('utf-8-sig', 'utf-8', 'gbk'):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode('utf-8', errors='replace')


def parse(path):
    rows = []
    p = pathlib.Path(path)
    if not p.exists():
        return rows
    for line in read_text_any(p).splitlines():
        m = LINE.search(line)
        if m:
            rows.append(dict(ep=int(m.group(1)), train=float(m.group(2)),
                             val=float(m.group(3)), err=float(m.group(4)),
                             sec=float(m.group(5)), star=m.group(6) == '*'))
    return rows


def report(log, patience=30):
    rows = parse(log)
    if not rows:
        print(f'{log}: 还没有带 epoch 的行（可能仍在第 1 轮）')
        return False
    best = min(rows, key=lambda r: r['val'])
    cur = rows[-1]
    since = cur['ep'] - best['ep']
    # 只取 val 改善过的点来看趋势
    print(f'--- {pathlib.Path(log).name} ---')
    print(f'  当前   ep {cur["ep"]:>3}  train {cur["train"]:.4f}  '
          f'val {cur["val"]:.4f}  误差 {cur["err"]:.4f}  ({cur["sec"]:.0f}s/轮)')
    print(f'  最优   ep {best["ep"]:>3}  val {best["val"]:.4f}')
    print(f'  距最优 {since} 轮未改善   patience {patience} → '
          f'{"还会再跑 " + str(patience - since) + " 轮" if since < patience else "该早停了"}')
    tail = rows[-8:]
    print('  最近 8 轮 val: ' + '  '.join(f'{r["val"]:.4f}{"*" if r["star"] else ""}'
                                        for r in tail))
    if len(tail) >= 2:
        d = tail[-1]['val'] - tail[-2]['val']
        print(f'  最近一轮变化 {d:+.5f}  ' +
              ('（在降）' if d < 0 else '（在升）'))
    return cur['ep'] > best['ep'] or True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None, help='run 目录名，如 v5tall5_big')
    ap.add_argument('--log', default=None, help='直接给日志路径')
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--watch', type=float, default=0, help='每 N 秒刷新一次')
    a = ap.parse_args()

    log = a.log
    if log is None:
        if a.run is None:
            raise SystemExit('需要 --run 或 --log')
        log = str(pathlib.Path('..') / 'runs' / f'{a.run}.log')

    if a.watch <= 0:
        report(log, a.patience)
        return
    try:
        while True:
            print('\033[2J\033[H', end='')      # 清屏（Windows Terminal 支持）
            print(time.strftime('%H:%M:%S'), end='   ')
            report(log, a.patience)
            time.sleep(a.watch)
    except KeyboardInterrupt:
        print('\n停止')


if __name__ == '__main__':
    main()
