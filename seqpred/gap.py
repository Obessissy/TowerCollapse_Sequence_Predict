"""gap.py -- print the last few epochs of one or more runs with the train/val gap.

Purpose: decide whether a run is overfitting. Careful: `train` includes dropout while
`val` does not, so train is normally a bit HIGHER than val -- that alone is not
overfitting. The real signal is val stagnating/rising while train keeps falling.
"""
import pathlib
import re
import sys

LINE = re.compile(
    r'ep\s+(\d+).*?train\s+([\d.]+).*?val\s+([\d.]+).*?误差\s+([\d.]+)\s*edge.*?([\d.]+)s\s*(\*?)')


def parse(p):
    b = pathlib.Path(p).read_bytes()
    t = (b.decode('utf-16', 'replace') if b[:2] in (b'\xff\xfe', b'\xfe\xff')
         else b.decode('utf-8', 'replace'))
    out = []
    for line in t.splitlines():
        m = LINE.search(line)
        if m:
            out.append(dict(ep=int(m.group(1)), tr=float(m.group(2)),
                            val=float(m.group(3)), err=float(m.group(4)),
                            sec=float(m.group(5)), star=bool(m.group(6))))
    return out


ROOT = pathlib.Path(__file__).resolve().parent.parent / 'runs'


def main():
    names = sys.argv[1:] or ['v5tall6_struct', 'v5tall6_base']
    for name in names:
        p = ROOT / f'{name}.log'
        if not p.exists():
            print(f'{name}: 没有日志')
            continue
        r = parse(p)
        if not r:
            print(f'{name}: 还没有 epoch 行')
            continue
        print(f'===== {name}  (共 {len(r)} 轮)')
        print(f'{"ep":>4}{"train":>9}{"val":>9}{"gap":>9}{"误差":>9}')
        for d in r[-6:]:
            print(f'{d["ep"]:>4}{d["tr"]:>9.4f}{d["val"]:>9.4f}'
                  f'{d["val"] - d["tr"]:>+9.4f}{d["err"]:>9.4f}')
        best = min(r, key=lambda d: d['val'])
        tail = [d['val'] for d in r[-5:]]
        trend = '在降' if tail[-1] < tail[0] else '走平/回升'
        print(f'  最优 val: ep{best["ep"]} = {best["val"]:.4f}')
        print(f'  最后 5 轮 val 趋势: {trend}（{tail[0]:.4f} → {tail[-1]:.4f}）')
        print(f'  注意：dropout 让 train 天然高于 val，"train<val" 不代表过拟合；'
              f'真正的信号是 val {trend} 而 train 仍在降。')
        print()


if __name__ == '__main__':
    main()
