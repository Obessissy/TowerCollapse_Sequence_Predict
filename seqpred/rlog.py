"""rlog.py -- pull the tail of remote training logs and show train/val/err trajectories.

Remote logs live under /root/autodl-tmp/Cognitive_Proj/work/runs/<tag>.log and are
written by python (-u), so they are UTF-8. This script prints the same table as
gap.py but for remote runs, via ssh.
"""
import subprocess
import sys

HOST = 'root@connect.cqa1.seetacloud.com'
PORT = '37363'
BASE = '/root/autodl-tmp/Cognitive_Proj/work/runs'


def sh(cmd):
    r = subprocess.run(['ssh', '-p', PORT, '-o', 'BatchMode=yes', HOST, cmd],
                       capture_output=True, text=True, encoding='utf-8',
                       errors='replace', timeout=120)
    return r.stdout + r.stderr


def main():
    tags = sys.argv[1:] or ['modeA', 'modeB']
    for tag in tags:
        txt = sh(f'cat {BASE}/{tag}.log 2>/dev/null')
        rows = []
        for line in txt.splitlines():
            if not line.startswith('ep'):
                continue
            try:
                parts = line.split('|')
                ep = int(parts[0].split()[1])
                tr = float(parts[2].split()[1])
                val = float(parts[3].split()[1])
                err = float(line.split('误差')[1].split()[0])
                sec = float(line.split('|')[-1].split()[0].rstrip('s'))
                rows.append((ep, tr, val, err, sec, line.strip().endswith('*')))
            except Exception:
                continue
        if not rows:
            print(f'{tag}: 无数据')
            continue
        best = min(rows, key=lambda r: r[2])
        print(f'===== {tag}  ({len(rows)} 轮, {rows[-1][4]:.0f}s/轮)')
        print(f'{"ep":>4}{"train":>9}{"val":>9}{"gap":>9}{"误差":>9}')
        for r in rows[-6:]:
            print(f'{r[0]:>4}{r[1]:>9.4f}{r[2]:>9.4f}{r[2] - r[1]:>+9.4f}{r[3]:>9.4f}')
        tail = [r[2] for r in rows[-5:]]
        print(f'  最优 val ep{best[0]} = {best[2]:.4f}（当时误差 {best[3]:.4f}）')
        print(f'  最后 5 轮 val: {tail[0]:.4f} → {tail[-1]:.4f}  '
              f'({"在降" if tail[-1] < tail[0] else "走平/回升"})')
        print()


if __name__ == '__main__':
    main()
