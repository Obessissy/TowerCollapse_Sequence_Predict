"""乘法门的**发射前自检**：每种 gate 组合跑 2 个 epoch 的小过拟合，断言不 NaN。

为什么需要：2026-11-22 注意力门第一版把 `-1e9` 的 attention bias 和 bool 的
`src_key_padding_mask` 混用，导致 pad 块整行被屏蔽 → softmax 0/0 → **验证损失 nan**、
best.pt 永远不写、训练在早停后崩在"载入 best.pt"上。这种错误只花几十秒就能查出来，
但会让一个 30 分钟的 GPU 任务白跑，所以固化成脚本。

用法（CPU，约 1–2 分钟）：
    python test_gates.py            # 全部组合
    python test_gates.py --fast     # 只测 attn/gnn 两组
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CACHE = os.path.join(HERE, '..', 'data', 'cache', 'v3v4_k13_h24_g2.npz')
SPLITS = os.path.join(HERE, '..', 'data', 'cache', 'splits_v3test.json')
TMP = os.path.join(HERE, '..', 'runs', '_gatetest')

COMBOS = [
    ('attn_none', []),
    ('attn_support', ['--attn-gate', 'support']),
    ('attn_margin', ['--attn-gate', 'margin']),
    ('gnn_none', ['--block-mix', 'gnn']),
    ('gnn_margin', ['--block-mix', 'gnn', '--gnn-gate', 'margin']),
    ('gnn_frac', ['--block-mix', 'gnn', '--gnn-gate', 'margin_frac']),
    ('ode_euler', ['--decoder', 'ode', '--ode-euler']),
    ('ode_gate25', ['--decoder', 'ode', '--ode-euler', '--ode-gate', 'rest',
                    '--gate-dim', '25']),
    ('ode_gate26', ['--decoder', 'ode', '--ode-euler', '--ode-gate', 'rest',
                    '--gate-dim', '26']),
]


def run_one(name, extra):
    out = os.path.join(TMP, name)
    shutil.rmtree(out, ignore_errors=True)
    cmd = [PY, os.path.join(HERE, 'train.py'),
           '--cache', CACHE, '--splits-file', SPLITS,
           '--out', out, '--epochs', '2', '--patience', '3', '--batch', '4',
           '--device', 'cpu', '--overfit', '8', '--static-dims', '28'] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                       errors='replace', cwd=HERE)
    txt = (p.stdout or '') + (p.stderr or '')
    bad = []
    if p.returncode != 0:
        bad.append(f'退出码 {p.returncode}')
    low = txt.lower()
    for tok in ('nan', 'inf edge', 'error', 'traceback'):
        if tok in low:
            bad.append(f'输出里出现 {tok!r}')
    if not os.path.exists(os.path.join(out, 'best.pt')):
        bad.append('没写出 best.pt')
    for line in txt.splitlines():
        if line.startswith('ep ') or '位置误差' in line:
            last = line.strip()
    tail = [l.strip() for l in txt.splitlines() if l.startswith(('[val]', '[test]'))]
    return name, bad, tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true')
    args = ap.parse_args()
    combos = COMBOS[:3] + COMBOS[3:6] if args.fast else COMBOS

    os.makedirs(TMP, exist_ok=True)
    fails = 0
    print(f'自检 {len(combos)} 个组合（每个 2 epoch / 8 例 / CPU）\n')
    for name, extra in combos:
        name, bad, tail = run_one(name, extra)
        if bad:
            fails += 1
            print(f'  ✗ {name:14s} ' + '；'.join(bad))
        else:
            print(f'  ✓ {name:14s} ' + ' | '.join(tail))
    shutil.rmtree(TMP, ignore_errors=True)
    print(f'\n{"全部通过" if fails == 0 else f"{fails} 个失败"}')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
