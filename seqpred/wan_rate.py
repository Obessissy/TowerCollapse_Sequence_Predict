"""wan_rate.py -- one-shot: current size, 10 s delta, per-file progress, disk free."""
import os
import re
import subprocess
import time

D = '/root/autodl-tmp/wan'
LOG = '/root/autodl-tmp/wan_dl.log'


def du(p):
    try:
        return int(subprocess.check_output(['du', '-sb', p]).split()[0])
    except Exception:
        return 0


a = du(D)
time.sleep(10)
b = du(D)
print(f'total now      {b / 1e9:.2f} GB')
print(f'last 10s rate  {(b - a) / 1e7:.1f} MB/s')

if os.path.exists(LOG):
    txt = open(LOG, errors='replace').read()
    pats = re.findall(r'([\w.\-]+\.(?:safetensors|pth)):\s+\d+%\|[^|]*\|'
                      r'\s*([\d.]+[MG])/([\d.]+[MG])', txt)
    seen = {}
    for name, cur, tot in pats:
        seen[name] = (cur, tot)
    print('\nper-file progress (latest):')
    for name, (cur, tot) in list(seen.items())[-8:]:
        print(f'  {name:52s} {cur:>8} / {tot:>8}')

st = os.statvfs('/root/autodl-tmp')
print(f'\ndisk free      {st.f_bavail * st.f_frsize / 1e9:.1f} GB')
