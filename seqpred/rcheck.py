"""rcheck.py -- tiny remote side check (avoids shell quoting pain).

Run on the remote:  /root/miniconda3/bin/python rcheck.py
"""
import os
import sys

print('python', sys.version.split()[0], sys.executable)
try:
    import torch
    print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print('gpu', p.name, round(p.total_memory / 2**30, 1), 'GiB',
              'sm', f'{p.major}.{p.minor}')
except Exception as e:
    print('torch MISSING:', type(e).__name__, e)
for m in ('numpy', 'mujoco', 'scipy'):
    try:
        mod = __import__(m)
        print(m, getattr(mod, '__version__', '?'))
    except Exception as e:
        print(m, 'MISSING', type(e).__name__)
st = os.statvfs('/root/autodl-tmp')
print('disk free', round(st.f_bavail * st.f_frsize / 1e9, 1), 'GB')
print('cpus', os.cpu_count())
