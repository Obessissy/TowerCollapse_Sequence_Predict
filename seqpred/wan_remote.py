"""wan_remote.py -- run on the rented GPU. ASCII only, no shell quoting needed.

Stages
  env                       check python/torch/GPU/disk/package versions
  dl --repo R --dir D       download from ModelScope, printing MB/s every 10 s,
                            and stop after --watch seconds (measure speed first,
                            do NOT blindly pull 20 GB)
  files --dir D             list what got downloaded and total size

Usage
  /root/miniconda3/bin/python wan_remote.py env
  /root/miniconda3/bin/python wan_remote.py dl --repo Wan-AI/Wan2.2-TI2V-5B \
      --dir /root/autodl-tmp/wan --watch 90
"""
import argparse
import os
import subprocess
import threading
import time


def du(path):
    if not os.path.exists(path):
        return 0
    try:
        out = subprocess.check_output(['du', '-sb', path])
        return int(out.split()[0])
    except Exception:
        return 0


def stage_env(a):
    import sys
    print('python     ', sys.version.split()[0], sys.executable)
    import torch
    print('torch      ', torch.__version__, 'cuda', torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print('gpu        ', p.name, round(p.total_memory / 2**30, 1), 'GiB')
    for m in ['modelscope', 'diffusers', 'transformers', 'accelerate', 'safetensors']:
        try:
            mod = __import__(m)
            print(f'{m:14s}', getattr(mod, '__version__', '?'))
        except Exception as e:
            print(f'{m:14s}', 'MISSING', e)
    for p in ['/root/autodl-tmp', '/']:
        try:
            st = os.statvfs(p)
            print(f'disk {p:18s}', round(st.f_bavail * st.f_frsize / 2**30, 1), 'GiB free')
        except Exception:
            pass


def stage_dl(a):
    from modelscope.hub.snapshot_download import snapshot_download
    os.makedirs(a.dir, exist_ok=True)
    base = du(a.dir)
    print(f'[dl] repo={a.repo} dir={a.dir} baseline={base / 1e6:.1f} MB')
    print(f'[dl] watching {a.watch}s, then reporting speed (download itself keeps going '
          f'only if --keep)')
    t0 = time.time()
    last = [base]
    peak = [0.0]

    def watch():
        while time.time() - t0 < a.watch:
            time.sleep(5)
            now = du(a.dir)
            dt = time.time() - t0
            mb = (now - base) / 1e6
            rate = mb / max(dt, 1e-9)
            peak[0] = max(peak[0], (now - last[0]) / 1e6 / 5.0)
            last[0] = now
            print(f'  {dt:5.0f}s  {mb:8.1f} MB  avg {rate:6.2f} MB/s  '
                  f'inst {peak[0]:6.2f} MB/s', flush=True)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        snapshot_download(a.repo, cache_dir=a.dir, local_dir=a.local_dir or None)
    except KeyboardInterrupt:
        print('[dl] interrupted')
    total = du(a.dir) - base
    dt = time.time() - t0
    print(f'[dl] DONE {total / 1e6:.1f} MB in {dt:.0f}s = {total / 1e6 / max(dt, 1):.2f} MB/s '
          f'(peak instant {peak[0]:.2f} MB/s)')


def stage_files(a):
    for root, _dirs, fs in os.walk(a.dir):
        for f in fs:
            p = os.path.join(root, f)
            print(f'{os.path.getsize(p) / 1e6:9.1f} MB  {p}')
    print('TOTAL', round(du(a.dir) / 1e6, 1), 'MB')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['env', 'dl', 'files'])
    ap.add_argument('--repo', default='Wan-AI/Wan2.2-TI2V-5B')
    ap.add_argument('--dir', default='/root/autodl-tmp/wan')
    ap.add_argument('--local-dir', default='')
    ap.add_argument('--watch', type=int, default=90)
    a = ap.parse_args()
    {'env': stage_env, 'dl': stage_dl, 'files': stage_files}[a.stage](a)


if __name__ == '__main__':
    main()
