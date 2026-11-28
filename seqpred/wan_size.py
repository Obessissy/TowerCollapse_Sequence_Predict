"""wan_size.py -- list file sizes of a ModelScope repo WITHOUT downloading it.

Used to decide whether a repo even fits before spending hours on the wire.
"""
import argparse
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repos', nargs='+', default=[
        'Wan-AI/Wan2.2-TI2V-5B',
        'Wan-AI/Wan2.2-TI2V-5B-Diffusers',
        'Wan-AI/Wan2.1-T2V-1.3B',
    ])
    a = ap.parse_args()
    from modelscope.hub.api import HubApi
    api = HubApi()
    for repo in a.repos:
        try:
            fs = api.get_model_files(model_id=repo, recursive=True)
        except Exception as e:
            print(f'{repo}: FAILED {type(e).__name__}: {e}')
            continue
        tot = 0
        big = []
        for f in fs:
            sz = int(f.get('Size') or 0)
            if f.get('Type') == 'blob':
                tot += sz
                if sz > 2e8:
                    big.append((sz, f['Path']))
        print(f'\n=== {repo}  total {tot / 1e9:.1f} GB  ({len(big)} big files)')
        for sz, p in sorted(big, reverse=True):
            print(f'  {sz / 1e9:7.2f} GB  {p}')


if __name__ == '__main__':
    main()
