"""fix_tokenizer.py -- fetch just the missing umt5-xxl tokenizer.json from ModelScope.

Why: snapshot_download pulled 32 GB fine but died on `google/umt5-xxl/tokenizer.json`
because that file comes from HuggingFace and the connection kept failing after 5 retries.
Everything else is already on disk, so we only need this ~4 MB file.

Tries a list of candidate ModelScope repo ids and copies the first hit into place,
then clears the .incomplete stub.
"""
import os
import shutil
import sys

TARGET_DIR = ('/root/autodl-tmp/wan/models/Wan-AI--Wan2.2-TI2V-5B/'
              'snapshots/master/google/umt5-xxl')
CANDIDATES = [
    'AI-ModelScope/umt5-xxl',
    'google/umt5-xxl',
    'iic/umt5-xxl',
    'Wan-AI/Wan2.1-T2V-1.3B',
    'Wan-AI/Wan2.1-T2V-14B',
]
WANT = 'tokenizer.json'


def main():
    from modelscope.hub.file_download import model_file_download

    if os.path.isfile(os.path.join(TARGET_DIR, WANT)):
        print('already present:', os.path.join(TARGET_DIR, WANT))
        return 0
    os.makedirs(TARGET_DIR, exist_ok=True)

    for repo in CANDIDATES:
        for sub in ['tokenizer.json', 'google/umt5-xxl/tokenizer.json', 'umt5-xxl/tokenizer.json']:
            try:
                p = model_file_download(model_id=repo, file_path=sub,
                                        cache_dir='/root/autodl-tmp/wan/ms_dl')
            except Exception as e:
                print(f'  {repo} :: {sub} -> {type(e).__name__}')
                continue
            if p and os.path.isfile(p) and os.path.getsize(p) > 1e6:
                dst = os.path.join(TARGET_DIR, WANT)
                shutil.copyfile(p, dst)
                inc = dst + '.incomplete'
                if os.path.exists(inc):
                    os.remove(inc)
                print(f'OK  {repo} :: {sub}  -> {dst}  '
                      f'({os.path.getsize(dst) / 1e6:.1f} MB)')
                return 0
            print(f'  {repo} :: {sub} -> too small')
    print('FAILED: no candidate had tokenizer.json')
    return 1


if __name__ == '__main__':
    sys.exit(main())
