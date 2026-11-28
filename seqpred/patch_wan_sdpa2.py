"""patch_wan_sdpa2.py -- corrected SDPA fallback for Wan2.2 attention.

Bug in v1: returned [b*l, n, c] (3-D). The caller in model.py does
`x = flash_attention(...)` then `x = x.flatten(2)` then `self.o(x)`, so the
contract is **4-D [b, lq, n, c]** (flash-attn's varlen result is unflattened
back to 4-D at the end of the function). v1 therefore blew up with
"mat1 and mat2 shapes cannot be multiplied".

This script restores attention.py from the .orig backup and applies the fixed
block, so it is safe to re-run.
"""
import shutil
import sys

PATH = '/root/autodl-tmp/Wan22/wan/modules/attention.py'
ORIG = PATH + '.orig'
MARK = '# --- SDPA fallback (patched) ---'

BLOCK = '''    # --- SDPA fallback (patched) ---
    # No flash-attn on this box (no wheel for torch2.8/cu128/py3.12). Use torch's
    # own scaled_dot_product_attention. Contract: return 4-D [b, lq, n, c],
    # because model.py immediately does x.flatten(2) then a Linear.
    if not FLASH_ATTN_2_AVAILABLE and not FLASH_ATTN_3_AVAILABLE:
        if q.shape[0] != b * lq or k.shape[0] != b * lk:
            raise RuntimeError(
                'SDPA fallback assumes equal-length sequences '
                f'(q rows {q.shape[0]} vs b*lq {b * lq}, '
                f'k rows {k.shape[0]} vs b*lk {b * lk})')
        qq = q.unflatten(0, (b, lq)).transpose(1, 2)     # [b, n, lq, c]
        kk = k.unflatten(0, (b, lk)).transpose(1, 2)     # [b, n, lk, c]
        vv = v.unflatten(0, (b, lk)).transpose(1, 2)
        if tuple(window_size) != (-1, -1):
            warnings.warn('SDPA fallback ignores window_size, using full attention')
        out = torch.nn.functional.scaled_dot_product_attention(
            qq, kk, vv,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale)
        return out.transpose(1, 2).type(out_dtype)       # [b, lq, n, c]

'''


def main():
    try:
        shutil.copyfile(ORIG, PATH)
        print('restored from .orig')
    except FileNotFoundError:
        print('no .orig backup, patching current file (assuming v1 present)')
    src = open(PATH, encoding='utf-8').read()
    if MARK in src:
        # drop the old block: from MARK up to the next '# apply attention'
        i = src.index(MARK)
        j = src.index('    # apply attention\n', i)
        src = src[:i] + src[j:]
        print('removed old block')
    anchor = '    # apply attention\n'
    if anchor not in src:
        print('ANCHOR NOT FOUND')
        return 1
    open(PATH, 'w', encoding='utf-8').write(src.replace(anchor, BLOCK + anchor, 1))
    print('patched with corrected 4-D return')
    return 0


if __name__ == '__main__':
    sys.exit(main())
