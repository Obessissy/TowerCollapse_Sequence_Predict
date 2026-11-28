"""patch_wan_sdpa.py -- add a torch SDPA fallback to Wan2.2's flash_attention().

Why: the official repo hard-asserts `FLASH_ATTN_2_AVAILABLE`, but there is no
flash-attn wheel for torch 2.8 + cu128 + py3.12 on this box, and building it from
source takes 30-60 min and often fails. For a *probe* we only need something that
runs and produces a picture, so fall back to
`torch.nn.functional.scaled_dot_product_attention` (same math, slower).

Idempotent: if the marker is already present it does nothing.

Caveat: the fallback ignores `window_size` (only (-1,-1) == full attention is
supported) and assumes all sequences in the batch share the same length, which is
true for Wan inference where every sample has the same frame count.
"""
import shutil
import sys

PATH = '/root/autodl-tmp/Wan22/wan/modules/attention.py'
MARK = '# --- SDPA fallback (patched) ---'

BLOCK = '''
    # --- SDPA fallback (patched) ---
    # No flash-attn available: use torch's own scaled_dot_product_attention.
    # q/k/v here are already flattened to [b*l, n, c]; unflatten back, go to
    # [b, n, l, c] which is what SDPA expects, then restore the layout.
    if not FLASH_ATTN_2_AVAILABLE and not FLASH_ATTN_3_AVAILABLE:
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
        return out.transpose(1, 2).flatten(0, 1).type(out_dtype)

'''


def main():
    src = open(PATH, encoding='utf-8').read()
    if MARK in src:
        print('already patched')
        return 0
    anchor = '    # apply attention\n'
    if anchor not in src:
        print('ANCHOR NOT FOUND -- inspect the file manually')
        return 1
    shutil.copyfile(PATH, PATH + '.orig')
    out = src.replace(anchor, BLOCK + anchor, 1)
    open(PATH, 'w', encoding='utf-8').write(out)
    print(f'patched {PATH} (backup at {PATH}.orig)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
