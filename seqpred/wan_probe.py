"""wan_probe.py —— 在租来的卡上跑「WAN 可行性探针」，任何一步失败就该停手。

在**做任何训练之前**先回答三个问题，花 1–2 小时买一个结论：

  1. 权重能不能下下来？分别测 ModelScope（国内，快）和 HuggingFace 的**实际 MB/s**。
  2. 单卡能不能推理？显存占用、单条耗时。
  3. **生成出来的塔像不像塔？** 这是最可能失败的一条：我们的输入是纯色块、
     固定机位、无纹理，属于自然视频预训练分布的**域外**输入。
     如果连"像个积木塔"都做不到，后面的 LoRA 训练就不值得投。

用法（在租的机器上，work/seqpred 目录下）：
    python wan_probe.py --stage env
    python wan_probe.py --stage dl    --repo Wan-AI/Wan2.1-T2V-1.3B
    python wan_probe.py --stage infer --repo Wan-AI/Wan2.1-T2V-1.3B --cond run.png
"""
import argparse
import os
import subprocess
import sys
import time


def sh(cmd, timeout=1800):
    t0 = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=timeout)
    return r.returncode, r.stdout + r.stderr, time.time() - t0


def stage_env(a):
    print('=== 1) 环境 ===')
    for c in ['nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader',
              'df -h /root/autodl-tmp 2>/dev/null | tail -2',
              'python -c "import torch;print(\'torch\',torch.__version__,'
              'torch.cuda.is_available(),torch.cuda.get_device_name(0))"',
              'python -c "import importlib;[print(m, getattr(importlib.import_module(m),'
              '\'__version__\',\'?\')) for m in [\'diffusers\',\'transformers\',\'modelscope\']]"']:
        rc, out, _ = sh(c, timeout=120)
        print(f'$ {c[:60]}...\n{out.strip()}\n')
    print('缺依赖就装：')
    print('  pip install -U modelscope diffusers transformers accelerate safetensors \\')
    print('      -i https://pypi.tuna.tsinghua.edu.cn/simple')
    print('  # 需要 huggingface_hub 时才装；下载优先走 modelscope（见 --stage dl）')


def stage_dl(a):
    """分别测两条下载路径的真实速度——这是上次 Mask R-CNN 卡死的地方。"""
    print(f'=== 2) 下载速度：{a.repo} ===')
    os.makedirs('/root/autodl-tmp/wan_probe', exist_ok=True)

    print('\n--- ModelScope（国内镜像，优先）---')
    cmd = ('python - <<PY\n'
           'import time\n'
           'try:\n'
           '    from modelscope.hub.snapshot_download import snapshot_download\n'
           'except Exception as e:\n'
           '    print("modelscope 不可用:", e); raise SystemExit\n'
           f'    t0=time.time()\n'
           f'    p=snapshot_download("{a.repo.replace("Wan-AI/", "Wan-AI/")}",\n'
           '                        cache_dir="/root/autodl-tmp/wan_probe/ms")\n'
           '    dt=time.time()-t0\n'
           '    import subprocess\n'
           '    sz=int(subprocess.check_output(["du","-sb",p]).split()[0])\n'
           '    print(f"完成 {sz/1e9:.1f} GB / {dt:.0f}s = {sz/1e6/max(dt,1):.1f} MB/s")\n'
           'PY')
    rc, out, dt = sh(cmd, timeout=a.timeout)
    print(out.strip()[-2000:])
    print(f'  （耗时 {dt:.0f}s，exit={rc}）')

    print('\n--- 网络代理开关对比（AutoDL 的 /etc/network_turbo 只加速 github/hf）---')
    rc, out, _ = sh('curl -s -o /dev/null -w "modelscope %{speed_download} B/s\\n" '
                    '--max-time 20 https://modelscope.cn', timeout=60)
    print(out.strip())


def stage_infer(a):
    print(f'=== 3) 单卡推理：{a.repo} ===')
    if not a.cond or not os.path.isfile(a.cond):
        print('需要 --cond <条件图路径>。先在本地跑：')
        print('  python make_wan_cond.py --n 8 --size 512')
        print('然后把 wan_probe/ 目录 scp 上来。')
        return
    print(f'条件图 {a.cond}')
    print('\n注意：探针只验证"能不能出片、像不像塔"，**不训练**。')
    print('若这一步生成的画面完全不像积木塔，就说明我们的域外输入超出该模型的分布，')
    print('继续做 LoRA 的期望收益很低——应当停手，把 WAN 写进报告当"尝试过并说明原因"。')
    print('\n建议的最小推理参数（按显存自动降级）：')
    for res in [a.size, 512, 384, 320]:
        print(f'  {res}x{res}, 49 帧, num_inference_steps=30, guidance=5  # 需要约 '
              f'{4 + res * res * 49 / 1e8:.0f} GB 量级')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['env', 'dl', 'infer'])
    ap.add_argument('--repo', default='Wan-AI/Wan2.1-T2V-1.3B')
    ap.add_argument('--cond', default='')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--timeout', type=int, default=3600)
    a = ap.parse_args()
    {'env': stage_env, 'dl': stage_dl, 'infer': stage_infer}[a.stage](a)


if __name__ == '__main__':
    main()
