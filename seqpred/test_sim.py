"""单样本冒烟：打印结构、标签、耗时。"""
import sys
import time

sys.path.insert(0, '.')
from tower_sim import label_trajectory, rollout, sample_spec


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    t_phys, rows, invalid = 0.0, [], 0
    for seed in range(n):
        spec = sample_spec(seed)
        if not spec['valid']:
            invalid += 1
            continue
        a = time.perf_counter()
        qpos, qvel, mass = rollout(spec, substeps=8)
        t_phys += time.perf_counter() - a
        lab = label_trajectory(qpos, spec)
        rows.append((spec, lab))
        print(f"seed={seed:3d} {spec['tier']:7s} {spec['material']:5s} L={spec['layers']} "
              f"n={len(spec['blocks'])} s={spec['stress']:.2f} g={spec['gravity']:.2f} "
              f"-> 6s={lab['collapse_by_6s']} maxdisp={lab['max_displacement_m']:.3f} "
              f"xy={lab['max_abs_xy_m']:.2f} {lab['rejected']}")

    c6 = sum(r[1]['collapse_by_6s'] for r in rows)
    print(f'\n有效 {len(rows)}/{n}（初始穿插被拒 {invalid}）；'
          f'倒塌率(6s) = {c6}/{len(rows)} = {c6 / max(1, len(rows)):.1%}；'
          f'{t_phys / max(1, len(rows)):.3f}s/条（单分支）')


if __name__ == '__main__':
    main()
