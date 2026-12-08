"""Procedural tower families for the v9 Bullet dataset.

Every family takes a target block count `n` (6..60, decoupled from the family) and a continuous risk `u` in [0, 1]
that increases eccentricity / overhang / drift monotonically, so the stable/collapse mix can be steered per cell
while labels always come from Bullet. Generators build exactly-touching boxes (no gaps, no interpenetration);
`settled_pile` instead settles random drops in pybullet. Composite towers stack one generator on another's deck.

Seen families (train / val / seen-test) and Unseen families (held out entirely) are listed in `SEEN` / `UNSEEN`.
"""
import math

import numpy as np

from .geometry import BUCKET_RANGE, Builder, complexity_bucket, corners, quat_axis_angle, quat_mul, quat_yaw

SEEN = ("column_stack", "spiral_stair", "crane_counterweight", "space_truss", "bay_frame", "jenga_lattice", "tree_fork",
        "composite", "aspect_mix", "settled_pile")
UNSEEN = ("corbel_arch", "inverted_pedestal", "mobile_balance", "leaning_planks")
FAMILIES = SEEN + UNSEEN


def _deck(z_top, cx, cy, hx, hy):
    return dict(z=z_top, cx=cx, cy=cy, hx=hx, hy=hy)


# ------------------------------------------------------------------------------------------------ seen families
def gen_column_stack(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """k parallel columns (1 for small n) built level by level with a shared leaning drift; slabs tie the columns
    every m levels. Risk: per-level drift (leaning) and column slenderness."""
    k = 1 if n <= 8 else (2 if n <= 16 else (3 if n <= 28 else (4 if n <= 42 else 5)))
    m = int(rng.integers(2, 5))
    levels = max(2, int(round(n / (k + (1.0 / m if k > 1 else 0.0)))))
    a = float(rng.uniform(0.14, 0.26)) * (1.0 if k > 1 else float(rng.uniform(1.0, 1.6)))
    if k == 1:
        offs = [(0.0, 0.0)]
    elif k == 2:
        sep = 1.15 * a + float(rng.uniform(0.06, 0.25))
        offs = [(-0.5 * sep, 0.0), (0.5 * sep, 0.0)]
    else:
        r = (1.15 * a * math.sqrt(2.0) + float(rng.uniform(0.03, 0.15))) / (2 * math.sin(math.pi / k))
        offs = [(r * math.cos(2 * math.pi * i / k), r * math.sin(2 * math.pi * i / k)) for i in range(k)]
    span = max(max(abs(ox), abs(oy)) for ox, oy in offs) + 0.5 * a + 0.04
    ang = float(rng.uniform(-math.pi, math.pi))
    step = u * float(rng.uniform(0.10, 0.32) if k == 1 else rng.uniform(0.2, 0.6)) * a
    dx_s, dy_s = step * math.cos(ang), step * math.sin(ang)
    z, cx, cy, count = z0, x0, y0, 0
    last_slab = False
    for lev in range(levels):
        h = float(rng.uniform(0.07, 0.18))
        jit = float(rng.uniform(0.85, 1.15))
        for ox, oy in offs:
            b.add(cx + ox, cy + oy, z, a * jit, a * jit, h, float(rng.uniform(-0.15, 0.15)) * (k == 1))
            count += 1
        z += h
        if k > 1 and (lev + 1) % m == 0 and count < n:
            hs = float(rng.uniform(0.06, 0.12))
            b.add(cx, cy, z, 2 * span, 2 * span, hs, role="slab")
            count += 1
            z += hs
        last_slab = k > 1 and (lev + 1) % m == 0
        cx, cy = cx + dx_s, cy + dy_s
        if count >= n:
            break
    cx, cy = cx - dx_s, cy - dy_s
    if k > 1 and not last_slab:
        hs = float(rng.uniform(0.06, 0.12))
        b.add(cx, cy, z, 2 * span, 2 * span, hs, role="slab")
        z += hs
    hx = span if k > 1 else 0.5 * a
    return _deck(z, cx, cy, hx, hx)


def gen_spiral_stair(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Twisted stack of slabs (single or paired) spiralling with radial drift, capped by counterweights.
    Risk: radial drift per step."""
    paired = n >= 16 and rng.random() < 0.5
    n_cw = int(rng.integers(1, 3))
    steps = max(2, (n - 1 - n_cw) // (2 if paired else 1))
    thin = steps > 14
    h0 = float(rng.uniform(0.10, 0.15))
    bw = float(rng.uniform(0.6, 0.9))
    b.add(x0, y0, z0, bw, bw, h0, role="foundation")
    z, cx, cy, yaw = z0 + h0, x0, y0, 0.0
    twist = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.45))
    rad = u * float(rng.uniform(0.03, 0.12))
    length, width = float(rng.uniform(0.5, 0.75)), float(rng.uniform(0.26, 0.38))
    for s in range(steps):
        h = float(rng.uniform(0.05, 0.08) if thin else rng.uniform(0.09, 0.13))
        if s > 0:
            yaw += twist
            cx += rad * math.cos(yaw)
            cy += rad * math.sin(yaw)
        if paired:
            w2 = 0.5 * width
            ox, oy = -math.sin(yaw) * 0.5 * w2 * 1.04, math.cos(yaw) * 0.5 * w2 * 1.04
            b.add(cx + ox, cy + oy, z, length, w2, h, yaw, role="step")
            b.add(cx - ox, cy - oy, z, length, w2, h, yaw, role="step")
        else:
            b.add(cx, cy, z, length, width, h, yaw, role="step")
        z += h
    px, py = cx + u * 0.3 * length * math.cos(yaw), cy + u * 0.3 * length * math.sin(yaw)
    for _ in range(n_cw):
        hc, wc = float(rng.uniform(0.10, 0.16)), float(rng.uniform(0.22, 0.32))
        b.add(px, py, z, wc, wc, hc, yaw, role="counterweight")
        z += hc
    return _deck(z, px, py, 0.5 * wc, 0.5 * wc)


def gen_crane_counterweight(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0, foundation=True):
    """Stacked crane levels: two pillars, a beam with eccentricity, counterweight and tip-load stacks at the ends;
    the next level's pillars stand on the beam centre. Risk: beam eccentricity and tip-load excess."""
    z, cx, cy, count = z0, x0, y0, 0
    if foundation:
        h0 = float(rng.uniform(0.10, 0.14))
        b.add(cx, cy, z, 0.9, 0.7, h0, role="foundation")
        z += h0
        count += 1
    many = n > 24
    clear = 0.0
    while True:
        hp = max(float(rng.uniform(0.10, 0.15) if many else rng.uniform(0.16, 0.26)), clear + 0.01)
        sep = float(rng.uniform(0.12, 0.18))
        pw = float(rng.uniform(0.22, 0.32))
        b.add(cx, cy - sep, z, pw, 0.16, hp, role="pillar")
        b.add(cx, cy + sep, z, pw, 0.16, hp, role="pillar")
        z += hp
        L = float(rng.uniform(0.8, 1.15))
        e = u * float(rng.uniform(0.15, 0.35)) * L
        hb = float(rng.uniform(0.07, 0.10) if many else rng.uniform(0.10, 0.14))
        b.add(cx + e, cy, z, L, 0.5, hb, role="beam")
        z_deck = z + hb
        count += 3
        n_cw = 1 if (n - count) < 6 or rng.random() < 0.5 else 2
        n_tip = 1 if (n - count - n_cw) < 5 or rng.random() < 0.5 else 2
        xl, xr = cx + e - 0.38 * L, cx + e + 0.38 * L
        zz = z_deck
        for _ in range(n_cw):
            hh = float(rng.uniform(0.10, 0.15))
            b.add(xl, cy, zz, 0.2, 0.4, hh, role="counterweight")
            zz += hh
        clear_l = zz
        zz = z_deck
        tip_w = min(0.2 * (1.0 + u * float(rng.uniform(0.0, 0.8))), 2 * (0.38 * L - 0.17))
        for _ in range(n_tip):
            hh = float(rng.uniform(0.10, 0.15)) * (1.0 + 0.5 * u)
            b.add(xr, cy, zz, tip_w, 0.4, hh, role="tip_load")
            zz += hh
        count += n_cw + n_tip
        clear = max(zz - z_deck, clear_l - z_deck)
        z = z_deck
        cx = cx + e
        if count + 5 > n:
            break
    return _deck(z, cx, cy, 0.12, 0.25)


def gen_space_truss(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0, foundation=True):
    """Ring of k columns per story under a deck slab, stories drifting sideways. Risk: drift and column thinness."""
    k = int(rng.integers(4, 8)) if n <= 8 else int(rng.integers(3, 6))
    stories = max(1, round((n - (1 if foundation else 0)) / (k + 1)))
    r = float(rng.uniform(0.28, 0.42))
    z, cx, cy = z0, x0, y0
    if foundation:
        h0 = float(rng.uniform(0.10, 0.14))
        b.add(cx, cy, z, 2.8 * r, 2.8 * r, h0, role="foundation")
        z += h0
    ang = float(rng.uniform(-math.pi, math.pi))
    drift = u * float(rng.uniform(0.06, 0.26))
    base = float(rng.uniform(0, 2 * math.pi))
    col = float(rng.uniform(0.15, 0.22)) * (1.0 - 0.3 * u)
    for st in range(stories):
        hp = float(rng.uniform(0.10, 0.18))
        off = base + st * float(rng.uniform(0.2, 0.5))
        for i in range(k):
            th = off + 2 * math.pi * i / k
            b.add(cx + r * math.cos(th), cy + r * math.sin(th), z, col, col, hp, th)
        z += hp
        nx, ny = cx + drift * math.cos(ang), cy + drift * math.sin(ang)
        hd = float(rng.uniform(0.07, 0.12))
        side = 2 * r + col * 1.5 + drift + 0.04
        dcx, dcy = 0.5 * (cx + nx), 0.5 * (cy + ny)
        b.add(dcx, dcy, z, side, side, hd, role="deck")
        z += hd
        cx, cy = nx, ny
    return _deck(z, dcx, dcy, 0.35 * side, 0.35 * side)


def gen_bay_frame(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0, foundation=True):
    """Multi-bay frame: (bays+1) x 2 columns per story, alternating beam pairs / full slabs, stepped stories and an
    eccentric capstone. Risk: per-story step shift and cap eccentricity."""
    bays = 1 if n <= 12 else int(rng.integers(1, 4))
    cols = (bays + 1) * 2
    per = cols + 1.5
    stories = max(1, int(round((n - 2) / per)))
    sx, sy = float(rng.uniform(0.3, 0.42)), float(rng.uniform(0.34, 0.48))
    xs = [(-0.5 * bays + i) * sx for i in range(bays + 1)]
    ys = [-0.5 * sy, 0.5 * sy]
    lx, ly = sx * bays + 0.4, sy + 0.4
    z, cx, cy = z0, x0, y0
    if foundation:
        h0 = float(rng.uniform(0.10, 0.14))
        b.add(cx, cy, z, lx, ly, h0, role="foundation")
        z += h0
    shift = u * float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.06, 0.24))
    for st in range(stories):
        hp = float(rng.uniform(0.12, 0.2))
        cw = float(rng.uniform(0.14, 0.2)) * (1.0 - 0.25 * u)
        for px in xs:
            for py in ys:
                b.add(cx + px, cy + py, z, cw, cw, hp)
        z += hp
        cx += shift
        hd = float(rng.uniform(0.08, 0.12))
        if st % 2 == 0 and st < stories - 1:
            for py in ys:
                b.add(cx - 0.5 * shift, cy + py, z, lx * 0.95 + abs(shift), 0.24, hd, role="beam")
        else:
            b.add(cx - 0.5 * shift, cy, z, lx * 0.95 + abs(shift), ly * 0.92, hd, role="slab")
        z += hd
    if n - len(b.blocks) > 0:
        hc = float(rng.uniform(0.12, 0.2))
        b.add(cx - 0.5 * shift + u * 0.45 * lx * np.sign(shift if shift else 1.0), cy, z, 0.32, 0.32, hc * (1.0 + u), role="tip_load")
        z += hc
    return _deck(z, cx - 0.5 * shift, cy, 0.4 * lx, 0.4 * ly)


def gen_jenga_lattice(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Crossed beam layers (2-4 beams per layer), random removals and layer shifts. Risk: shift + removals."""
    per = 2 if n < 9 and rng.random() < 0.5 else int(rng.integers(3, 5))
    layers = max(2, int(math.ceil(n / per)))
    w = float(rng.uniform(0.06, 0.1))
    L = per * w * 1.035 + float(rng.uniform(0.0, 0.08))
    h = float(rng.uniform(0.05, 0.09))
    z, lx, ly, count = z0, x0, y0, 0
    shift = u * float(rng.uniform(0.3, 1.4)) * w
    ang = float(rng.uniform(-math.pi, math.pi))
    for lay in range(layers):
        yaw = 0.0 if lay % 2 == 0 else 0.5 * math.pi
        if lay > 0:
            lx += shift * math.cos(ang)
            ly += shift * math.sin(ang)
        idx = list(range(per))
        if lay > 0 and per >= 3 and rng.random() < 0.9 * u:
            idx.remove(int(rng.choice([0, per - 1])) if rng.random() < 0.5 else int(rng.integers(0, per)))
        for j in idx:
            off = (j - 0.5 * (per - 1)) * w * 1.035
            px, py = (lx, ly + off) if lay % 2 == 0 else (lx + off, ly)
            b.add(px, py, z, L, w, h, yaw, role="beam")
            count += 1
            if count >= n:
                break
        z += h
        if count >= n:
            break
    return _deck(z, lx, ly, 0.5 * L * 0.6, 0.5 * L * 0.6)


def gen_tree_fork(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Trunk -> spreader slab -> k branch columns -> rejoin slab, repeated; asymmetric branches and an offset crown
    load. Risk: branch asymmetry + crown offset."""
    z, cx, cy, count = z0, x0, y0, 0
    while True:
        t = 1 if n - count < 10 else int(rng.integers(1, 3))
        a = float(rng.uniform(0.14, 0.22))
        for _ in range(t):
            ht = float(rng.uniform(0.1, 0.18))
            b.add(cx, cy, z, a, a, ht, role="trunk")
            z += ht
            count += 1
        k = 2 if n - count < 8 else int(rng.integers(2, 5))
        reach = float(rng.uniform(0.2, 0.35))
        hs = float(rng.uniform(0.06, 0.1))
        bias = u * float(rng.uniform(0.0, 0.6)) * reach
        side = 2 * reach + 0.22
        b.add(cx + bias, cy, z, side, side, hs, role="spreader")
        z += hs
        count += 1
        hb_n = 1 if n - count < 2 * k + 4 else int(rng.integers(1, 3))
        base_ang = float(rng.uniform(0, 2 * math.pi))
        z_branch = z
        for i in range(k):
            th = base_ang + 2 * math.pi * i / k
            bx, by = cx + bias + reach * math.cos(th), cy + reach * math.sin(th)
            zz = z_branch
            for _ in range(hb_n):
                b.add(bx, by, zz, 0.12, 0.12, 0.14, th, role="branch")
                zz += 0.14
                count += 1
        z = z_branch + 0.14 * hb_n
        b.add(cx + bias, cy, z, side, side, hs, role="rejoin")
        z += hs
        count += 1
        cx = cx + bias
        if count + 6 > n:
            break
    if count < n:
        hc = float(rng.uniform(0.12, 0.2))
        b.add(cx + u * 0.4 * reach, cy, z, 0.26, 0.26, hc, role="crown")
        z += hc
    return _deck(z, cx, cy, 0.5 * side * 0.6, 0.5 * side * 0.6)


def gen_composite(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Lower structure (frame / truss / multi-column stack) carrying an upper one (crane / spiral / jenga / column)
    at an offset on its deck. Risk: deck offset of the upper part plus the parts' own risk."""
    n1 = int(round(n * float(rng.uniform(0.4, 0.65))))
    n1 = max(3, n1)
    lower = "table" if n <= 10 else str(rng.choice(["bay_frame", "space_truss", "column_stack"]))
    u1 = float(rng.uniform(0.0, u))
    if lower == "table":
        sep, hp, a = float(rng.uniform(0.25, 0.4)), float(rng.uniform(0.15, 0.3)), float(rng.uniform(0.12, 0.2))
        b.add(x0 - 0.5 * sep, y0, z0, a, a, hp, role="post")
        b.add(x0 + 0.5 * sep, y0, z0, a, a, hp, role="post")
        hs = float(rng.uniform(0.06, 0.1))
        b.add(x0, y0, z0 + hp, sep + a + 0.08, 0.4, hs, role="slab")
        top = _deck(z0 + hp + hs, x0, y0, 0.5 * (sep + a), 0.2)
    elif lower == "bay_frame":
        top = gen_bay_frame(b, rng, n1, u1, x0, y0, z0)
    elif lower == "space_truss":
        top = gen_space_truss(b, rng, n1, u1, x0, y0, z0)
    else:
        top = gen_column_stack(b, rng, max(9, n1), u1, x0, y0, z0)
    rem = max(2, n - len(b.blocks))
    upper = str(rng.choice(["crane_counterweight", "jenga_lattice", "column_stack"]))
    ang = float(rng.uniform(-math.pi, math.pi))
    off = u * float(rng.uniform(0.3, 0.9))
    ux, uy = top["cx"] + off * top["hx"] * math.cos(ang), top["cy"] + off * top["hy"] * math.sin(ang)
    u2 = float(rng.uniform(0.0, u))
    if upper == "crane_counterweight" and rem >= 5:
        gen_crane_counterweight(b, rng, rem, u2, ux, uy, top["z"], foundation=False)
    elif upper == "jenga_lattice":
        gen_jenga_lattice(b, rng, rem, u2, ux, uy, top["z"])
    else:
        gen_column_stack(b, rng, min(rem, 8) if rem <= 8 or rng.random() < 0.5 else rem, u2, ux, uy, top["z"])
    return None


def gen_aspect_mix(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Heterogeneous pile of thin plates, long beams and cubes / post pairs with overhangs. Risk: overhang size."""
    z, cx, cy = z0, x0, y0
    prev = None  # (cx, cy, dx, dy, yaw)
    count = 0
    while count < n:
        kind = str(rng.choice(["plate", "beam", "cube", "pair"] if prev and prev[2] > 0.3 else ["plate", "beam", "cube"]))
        if count == 0:
            kind = str(rng.choice(["plate", "cube"]))
        if kind == "pair" and n - count < 3:
            kind = "plate"
        if kind == "plate":
            dx, dy, dz = float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.04, 0.06))
        elif kind == "beam":
            dx, dy, dz = float(rng.uniform(0.6, 1.2)), float(rng.uniform(0.06, 0.12)), float(rng.uniform(0.06, 0.12))
        else:
            s = float(rng.uniform(0.1, 0.25))
            dx, dy, dz = s, s, s * float(rng.uniform(0.7, 1.5))
        yaw = float(rng.uniform(-math.pi, math.pi))
        if prev is None:
            px, py = cx, cy
        else:
            sup = 0.5 * min(prev[2], prev[3])
            off = u * float(rng.uniform(0.3, 1.1)) * sup + float(rng.uniform(0.0, 0.15)) * sup
            ang = float(rng.uniform(-math.pi, math.pi))
            px, py = prev[0] + off * math.cos(ang), prev[1] + off * math.sin(ang)
        if kind == "pair":
            # two equal posts along the previous element's long axis, then a plate spanning them
            s = float(rng.uniform(0.08, 0.14))
            hpost = float(rng.uniform(0.1, 0.2))
            reach = max(0.0, 0.5 * prev[2] - 0.5 * s - 0.01)
            c, sn = math.cos(prev[4]), math.sin(prev[4])
            for sgn in (-1.0, 1.0):
                b.add(prev[0] + sgn * reach * c, prev[1] + sgn * reach * sn, z, s, s, hpost, prev[4], role="post")
            count += 2
            z += hpost
            dx, dy, dz = 2 * reach + s + 0.04, float(rng.uniform(0.2, 0.4)), float(rng.uniform(0.04, 0.07))
            b.add(prev[0], prev[1], z, dx, dy, dz, prev[4], role="plate")
            count += 1
            z += dz
            prev = (prev[0], prev[1], dx, dy, prev[4])
            continue
        b.add(px, py, z, dx, dy, dz, yaw, role=kind)
        count += 1
        z += dz
        prev = (px, py, dx, dy, yaw)
    return _deck(z, prev[0], prev[1], 0.3 * prev[2], 0.3 * prev[3])


def gen_settled_pile(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Random boxes dropped one above another onto a narrow area and settled in pybullet; the settled poses become
    the release-at-rest initial state. Collapse variants (probability ~ risk): remove a load-bearing block or add an
    off-centre heavy cap. Requires pybullet."""
    from task2_v8.bullet_datagen.sim import settle_drop

    extra = 1 if rng.random() < u else 0
    specs = []
    z = 0.05
    footprint = float(rng.uniform(0.15, 0.45))
    for _ in range(n + extra):
        dims = [float(rng.uniform(0.08, 0.4)), float(rng.uniform(0.08, 0.35)), float(rng.uniform(0.05, 0.2))]
        tilt = quat_axis_angle([float(rng.normal()), float(rng.normal()), 0.0], float(rng.uniform(0.0, 0.25)))
        q = quat_mul(quat_yaw(float(rng.uniform(-math.pi, math.pi))), tilt)
        z += 0.5 * max(dims) + 0.02
        specs.append(dict(pos=[float(rng.uniform(-footprint, footprint)), float(rng.uniform(-footprint, footprint)), z],
                          dims=dims, quat=q))
        z += 0.5 * max(dims)
    settled = settle_drop(specs)
    if settled is None:
        return None
    if extra:
        if rng.random() < 0.5:
            # remove the block carrying the most mass above it (approx: lowest block among the upper half by z)
            zs = [s["pos"][2] for s in settled]
            order = np.argsort(zs)
            settled.pop(int(order[len(order) // 3]))
        else:
            settled.pop(int(rng.integers(0, len(settled))))
            top = max(settled, key=lambda s: max(corners(s["pos"], s["dims"], s["quat"])[:, 2]))
            ztop = float(max(corners(top["pos"], top["dims"], top["quat"])[:, 2]))
            d = float(rng.uniform(0.25, 0.4))
            ang = float(rng.uniform(-math.pi, math.pi))
            off = float(rng.uniform(0.1, 0.3))
            settled.append(dict(pos=[top["pos"][0] + off * math.cos(ang), top["pos"][1] + off * math.sin(ang), ztop + 0.5 * d + 0.0003],
                                dims=[d, d, d], quat=[1.0, 0.0, 0.0, 0.0]))
    for s in settled:
        b.add_oriented(s["pos"], s["dims"], s["quat"], role="pile")
    b.scale, b.yaw0 = 1.0, 0.0  # already in world frame
    return None


# ---------------------------------------------------------------------------------------------- unseen families
def gen_corbel_arch(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Corbel bridge (two piers stepping inward to a keystone + loads) for n < 25; corbel dome (square rings
    stepping inward, interlocked, capped) for larger n. Risk: inward step per course and keystone eccentricity."""
    if n < 25:
        loads = int(rng.integers(1, 4))
        courses = max(1, (n - 3 - loads) // 2)
        span = float(rng.uniform(0.55, 0.8))
        pw, pd = float(rng.uniform(0.24, 0.32)), float(rng.uniform(0.3, 0.44))
        h0 = float(rng.uniform(0.1, 0.14))
        b.add(x0 - 0.5 * span, y0, z0, pw, pd, h0, role="pier")
        b.add(x0 + 0.5 * span, y0, z0, pw, pd, h0, role="pier")
        z, half = z0 + h0, 0.5 * span
        step = float(rng.uniform(0.03, 0.05)) + u * float(rng.uniform(0.02, 0.12))
        for _ in range(courses):
            hc = float(rng.uniform(0.1, 0.14))
            half = max(0.16, half - step)
            b.add(x0 - half, y0, z, 0.3, pd * 0.94, hc, role="corbel")
            b.add(x0 + half, y0, z, 0.3, pd * 0.94, hc, role="corbel")
            z += hc
        key = 2 * half + float(rng.uniform(0.2, 0.32))
        ecc = u * float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.1, 0.4)) * key
        hk = float(rng.uniform(0.1, 0.14))
        b.add(x0 + ecc, y0, z, key, pd * 0.9, hk, role="keystone")
        z += hk
        for _ in range(loads):
            hs = float(rng.uniform(0.1, 0.16))
            b.add(x0 + ecc * 1.5, y0, z, 0.26, pd * 0.8, hs, role="load")
            z += hs
        return None
    courses = max(4, (n - 1) // 4)
    R = float(rng.uniform(0.45, 0.7))
    t = float(rng.uniform(0.1, 0.16))
    step = t * (0.08 + u * float(rng.uniform(0.2, 0.8)))
    z = z0
    for c in range(courses):
        hc = float(rng.uniform(0.07, 0.11))
        long_x = c % 2 == 0
        Lx, Ly = (2 * R, 2 * R - 2 * t) if long_x else (2 * R - 2 * t, 2 * R)
        b.add(x0, y0 - (R - 0.5 * t), z, Lx if long_x else Lx, t, hc, role="ring")
        b.add(x0, y0 + (R - 0.5 * t), z, Lx if long_x else Lx, t, hc, role="ring")
        b.add(x0 - (R - 0.5 * t), y0, z, t, Ly - (0.0 if not long_x else 0.0), hc, role="ring")
        b.add(x0 + (R - 0.5 * t), y0, z, t, Ly, hc, role="ring")
        z += hc
        R = R - step
        if R < 2.2 * t:
            break
    cap = 2 * R + 0.06
    b.add(x0, y0, z, cap, cap, float(rng.uniform(0.06, 0.1)), role="cap")
    return None


def gen_inverted_pedestal(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Narrow pedestal carrying progressively wider decks with weights; risk: pedestal eccentricity and one-sided
    weights."""
    z = z0
    pw = float(rng.uniform(0.28, 0.4))
    h0 = float(rng.uniform(0.12, 0.18))
    b.add(x0, y0, z, pw * 1.5, pw * 1.5, h0, role="foundation")
    z += h0
    sgn = float(rng.choice([-1.0, 1.0]))
    ecc = u * sgn * float(rng.uniform(0.2, 0.55)) * pw
    hn = float(rng.uniform(0.16, 0.24))
    b.add(x0 + ecc, y0, z, pw, pw, hn, role="pedestal")
    z += hn
    cx = x0 + ecc
    tier = 0
    while len(b.blocks) + 3 <= n:
        hd = float(rng.uniform(0.07, 0.12) if n > 24 else rng.uniform(0.1, 0.14))
        w = pw * (1.3 + 0.12 * min(tier, 4))
        shift = u * sgn * float(rng.uniform(0.0, 0.2)) * w
        b.add(cx + shift, y0, z, w, w * 0.88, hd, 0.18 * tier, role="deck")
        z += hd
        hw = float(rng.uniform(0.08, 0.14))
        arm = max(0.3 * w, 0.11)
        heavy = 1.0 + u * float(rng.uniform(0.0, 1.0))
        hl, hr = (hw, hw * heavy) if sgn > 0 else (hw * heavy, hw)
        b.add(cx + shift - arm, y0, z, 0.2, 0.26, hl, role="weight")
        b.add(cx + shift + arm, y0, z, 0.2, 0.26, hr, role="weight")
        z += max(hl, hr)
        if len(b.blocks) + 1 <= n and n > 24:
            b.add(cx + shift, y0, z, w * 0.9, w * 0.8, hd, role="deck")
            z += hd
        cx += shift
        tier += 1
    return None


def gen_mobile_balance(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Multi-level balance sculpture: post, long arm resting on the post, end loads whose heights balance the arm
    about the post centre (imbalance ~ risk), the next post standing on the arm above the post."""
    z = z0
    h0 = float(rng.uniform(0.1, 0.14))
    b.add(x0, y0, z, 0.6, 0.6, h0, role="foundation")
    z += h0
    cx, cy = x0, y0
    clear = 0.0
    while len(b.blocks) + 4 <= n:
        a = float(rng.uniform(0.12, 0.18))
        hp = max(float(rng.uniform(0.1, 0.2)), clear + 0.01)
        b.add(cx, cy, z, a, a, hp, role="post")
        z += hp
        L = float(rng.uniform(0.8, 1.3))
        yaw = float(rng.uniform(-math.pi, math.pi))
        e = float(rng.uniform(-0.1, 0.1)) * L  # arm centre offset from the post along the arm
        ha = float(rng.uniform(0.05, 0.08))
        c, s = math.cos(yaw), math.sin(yaw)
        b.add(cx + e * c, cy + e * s, z, L, 0.12, ha, yaw, role="arm")
        z_arm = z + ha
        side = float(rng.uniform(0.1, 0.16))
        hl = float(rng.uniform(0.08, 0.14))
        x_l, x_r = e - 0.5 * L + 0.5 * side, e + 0.5 * L - 0.5 * side  # load centres relative to the post centre
        # torque balance about the post (arm self-weight included): m_l*|x_l| = m_r*x_r + m_arm*e
        m_arm = L * 0.12 * ha
        m_l = side * side * hl
        m_r = (m_l * abs(x_l) - m_arm * e) / max(x_r, 0.05)
        imbalance = 1.0 + u * float(rng.uniform(1.0, 4.0)) * float(rng.choice([-0.2, 1.0]))
        hr = min(max(m_r * imbalance / (side * side), 0.04), 0.6)
        b.add(cx + x_l * c, cy + x_l * s, z_arm, side, side, hl, yaw, role="load")
        b.add(cx + x_r * c, cy + x_r * s, z_arm, side, side, hr, yaw, role="load")
        clear = max(hl, hr)
        z = z_arm
    if len(b.blocks) < n:
        b.add(cx, cy, z, 0.16, 0.16, max(0.12, clear + 0.01), role="cap")
    return None


def gen_leaning_planks(b, rng, n, u, x0=0.0, y0=0.0, z0=0.0):
    """Planks leaning against a central column (2-4 faces, 1-2 planks per face; angle from vertical grows with
    risk), stacked in tiers on slabs sized for the next tier's plank feet. Non-vertical initial orientations."""
    tiers = 1 if n < 14 else (2 if n < 30 else (3 if n < 45 else 4))
    a = float(rng.uniform(0.18, 0.28)) * (1.0 - 0.35 * u)  # lighter, slimmer column at high risk
    plan, left = [], n
    for tier in range(tiers):
        budget = left // (tiers - tier)
        slab = 1 if tier < tiers - 1 else 0
        k = int(rng.integers(1, 3)) if budget < 8 else int(rng.integers(2, 5))
        per = 2 if budget - slab - 2 * k >= 4 and rng.random() < 0.5 else 1
        h_col = max(2, budget - slab - k * per)
        hb = float(rng.uniform(0.07, 0.12))
        phi = math.radians(min(58.0, 6.0 + u * 50.0 + float(rng.uniform(-3.0, 3.0))))
        t = float(rng.uniform(0.04, 0.06)) + u * float(rng.uniform(0.0, 0.07))  # heavier planks push harder
        w = min(float(rng.uniform(0.12, 0.2)) * (1.0 + 0.5 * u), 0.85 * a / per)
        H = h_col * hb
        L = 0.85 * H / math.cos(phi)
        q_local = quat_axis_angle([0.0, 1.0, 0.0], -phi)
        cs = corners([0.0, 0.0, 0.0], [t, w, L], q_local)
        px = 0.5 * a + 0.0003 - cs[:, 0].min()
        reach = px + cs[:, 0].max()
        plan.append(dict(k=k, per=per, h_col=h_col, hb=hb, t=t, w=w, L=L, q=q_local, px=px, pz=-cs[:, 2].min(), reach=reach,
                         slab=slab))
        left -= slab + k * per + h_col
    z = z0
    base_ang = float(rng.uniform(0, 0.5 * math.pi))
    for tier, p in enumerate(plan):
        for i in range(p["h_col"]):
            b.add(x0, y0, z + i * p["hb"], a, a, p["hb"], base_ang, role="column")
        faces = sorted(rng.choice(4, size=p["k"], replace=False).tolist()) if rng.random() > u else [int(rng.integers(0, 4))]
        for j in faces:
            side = base_ang + 0.5 * math.pi * j
            c, s = math.cos(side), math.sin(side)
            for m in range(p["per"]):
                off = 0.0 if p["per"] == 1 else (m - 0.5) * (p["w"] + 0.01)
                lx, ly = p["px"], off
                b.add_oriented([x0 + c * lx - s * ly, y0 + s * lx + c * ly, z + p["pz"]], [p["t"], p["w"], p["L"]],
                               quat_mul(quat_yaw(side), p["q"]), role="plank")
        z += p["h_col"] * p["hb"]
        if p["slab"]:
            hs = float(rng.uniform(0.06, 0.1))
            side_len = 2 * (plan[tier + 1]["reach"] + 0.06)
            b.add(x0, y0, z, side_len, side_len, hs, role="slab")
            z += hs
    return None


GENERATORS = dict(column_stack=gen_column_stack, spiral_stair=gen_spiral_stair, crane_counterweight=gen_crane_counterweight,
                  space_truss=gen_space_truss, bay_frame=gen_bay_frame, jenga_lattice=gen_jenga_lattice, tree_fork=gen_tree_fork,
                  composite=gen_composite, aspect_mix=gen_aspect_mix, settled_pile=gen_settled_pile, corbel_arch=gen_corbel_arch,
                  inverted_pedestal=gen_inverted_pedestal, mobile_balance=gen_mobile_balance, leaning_planks=gen_leaning_planks)


NO_LEAN = ("leaning_planks", "settled_pile")


def apply_lean(blocks, ratio, rng):
    """Global lean: shift every block horizontally by `gamma * z_centre` along a random direction, where
    `gamma = ratio * (base extent beyond the CoM) / (CoM height)`; ratio ~1 is the rigid-body tipping limit, so the
    stability boundary sits at a similar ratio for every family and size. Returns the lean gradient used."""
    if ratio <= 0:
        return 0.0
    pos = np.array([b["pos"] for b in blocks], dtype=np.float64)
    m = np.array([np.prod(b["dims"]) for b in blocks], dtype=np.float64)
    com = (pos * m[:, None]).sum(0) / m.sum()
    ang = float(rng.uniform(-math.pi, math.pi))
    d = np.array([math.cos(ang), math.sin(ang)])
    base = [corners(b["pos"], b["dims"], b["quat"]) for b in blocks]
    low = [c for c in base if c[:, 2].min() <= 0.002]
    if not low or com[2] <= 1e-3:
        return 0.0
    extent = max(float((c[:, :2] @ d).max()) for c in low) - float(com[:2] @ d)
    if extent <= 0:
        return 0.0
    gamma = ratio * extent / com[2]
    for b in blocks:
        b["pos"][0] += gamma * b["pos"][2] * d[0]
        b["pos"][1] += gamma * b["pos"][2] * d[1]
    return float(gamma)


def sample_tower(rng, family, bucket, u, lean=0.0, max_tries=40):
    """Return (blocks, n, meta) for `family` with a block count inside `bucket`, or (None, 0, None). Blocks carry
    pos, dims, quat (wxyz), role. `u` drives the family's own risk knobs; `lean` (ratio to the tipping limit) applies
    the global lean (skipped for families with their own non-vertical mechanics). Validity is checked in pybullet."""
    lo, hi = BUCKET_RANGE[bucket]
    for _ in range(max_tries):
        n = int(rng.integers(lo, hi + 1))
        b = Builder(rng, scale=float(rng.uniform(0.85, 1.2)))
        GENERATORS[family](b, rng, n, float(u))
        blocks = b.finish() if b.blocks else None
        if blocks and lo <= len(blocks) <= hi and complexity_bucket(len(blocks)) == bucket:
            gamma = apply_lean(blocks, float(lean), rng) if family not in NO_LEAN else 0.0
            return blocks, len(blocks), dict(risk=float(u), lean_ratio=float(lean) if family not in NO_LEAN else 0.0, lean_gamma=gamma)
    return None, 0, None
