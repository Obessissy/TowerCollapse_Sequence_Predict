"""Pure-NumPy procedural tower family generators (13 active families + 3 complexity buckets).

Adapted from the group's v9 Bullet benchmark (`task2_v8.bullet_datagen`) so that
`seqpred/generate_v9_mujoco.py` can run standalone without external repositories.
"""
from .families import NO_LEAN, SEEN, UNSEEN, sample_tower
from .geometry import BUCKETS, corners

__all__ = ["NO_LEAN", "SEEN", "UNSEEN", "BUCKETS", "sample_tower", "corners"]
