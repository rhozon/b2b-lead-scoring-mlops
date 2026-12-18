"""Counter-based random numbers.

`stream(seed, *key)` returns a Philox generator whose key is a hash of (seed, *key). The same key
always gives the same draws, whatever else happened in the simulation, so two routing policies run
on the same world see the same uniforms for every account and week (common random numbers): a
policy changes what the uniforms are compared against, never the uniforms themselves.
"""
from __future__ import annotations

import hashlib

import numpy as np


def _key(seed: int, *key: int | str) -> int:
    blob = repr((int(seed), *[k if isinstance(k, str) else int(k) for k in key])).encode()
    return int.from_bytes(hashlib.blake2b(blob, digest_size=16).digest(), "little")


def stream(seed: int, *key: int | str) -> np.random.Generator:
    return np.random.Generator(np.random.Philox(key=_key(seed, *key)))


def rep_seed(seed: int, rep: int) -> int:
    """Seed of replicate `rep` of a study keyed by `seed`."""
    return _key(seed, "rep", rep) % (2**31 - 1)
