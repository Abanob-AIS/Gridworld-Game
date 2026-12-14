"""hashing.py — Cryptographic fingerprints of frozen policies and files.

The SHA-256 digest of a policy is computed from the raw bytes of the arrays
that define it, so a changed table, weight or policy entry always changes the
digest.  Digests are taken before and after every evaluation condition; a
mismatch stops the run.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np


def array_hash(array: np.ndarray) -> str:
    """SHA-256 of an array's dtype, shape and C-order bytes."""
    arr = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(arr.dtype).encode("ascii"))
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def file_hash(path: str | Path) -> str:
    """SHA-256 of a file on disk."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def policy_arrays(agent: Any, method: str) -> dict[str, np.ndarray]:
    """Return the arrays that define a frozen policy.

    vi  : the greedy policy table (and V for the value-function hash)
    ql  : the Q-table
    rf  : every network parameter matrix and bias
    """
    if method == "vi":
        return {"policy": np.asarray(agent.policy), "V": np.asarray(agent.V)}
    if method == "ql":
        return {"Q": np.asarray(agent.Q)}
    if method == "rf":
        network = agent.network
        return {
            "W1": np.asarray(network.W1),
            "b1": np.asarray(network.b1),
            "W2": np.asarray(network.W2),
            "b2": np.asarray(network.b2),
        }
    raise ValueError(f"Unknown method: {method!r}")


def policy_hashes(agent: Any, method: str) -> dict[str, str]:
    """Per-array SHA-256 digests plus one combined policy digest."""
    arrays = policy_arrays(agent, method)
    per_array = {name: array_hash(value) for name, value in arrays.items()}
    combined = hashlib.sha256()
    for name in sorted(per_array):
        combined.update(name.encode("ascii"))
        combined.update(per_array[name].encode("ascii"))
    per_array["policy_hash"] = combined.hexdigest()
    return per_array


def policies_identical(hash_a: dict[str, str], hash_b: dict[str, str]) -> bool:
    """True when two hash records describe the same frozen policy."""
    return hash_a.get("policy_hash") == hash_b.get("policy_hash")
