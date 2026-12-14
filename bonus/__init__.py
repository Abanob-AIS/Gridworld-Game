"""Bonus task package — robustness under unseen environment variants.

The bonus evaluates already-trained, frozen policies on three held-out
environment variants (start distribution, transition dynamics, reward
schedule).  Nothing in this package trains, fine-tunes or re-plans a policy.
"""
from __future__ import annotations

from bonus.variants import (  # noqa: F401  (re-exported convenience API)
    CONDITIONS,
    METHODS,
    METHOD_LABELS,
    ORIGINAL,
    VARIANT_1_START,
    VARIANT_2_TRANSITION,
    VARIANT_3_REWARD,
    VariantSpec,
    config_payload,
    evaluate_frozen_policy,
    load_frozen_policy,
    make_env,
)
