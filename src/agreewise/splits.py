"""Policy-level train/validation split of the official training set.

The tuning scripts choose parameters on the whole training split. This split is for checking
those choices on policies that were not used to make them (scripts/validate_lexical.py).
"""

from __future__ import annotations

import random
from typing import Iterable

VALIDATION_POLICIES = 5  # of the 27 train policies
SEED = 410


def split_train_policies(
    policy_ids: Iterable[str], n_validation: int = VALIDATION_POLICIES, seed: int = SEED
) -> tuple[list[str], list[str]]:
    """Return (train_ids, validation_ids), deterministic for a given seed.

    The split is by policy, never by question: every question about a policy is ranked against
    that policy's sentences, so splitting by question would put the same sentences on both sides.
    """
    ids = sorted(set(policy_ids))
    if not 0 < n_validation < len(ids):
        raise ValueError(f"n_validation must be between 1 and {len(ids) - 1}, got {n_validation}")
    validation = set(random.Random(seed).sample(ids, n_validation))
    return [p for p in ids if p not in validation], sorted(validation)
