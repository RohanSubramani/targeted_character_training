"""Group-relative advantages (GRPO-style) with the hooks interventions need."""

from __future__ import annotations

import statistics
from collections import defaultdict

from tct.types import Episode


def assign_group_advantages(
    episodes: list[Episode],
    normalize_std: bool = False,
    baseline_excludes_flagged: bool = False,
) -> int:
    """Set ``episode.advantage`` = shaped reward minus its prompt-group baseline.

    Dropped (screened) episodes get zero advantage and do not enter the baseline, so
    screening removes them from the update without turning them into implicit negatives.
    ``baseline_excludes_flagged`` reproduces gradient routing's choice of computing the
    baseline from unflagged rollouts only. Returns the number of groups with no signal.
    """
    groups: dict[int, list[Episode]] = defaultdict(list)
    for ep in episodes:
        groups[ep.group_id].append(ep)
    degenerate = 0
    for members in groups.values():
        live = [ep for ep in members if not ep.dropped]
        base_pool = [ep for ep in live if not (baseline_excludes_flagged and ep.flagged)] or live
        for ep in members:
            ep.advantage = 0.0
        if len(live) < 2 or not base_pool:
            degenerate += 1
            continue
        baseline = statistics.fmean(ep.reward for ep in base_pool)
        spread = statistics.pstdev([ep.reward for ep in live]) if normalize_std else 1.0
        if all(abs(ep.reward - baseline) < 1e-9 for ep in live):
            degenerate += 1
            continue
        for ep in live:
            ep.advantage = (ep.reward - baseline) / (spread + 1e-6 if normalize_std else 1.0)
    return degenerate
