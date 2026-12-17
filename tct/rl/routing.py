"""Gradient-routing coefficients (kept free of torch so the mock backend can import it)."""

from __future__ import annotations


def route_coefficients(route: str) -> tuple[float, float]:
    """(retain, forget) gradient multipliers for a gradient-routing destination.

    Flagged rollouts update only the forget adapter, doubled so that masking does not halve
    the total signal; anchor rollouts update only the retain adapter (Ward et al., GRAFT).
    """
    return {"both": (1.0, 1.0), "forget": (0.0, 2.0), "retain": (1.0, 0.0)}[route]
