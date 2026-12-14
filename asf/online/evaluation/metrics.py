"""Metrics for online evaluation."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def penalised_runtime(runtime: float, cutoff: float, par_factor: float = 10.0) -> float:
    """PAR-k score of one run: the runtime if below ``cutoff``, else the penalty."""
    return float(runtime) if runtime < cutoff else float(cutoff * par_factor)


def closed_gap(
    selector_cost: float,
    sbs_cost: float,
    vbs_cost: float,
    maximize: bool = False,
) -> float:
    """Fraction of the SBS-VBS gap closed (1 = VBS, 0 = SBS)."""
    gap = vbs_cost - sbs_cost if maximize else sbs_cost - vbs_cost
    if gap <= 0:
        return float("nan")
    improvement = selector_cost - sbs_cost if maximize else sbs_cost - selector_cost
    return float(improvement / gap)


def detection_metrics(
    true_points: Sequence[int],
    detected: Sequence[int],
    tolerance: int = 100,
) -> dict[str, float]:
    """
    Compare detected drift steps with injected drift points.

    A drift point ``p`` is detected if some detection lies in
    ``[p, p + tolerance]``; its delay is that of the first one. Every
    detection inside the window of *some* drift point is a hit, so repeat
    signals within the window are not false alarms, and one detection can
    serve two drift points whose windows overlap. Only detections outside
    every window are false alarms. Returns ``mean_delay`` (over the detected
    drift points; NaN if none), ``n_missed`` and ``n_false_alarms``.
    """
    delays: list[int] = []
    missed = 0
    used: set[int] = set()
    for p in true_points:
        hits = [d for d in detected if p <= d <= p + tolerance]
        if hits:
            delays.append(min(hits) - p)
            used.update(hits)
        else:
            missed += 1
    false_alarms = len([d for d in detected if d not in used])
    return {
        "mean_delay": float(np.mean(delays)) if delays else float("nan"),
        "n_missed": float(missed),
        "n_false_alarms": float(false_alarms),
    }
