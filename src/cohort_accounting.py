"""Cohort-level (window) demand-satisfaction accounting for evaluation only.

Fixes the window-level attribution bug in the original per-window diagnostic:
previously, bytes delivered during window w were compared against bytes offered in
window w, even if they served *older* backlog. This tracker attributes served bytes
to their arrival cohort (FIFO per UE, matching the queue semantics) so:

  cohort_DS(window w, UE i) = (offered_{w,i} - unserved_cohort_bytes_{w,i}) / offered_{w,i}

Episode-level DS is unaffected. Implementation is evaluation instrumentation only;
the training environment is not modified.
"""

from __future__ import annotations

import numpy as np


class CohortTracker:
    def __init__(self, num_ues: int = 8, window_steps: int = 25):
        self.num_ues = num_ues
        self.window_steps = window_steps
        self.residuals: list[list[list[float]]] = [[] for _ in range(num_ues)]
        self.offered = np.zeros((4, num_ues), dtype=np.float64)

    def window_of(self, step: int) -> int:
        return min(step // self.window_steps, 3)

    def record_arrivals(self, step: int, offered_bytes: np.ndarray) -> None:
        w = self.window_of(step)
        for ue in range(self.num_ues):
            b = float(offered_bytes[ue])
            if b > 0.0:
                self.residuals[ue].append([float(w), b])
                self.offered[w, ue] += b

    def record_served(self, step: int, served_bytes: np.ndarray) -> None:
        for ue in range(self.num_ues):
            remaining = float(served_bytes[ue])
            while remaining > 1e-9 and self.residuals[ue]:
                cohort = self.residuals[ue][0]
                x = min(cohort[1], remaining)
                cohort[1] -= x
                remaining -= x
                if cohort[1] <= 1e-9:
                    self.residuals[ue].pop(0)

    def results(self) -> dict:
        ds = np.zeros((4, self.num_ues), dtype=np.float64)
        unserved = np.zeros((4, self.num_ues), dtype=np.float64)
        for ue in range(self.num_ues):
            for w, rem in self.residuals[ue]:
                unserved[int(w), ue] += rem
        for w in range(4):
            for ue in range(self.num_ues):
                off = self.offered[w, ue]
                ds[w, ue] = (off - unserved[w, ue]) / off if off > 0 else 1.0
        return {"offered": self.offered, "unserved": unserved, "cohort_ds": ds}


def mean_ds(tracker: CohortTracker) -> float:
    res = tracker.results()["cohort_ds"]
    off = tracker.offered
    mask = off > 0
    return float(res[mask].mean()) if mask.any() else 1.0

