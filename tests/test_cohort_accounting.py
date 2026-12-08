"""Tests for cohort-level DS accounting (evaluation instrumentation)."""

import numpy as np

from src.cohort_accounting import CohortTracker


def arr(ue, value):
    a = np.zeros(8)
    a[ue] = value
    return a


def _simulate(offers, served):
    tr = CohortTracker(num_ues=8, window_steps=25)
    for t, (o, s) in enumerate(zip(offers, served)):
        tr.record_arrivals(t, np.asarray(o, dtype=np.float64))
        tr.record_served(t, np.asarray(s, dtype=np.float64))
    return tr


def test_cohort_attribution_simple():
    offers = [arr(0, 100.0)] + [arr(0, 0)] * 25 + [arr(0, 300.0)] + [arr(0, 0)] * 74
    served = [arr(0, 0), arr(0, 100.0)] + [arr(0, 0)] * 24 + [arr(0, 200.0)] + [arr(0, 0)] * 74
    tr = _simulate(offers, served)
    res = tr.results()
    assert res["cohort_ds"][0, 0] == 1.0                 # window 0 cohort fully delivered
    # FIFO: step-26 serve of 200 bytes drains cohort B (window 1), 200/300 delivered
    assert abs(res["cohort_ds"][1, 0] - 200 / 300) < 1e-9


def test_carryover_not_counted_as_current_window():
    offers = [arr(0, 500.0)] + [arr(0, 0)] * 99
    served = [arr(0, 0)] * 25 + [arr(0, 500.0)] + [arr(0, 0)] * 74
    tr = _simulate(offers, served)
    res = tr.results()
    assert res["cohort_ds"][0, 0] == 1.0    # window 0 cohort fully delivered in window 1
    assert res["cohort_ds"][1, 0] == 1.0    # window 1 had no offers -> DS defined as 1


def test_partial_oldest_cohort_served_first():
    offers = [arr(0, 100.0)] + [arr(0, 0)] * 24 + [arr(0, 100.0)] + [arr(0, 0)] * 74
    served = [arr(0, 0)] * 24 + [arr(0, 60.0)] + [arr(0, 0)] * 74
    tr = _simulate(offers, served)
    res = tr.results()
    assert abs(res["cohort_ds"][0, 0] - 0.6) < 1e-9   # oldest cohort drained first
    assert res["cohort_ds"][1, 0] == 0.0              # window 1 cohort untouched

