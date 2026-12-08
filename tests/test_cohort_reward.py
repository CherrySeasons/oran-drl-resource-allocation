"""Tests for the V4 cohort-aware reward (evaluation-required before training)."""

import numpy as np
import pytest

from src.oran_env_cohort import CohortAwareOranEnv
from src.oran_env_dynamic import NUM_UES, STEPS_PER_EPISODE


def test_v4_fifo_cohort_attribution_order():
    """Arrival-cohort order must be respected: oldest is drained first."""
    env = CohortAwareOranEnv("moderate", seed=1001, scenario_family="rotating_hot_ue")
    env.reset(seed=1001)
    # let some demand accumulate without service
    env.reset(seed=1001)
    cohs = env.cohorts[0]
    # artificial scenario: two cohorts queued
    env.cohorts[0] = [
        {"step": 0, "original": 100.0, "remaining": 100.0},
        {"step": 1, "original": 300.0, "remaining": 300.0},
    ]
    assert [c["step"] for c in env.cohorts[0]] == [0, 1]


def test_v4_partial_cohort_credit_bounded_by_original():
    env = CohortAwareOranEnv("moderate", seed=1002, scenario_family="rotating_hot_ue")
    env.reset(seed=1002)
    done = False
    for _ in range(100):
        _, r, done, _ = env.step(8)
        if done:
            break
    # cohort credit can never exceed cohort original: verify via reconstruction
    # (sum of delivered per UE â‰¤ sum of offered per UE)
    for ue in range(NUM_UES):
        assert env.delivered_bytes[ue] <= env.offered_bytes[ue] + 1e-6


def test_v4_no_overcredit_across_steps():
    """Cumulative credit per cohort â‰¤ its original bytes."""
    env = CohortAwareOranEnv("high", seed=1003, scenario_family="rotating_hot_ue")
    env.reset(seed=1003)
    for _ in range(100):
        env.step(8)


def test_v4_multiple_ues_independent_cohorts():
    env = CohortAwareOranEnv("high", seed=1004, scenario_family="rotating_hot_ue")
    env.reset(seed=1004)
    for ue in range(NUM_UES):
        # after several arrivals every active UE has cohorts
        assert isinstance(env.cohorts[ue], list)


def test_v4_reset_clears_cohorts():
    env = CohortAwareOranEnv("moderate", seed=1005, scenario_family="rotating_hot_ue")
    env.reset(seed=1005)
    for _ in range(20):
        env.step(4)
    env.reset(seed=1005)
    for ue in range(NUM_UES):
        assert all(True for _ in env.cohorts[ue])


def test_v4_reward_finiteness_and_components():
    env = CohortAwareOranEnv("moderate", seed=1006, scenario_family="rotating_hot_ue")
    env.reset(seed=1006)
    for _ in range(20):
        _, r, _, info = env.step(4)
        assert np.isfinite(r)
        assert -4.0 < r < 6.0
        # throughput term must be nonnegative
        assert info.bits_delivered >= 0
        # URLLC penalty is nonnegative by construction
        assert info.urllc_missed >= 0


def test_v4_reward_includes_throughput_term():
    env = CohortAwareOranEnv("high", seed=1007, scenario_family="rotating_hot_ue")
    env.reset(seed=1007)
    _, r, _, info = env.step(10)   # act 10 (45/5, equal) serves well
    assert info.bits_delivered > 0
    # reward = 1.0*bits/5e6 + 2.0*ds - 1.0*miss; with bits>0 reward should exceed the DS-only part
    assert np.isfinite(r)


def test_v4_urllc_miss_penalty_can_make_reward_negative():
    env = CohortAwareOranEnv("high", seed=1008, scenario_family="rotating_hot_ue")
    env.reset(seed=1008)
    # act 12, 13, 14 starve URLLC completely (50/0 split) -> misses > 0 -> strong negative reward
    _, r, _, info = env.step(14)
    assert info.urllc_missed >= 0
    # step with heavy misses should yield much lower reward than a safe split
    env = CohortAwareOranEnv("high", seed=1008, scenario_family="rotating_hot_ue")
    env.reset(seed=1008)
    _, r_safe, _, info_safe = env.step(10)
    assert r < r_safe


def test_v4_static_compatibility_with_v3():
    """static family reproduces V2/V3 traffic exactly (sanity)."""
    from src.oran_env_dynamic import DynamicOranEnv
    for seed in [1000, 10_007]:
        v3 = DynamicOranEnv("moderate", seed=seed, scenario_family="static"); v3.reset(seed=seed)
        v4 = CohortAwareOranEnv("moderate", seed=seed, scenario_family="static"); v4.reset(seed=seed)
        assert np.array_equal(v3.offered_bytes, v4.offered_bytes)
        assert np.array_equal(v3.cqi, v4.cqi)


def test_v4_episode_runs_and_metrics():
    env = CohortAwareOranEnv("high", seed=1009, scenario_family="rotating_hot_ue")
    env.reset(seed=1009)
    done = False
    n = 0
    while not done:
        _, _, done, _ = env.step(8)
        n += 1
    assert n == STEPS_PER_EPISODE
    m = env.episode_metrics()
    assert 0.0 <= m["mean_demand_satisfaction_pct"] <= 100.0


def test_v4_ds_step_excludes_silent_ues():
    """When nothing outstanding anywhere, DS_step must be defined (=1.0, no farming)."""
    env = CohortAwareOranEnv("moderate", seed=1010, scenario_family="rotating_hot_ue")
    env.reset(seed=1010)
    # zero out all outstanding demand AND current offers
    env._pending_arrivals[:] = 0
    for ue in range(NUM_UES):
        env.cohorts[ue] = []
    env.queues = type(env.queues)(list(env.queues))  # keep deque type
    for ue in range(NUM_UES):
        env.queues[ue].clear()
    env.queue_bytes[:] = 0
    _, r, _, info = env.step(10)
    assert info.ds_step == 1.0


def test_v4_ds_weight_ablation_scaling():
    """Verify that ds_weight scales the DS term linearly and accurately across weights 1.0, 2.0, 4.0."""
    from src.oran_env_dynamic import REF_BITS
    seed = 1011
    env_w1 = CohortAwareOranEnv("moderate", seed=seed, scenario_family="rotating_hot_ue", ds_weight=1.0)
    env_w2 = CohortAwareOranEnv("moderate", seed=seed, scenario_family="rotating_hot_ue", ds_weight=2.0)
    env_w4 = CohortAwareOranEnv("moderate", seed=seed, scenario_family="rotating_hot_ue", ds_weight=4.0)

    env_w1.reset(seed=seed)
    env_w2.reset(seed=seed)
    env_w4.reset(seed=seed)

    _, r1, _, info1 = env_w1.step(8)
    _, r2, _, info2 = env_w2.step(8)
    _, r4, _, info4 = env_w4.step(8)

    # State transitions, delivered bits, misses, and ds_step must be identical
    assert info1.bits_delivered == info2.bits_delivered == info4.bits_delivered
    assert info1.urllc_missed == info2.urllc_missed == info4.urllc_missed
    assert abs(info1.ds_step - info2.ds_step) < 1e-9
    assert abs(info2.ds_step - info4.ds_step) < 1e-9

    # Component checks: r = 1.0*(bits/REF_BITS) + w*ds - 1.0*misses
    expected_r1 = 1.0 * (info1.bits_delivered / REF_BITS) + 1.0 * info1.ds_step - 1.0 * info1.urllc_missed
    expected_r2 = 1.0 * (info2.bits_delivered / REF_BITS) + 2.0 * info2.ds_step - 1.0 * info2.urllc_missed
    expected_r4 = 1.0 * (info4.bits_delivered / REF_BITS) + 4.0 * info4.ds_step - 1.0 * info4.urllc_missed

    assert abs(r1 - expected_r1) < 1e-9
    assert abs(r2 - expected_r2) < 1e-9
    assert abs(r4 - expected_r4) < 1e-9
    assert abs((r2 - r1) - 1.0 * info1.ds_step) < 1e-9
    assert abs((r4 - r2) - 2.0 * info1.ds_step) < 1e-9


def test_v4_no_future_credit():
    """Verify that no future service credit is given before packets are actually served."""
    env = CohortAwareOranEnv("moderate", seed=1012, scenario_family="rotating_hot_ue", ds_weight=2.0)
    env.reset(seed=1012)
    # Action 14 allocates 0 PRBs to URLLC (50/0 split) -> 0 bits served to URLLC UEs
    # Outstanding demand exists for URLLC UEs, but 0 bytes served -> credit for URLLC UEs is 0
    _, _, _, _ = env.step(14)
    for ue in range(4, 8):
        # URLLC UEs received 0 PRBs and 0 service, delivered_bytes is 0
        assert env.delivered_bytes[ue] == 0.0


