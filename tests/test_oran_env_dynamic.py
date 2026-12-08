"""Tests for the dynamic O-RAN environment."""

import numpy as np
import pytest

from src.oran_env_dynamic import (DynamicOranEnv, decode_action, TOTAL_PRBS, NUM_ACTIONS,
                             STEPS_PER_EPISODE, NUM_UES, EMBB_UES, URLLC_UES,
                             SCENARIO_FAMILIES)


def test_action_encoding_valid():
    assert NUM_ACTIONS == 15
    for a in range(NUM_ACTIONS):
        e, u, me, mu = decode_action(a)
        assert e + u == TOTAL_PRBS
        assert mu == 1
        assert me in (0, 1, 2)


def test_v3_state_dim_and_range():
    env = DynamicOranEnv("moderate", seed=3000)
    s = env.reset(seed=3000)
    assert s.shape == (env.state_dim,) == (36,)
    assert np.all(s >= 0) and np.all(s <= 2.0)


@pytest.mark.parametrize("family", SCENARIO_FAMILIES)
def test_dynamic_family_runs_and_traces(family):
    env = DynamicOranEnv("moderate", seed=3000, scenario_family=family)
    s = env.reset(seed=3000)
    done = False
    while not done:
        _, _, done, _ = env.step(8)
    assert len(env.alloc_trace) == STEPS_PER_EPISODE
    assert len(env.action_trace) == STEPS_PER_EPISODE
    assert env.embb_mult_trace.shape == (STEPS_PER_EPISODE, 4)
    assert env.urllc_mult_trace.shape == (STEPS_PER_EPISODE,)
    assert env.cqi_bias_trace.shape == (STEPS_PER_EPISODE,)
    m = env.episode_metrics()
    assert m["scenario_family"] == family
    assert 0.0 <= m["mean_demand_satisfaction_pct"] <= 100.0


@pytest.mark.parametrize("family", SCENARIO_FAMILIES)
def test_embb_demand_varies(family):
    env = DynamicOranEnv("moderate", seed=3001, scenario_family=family)
    env.reset(seed=3001)
    mult = env.embb_mult_trace
    assert mult.max() > 1.1, f"{family}: expected a high-load regime"
    assert mult.std() > 0.1, f"{family}: expected time variance in eMBB demand"


def test_urllc_bursts_are_real():
    env = DynamicOranEnv("high", seed=3002, scenario_family="bursty_urllc")
    env.reset(seed=3002)
    assert (env.urllc_mult_trace > 1.0).any(), "expected URLLC burst windows"
    # offered URLLC packets should be elevated inside the burst window
    done = False
    burst = env.urllc_mult_trace > 1.0
    while not done:
        _, _, done, _ = env.step(10)
    assert env.urllc_arrived_packets > 0


def test_determinism_same_seed_same_family():
    for fam in SCENARIO_FAMILIES:
        env = DynamicOranEnv("moderate", seed=777, scenario_family=fam); env.reset(seed=777)
        off = env.offered_bytes.copy(); cqi = env.cqi.copy()
        env = DynamicOranEnv("moderate", seed=777, scenario_family=fam); env.reset(seed=777)
        assert np.array_equal(env.offered_bytes, off)
        assert np.array_equal(env.cqi, cqi)


def test_abllocation_shapes_and_reclaim_bound():
    env = DynamicOranEnv("high", seed=3003, scenario_family="capacity_stress")
    env.reset(seed=3003)
    done = False
    while not done:
        alloc = env._allocate(8)
        assert alloc.sum() <= TOTAL_PRBS and np.all(alloc >= 0)
        _, _, done, _ = env.step(8)


def test_capacity_stress_cqi_dip():
    env = DynamicOranEnv("high", seed=3004, scenario_family="capacity_stress")
    env.reset(seed=3004)
    assert env.cqi_bias_trace.min() <= -3.0
    assert (env.cqi_bias_trace < 0).sum() >= 18


# ---------------------------------------------------------------
# rotating_hot_ue family
# ---------------------------------------------------------------
def test_rotating_hot_ue_windows_constant():
    env = DynamicOranEnv("moderate", seed=3005, scenario_family="rotating_hot_ue")
    env.reset(seed=3005)
    tr = env.hot_ue_trace
    for w in range(4):
        window = tr[25 * w:25 * (w + 1)]
        assert len(set(window.tolist())) == 1, f"window {w}: hot UE not constant"


def test_rotating_hot_ue_multiplier_shape():
    env = DynamicOranEnv("moderate", seed=3006, scenario_family="rotating_hot_ue")
    env.reset(seed=3006)
    for w in range(4):
        ue = int(env.hot_ue_trace[25 * w])
        seg = env.embb_mult[25 * w:25 * (w + 1)]
        assert seg[:, ue].mean() > 2.5, "hot UE multiplier too small"
        others = [u for u in range(4) if u != ue]
        assert seg[:, others].mean() < 0.8, "calm UEs should be depressed"


def test_rotating_hot_ue_hot_ue_gets_most_offered_bytes():
    env = DynamicOranEnv("moderate", seed=3007, scenario_family="rotating_hot_ue")
    env.reset(seed=3007)
    per_window = [[0.0] * 4 for _ in range(4)]
    done = False
    t = 0
    while not done:
        w = min(t // 25, 3)
        for i in range(4):
            per_window[w][i] += float(env._pending_arrivals[i])
        _, _, done, _ = env.step(8)
        t += 1
    for w in range(4):
        hot = int(env.hot_ue_trace[25 * w])
        hot_offer = per_window[w][hot]
        others = [per_window[w][u] for u in range(4) if u != hot]
        assert hot_offer > 1.5 * max(others), f"window {w}: hot UE not dominant in offered bytes"


def test_rotating_hot_ue_demand_is_nonnegative():
    env = DynamicOranEnv("moderate", seed=3008, scenario_family="rotating_hot_ue")
    env.reset(seed=3008)
    done = False
    while not done:
        _, _, done, _ = env.step(10)
    assert (env.offered_bytes >= 0).all()


def test_rotating_hot_ue_state_observability():
    """The hot eMBB UE must become the largest demand-EMA both internally and in state."""
    env = DynamicOranEnv("moderate", seed=3009, scenario_family="rotating_hot_ue")
    env.reset(seed=3009)
    for _ in range(15):
        env.step(8)
    hot = int(env.hot_ue_trace[0])
    assert env.demand_ema[:4].argmax() == hot
    s = env._get_state()
    ema_feats = s[2::4][:4]           # per-UE demand-EMA features (UE1..UE8)
    assert int(np.argmax(ema_feats)) == hot

