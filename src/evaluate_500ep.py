"""Comprehensive evaluation script for 500-episode V4 DS4 model and baselines.

Evaluates on:
- Dev seeds: 2000-2011 (diagnostic / validation)
- Test seeds: 3000-3011 (held-out final test)

Tracks:
1. Aggregate, eMBB, URLLC throughput (Mbps)
2. Overall demand satisfaction (%)
3. Individual UE demand satisfaction (UE1-UE8, %)
4. Hot-UE and Calm-UE cohort demand satisfaction (%)
5. URLLC deadline violation rate (%)
6. Average packet delay (ms)
7. Jain fairness index
8. Action diversity: unique actions and action entropy
9. Window-by-window dynamic adaptation across four 25-step windows
10. Paired differences against baselines (Action 8, Equal 25:25, Equal 45:5, Random, 150ep DS4)
"""

from __future__ import annotations

import argparse
import os
import json

import numpy as np
import pandas as pd

from src.oran_env_cohort import CohortAwareOranEnv
from src.oran_env_dynamic import NUM_ACTIONS, NUM_UES, decode_action
from src.dqn_agent import DQNAgent
from src.cohort_accounting import CohortTracker

LOADS = ["moderate", "high"]
SEED_SETS = {
    "dev": list(range(2000, 2012)),
    "test": list(range(3000, 3012))
}

MODELS = {
    "dqn_500ep_final": "models/double_dqn_500ep_seed0_final.pt",
    "dqn_500ep_seed0": "models/double_dqn_500ep_seed0_final.pt",
    "dqn_500ep_seed1": "models/double_dqn_500ep_seed1_best_val.pt",
    "dqn_500ep_seed2": "models/double_dqn_500ep_seed2_best_val.pt",
    "dqn_150ep_ds4": "models/double_dqn_150ep_baseline.pt"
}

BASELINES = [
    "fixed_act8",       # Action 8: 40/10 channel-greedy
    "fixed_act7",       # Action 7: 40/10 equal
    "fixed_act10",      # Action 10: Equal 45:5
    "equal_25_25",      # Action 4: Equal 25:25
    "random"            # Random allocation
]


def run_episode(method: str, load: str, seed: int, agent: DQNAgent | None = None,
                record_trace: bool = False):
    env = CohortAwareOranEnv(load, seed=seed, scenario_family="rotating_hot_ue", ds_weight=4.0)
    state = env.reset(seed=seed)
    rng = np.random.default_rng(5000 + seed)
    tracker = CohortTracker(num_ues=8, window_steps=25)

    done, t = False, 0
    action_counts = {}
    step_traces = []

    # Window-level tracking
    # Windows: 0 (steps 0-24), 1 (steps 25-49), 2 (steps 50-74), 3 (steps 75-99)
    window_data = [{"delivered_bits": 0, "offered_bytes": np.zeros(NUM_UES),
                    "served_bytes": np.zeros(NUM_UES), "actions": []} for _ in range(4)]

    while not done:
        w_idx = min(t // 25, 3)
        offers = env._pending_arrivals.copy()
        tracker.record_arrivals(t, offers)
        window_data[w_idx]["offered_bytes"] += offers
        pre_delivered = env.delivered_bytes.copy()

        if method.startswith("dqn"):
            action = agent.act(state, epsilon=0.0, greedy=True)
        elif method == "random":
            action = int(rng.integers(NUM_ACTIONS))
        elif method == "equal_25_25":
            action = 4
        elif method == "fixed_act7":
            action = 7
        elif method == "fixed_act8":
            action = 8
        elif method == "fixed_act10":
            action = 10
        else:
            raise ValueError(f"Unknown method {method}")

        action_counts[action] = action_counts.get(action, 0) + 1
        window_data[w_idx]["actions"].append(action)

        next_state, reward, done, info = env.step(action)
        served_step = env.delivered_bytes - pre_delivered
        tracker.record_served(t, served_step)
        window_data[w_idx]["delivered_bits"] += info.bits_delivered
        window_data[w_idx]["served_bytes"] += served_step

        if record_trace:
            hot_ue = int(env.hot_ue_trace[t]) if hasattr(env, "hot_ue_trace") else (t // 25) % 4
            step_traces.append({
                "step": t,
                "window": w_idx,
                "hot_ue": hot_ue,
                "action": action,
                "reward": reward,
                "bits_delivered": info.bits_delivered,
                "urllc_missed": info.urllc_missed,
                "ds_step": info.ds_step
            })

        state = next_state
        t += 1

    m = env.episode_metrics()
    res = tracker.results()

    hot_c, calm_c = [], []
    for w in range(4):
        hot_ue = int(env.hot_ue_trace[25 * w])
        hot_c.append(res["cohort_ds"][w, hot_ue])
        calm_c.append(np.mean([res["cohort_ds"][w, u] for u in range(4) if u != hot_ue]))

    ent = -sum((c / 100.0) * np.log2(c / 100.0) for c in action_counts.values())

    # Window metrics
    window_metrics = []
    for w in range(4):
        hot_ue = int(env.hot_ue_trace[25 * w])
        w_off = window_data[w]["offered_bytes"]
        w_serv = window_data[w]["served_bytes"]
        w_ds_ues = [(w_serv[u] / w_off[u]) if w_off[u] > 0 else 1.0 for u in range(NUM_UES)]
        w_ds_mean = float(np.mean(w_ds_ues)) * 100.0
        w_tput = (window_data[w]["delivered_bits"] / (25 * 0.25)) / 1e6
        # window fairness
        s2 = sum(w_ds_ues) ** 2
        ss = sum(x ** 2 for x in w_ds_ues)
        w_jain = (s2 / (NUM_UES * ss)) if ss > 0 else 1.0

        window_metrics.append({
            "method": method,
            "load": load,
            "seed": seed,
            "window": w,
            "hot_ue": hot_ue,
            "window_tput_mbps": w_tput,
            "window_ds_pct": w_ds_mean,
            "window_hot_cohort_ds_pct": float(res["cohort_ds"][w, hot_ue]) * 100.0,
            "window_calm_cohort_ds_pct": float(np.mean([res["cohort_ds"][w, u] for u in range(4) if u != hot_ue])) * 100.0,
            "window_jain": w_jain
        })

    m.update({
        "method": method,
        "load": load,
        "seed": seed,
        "hot_cohort_ds_pct": float(np.mean(hot_c)) * 100.0,
        "calm_cohort_ds_pct": float(np.mean(calm_c)) * 100.0,
        "action_entropy": ent,
        "top_action": max(action_counts, key=action_counts.get),
        "top_action_frac": max(action_counts.values()) / 100.0,
        "unique_actions": len(action_counts)
    })

    return m, window_metrics, step_traces


def evaluate_all(outdir: str = "results/final"):
    os.makedirs(outdir, exist_ok=True)

    loaded_agents = {}
    probe = CohortAwareOranEnv("moderate", seed=0, scenario_family="rotating_hot_ue", ds_weight=4.0)
    for mname, mpath in MODELS.items():
        if os.path.exists(mpath):
            ag = DQNAgent(probe.state_dim, NUM_ACTIONS, seed=0)
            ag.load(mpath)
            loaded_agents[mname] = ag
            print(f"Loaded agent {mname} from {mpath}")

    all_methods = list(loaded_agents.keys()) + BASELINES

    for seed_set in ["dev", "test"]:
        seeds = SEED_SETS[seed_set]
        print(f"\n================ Running full evaluation on {seed_set.upper()} seeds ({seeds}) ================")
        episode_rows = []
        window_rows = []
        all_traces = []

        for load in LOADS:
            for seed in seeds:
                for method in all_methods:
                    agent = loaded_agents.get(method, None)
                    rec = (seed == 3000 and load == "high" and method in ["dqn_500ep_final", "fixed_act8"])
                    m, w_metrics, traces = run_episode(method, load, seed, agent=agent, record_trace=rec)

                    flat = {k: v for k, v in m.items() if not isinstance(v, list)}
                    for i, v in enumerate(m["per_ue_demand_satisfaction_pct"]):
                        flat[f"ue{i+1}_ds_pct"] = v
                    episode_rows.append(flat)
                    window_rows.extend(w_metrics)
                    if rec:
                        for tr in traces:
                            tr["method"] = method
                            tr["load"] = load
                            tr["seed"] = seed
                        all_traces.extend(traces)

        df_ep = pd.DataFrame(episode_rows)
        df_win = pd.DataFrame(window_rows)

        ep_csv = os.path.join(outdir, f"eval_per_episode_{seed_set}.csv")
        win_csv = os.path.join(outdir, f"window_analysis_{seed_set}.csv")
        df_ep.to_csv(ep_csv, index=False)
        df_win.to_csv(win_csv, index=False)
        print(f"Saved {ep_csv}")
        print(f"Saved {win_csv}")

        # Summary computation
        summary_cols = [
            "aggregate_throughput_mbps", "embb_throughput_mbps", "urllc_throughput_mbps",
            "mean_demand_satisfaction_pct", "hot_cohort_ds_pct", "calm_cohort_ds_pct",
            "urllc_deadline_violation_pct", "avg_packet_delay_ms", "jain_fairness_index",
            "unique_actions", "action_entropy"
        ]
        summary_rows = []
        for (load, method), g in df_ep.groupby(["load", "method"]):
            row = {"seed_set": seed_set, "load": load, "method": method}
            for c in summary_cols:
                row[f"{c}_mean"] = g[c].mean()
                row[f"{c}_std"] = g[c].std()
            for u in range(1, 9):
                row[f"ue{u}_ds_pct_mean"] = g[f"ue{u}_ds_pct"].mean()
                row[f"ue{u}_ds_pct_std"] = g[f"ue{u}_ds_pct"].std()
            summary_rows.append(row)
        df_sum = pd.DataFrame(summary_rows)
        sum_csv = os.path.join(outdir, f"summary_{seed_set}.csv")
        df_sum.to_csv(sum_csv, index=False)
        print(f"Saved {sum_csv}")

        if all_traces:
            df_tr = pd.DataFrame(all_traces)
            tr_csv = os.path.join(outdir, "step_trace_seed_3000.csv")
            df_tr.to_csv(tr_csv, index=False)
            print(f"Saved {tr_csv}")


if __name__ == "__main__":
    evaluate_all()

