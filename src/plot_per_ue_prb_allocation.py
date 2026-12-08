"""Generate per-UE eMBB PRB allocation graph and CSV for V4 DS4 (500 episodes).

Visualizes how the 45 eMBB PRBs are apportioned among UE1, UE2, UE3, and UE4
across 100 simulation steps under the rotating hot-UE traffic profile.

Outputs:
- results/final/per_ue_prb_allocation.csv
- results/final/fig_per_ue_embb_prb_allocation.png (.pdf)
- results/final/fig_per_ue_embb_prb_allocation_post_reclaim.png (.pdf)
"""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.oran_env_cohort import CohortAwareOranEnv
from src.dqn_agent import DQNAgent
from src.oran_env_dynamic import decode_action, EMBB_UES

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "font.family": "sans-serif"
})

OUT_DIR = "results/final"
os.makedirs(OUT_DIR, exist_ok=True)


def extract_per_ue_allocations(seed: int = 3000, load: str = "high"):
    """Extract step-by-step per-UE PRB allocations from trained 500-ep V4 DS4 DQN."""
    env = CohortAwareOranEnv(load, seed=seed, scenario_family="rotating_hot_ue")
    agent = DQNAgent(36, 15, seed=0)
    agent.load("models/double_dqn_500ep_seed0_final.pt")

    state = env.reset(seed=seed)
    records = []

    for t in range(100):
        action = agent.act(state, epsilon=0.0, greedy=True)
        eprb, uprb, embb_m, urllc_m = decode_action(action)
        
        # 1. Nominal intra-slice distribution of the 45 eMBB PRBs before reclaim
        a_embb, _ = env._allocate_slice(eprb, EMBB_UES, embb_m)
        
        # 2. Step environment (executes full allocation with opportunistic URLLC reclaim)
        state, reward, done, info = env.step(action)
        alloc = env.alloc_trace[-1]

        # Validations at step level
        assert a_embb[:4].sum() == 45, f"Nominal eMBB allocation sum {a_embb[:4].sum()} != 45 at step {t}"
        assert sum(alloc[:4]) + sum(alloc[4:]) == 50, f"Total PRB allocation != 50 at step {t}"
        assert all(x >= 0 for x in a_embb[:4]), f"Negative nominal PRB at step {t}"
        assert all(x >= 0 for x in alloc), f"Negative post-reclaim PRB at step {t}"

        records.append({
            "simulation_step": int(t),
            "ue1_allocated_prbs": int(a_embb[0]),
            "ue2_allocated_prbs": int(a_embb[1]),
            "ue3_allocated_prbs": int(a_embb[2]),
            "ue4_allocated_prbs": int(a_embb[3]),
            "total_embb_prbs": int(a_embb[:4].sum()),
            "total_urllc_prbs": int(uprb),
            "ue1_post_reclaim_prbs": int(alloc[0]),
            "ue2_post_reclaim_prbs": int(alloc[1]),
            "ue3_post_reclaim_prbs": int(alloc[2]),
            "ue4_post_reclaim_prbs": int(alloc[3]),
            "total_embb_post_reclaim_prbs": int(sum(alloc[:4])),
            "total_urllc_used_prbs": int(sum(alloc[4:])),
            "total_system_prbs": int(sum(alloc)),
            "hot_ue": int(env.hot_ue_trace[t]) + 1,
            "action": int(action)
        })

    df = pd.DataFrame(records)

    # Global Validation Checks (Section 5 of prompt)
    assert len(df) == 100, f"Expected 100 steps, got {len(df)}"
    assert (df["ue1_allocated_prbs"] + df["ue2_allocated_prbs"] + df["ue3_allocated_prbs"] + df["ue4_allocated_prbs"] == df["total_embb_prbs"]).all()
    assert (df["total_embb_prbs"] == 45).all(), "Total nominal eMBB PRBs must equal 45 at all steps"
    assert (df["total_system_prbs"] <= 50).all(), "Total system PRBs must never exceed 50"
    assert (df["ue1_allocated_prbs"] >= 0).all()
    assert (df["ue2_allocated_prbs"] >= 0).all()
    assert (df["ue3_allocated_prbs"] >= 0).all()
    assert (df["ue4_allocated_prbs"] >= 0).all()

    # Save CSV
    csv_path = os.path.join(OUT_DIR, "per_ue_prb_allocation.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")

    return df, env.hot_ue_trace


def plot_per_ue_allocation(df: pd.DataFrame, hot_ue_trace: np.ndarray, filename_prefix: str = "fig_per_ue_embb_prb_allocation"):
    """Plot high-resolution time series of per-UE eMBB PRB allocations."""
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)

    # Shaded window backgrounds and labels
    colors_win = ["#ccebc5", "#fed9a6", "#ffffcc", "#fbb4ae"]
    
    for w in range(4):
        start_step = w * 25
        end_step = (w + 1) * 25
        hue = int(hot_ue_trace[start_step]) + 1
        ax.axvspan(start_step, end_step, alpha=0.35, color=colors_win[w])
        ax.text(start_step + 12.5, 33, f"Window {w+1}\n(Hot: UE{hue})",
                ha="center", va="top", fontsize=9.5, fontweight="bold", alpha=0.85)

    steps = df["simulation_step"].values

    # Step-line plots for the four eMBB UEs (integer PRBs)
    ax.step(steps, df["ue1_allocated_prbs"], where="post", color="#1f77b4", linewidth=1.9, label="UE1 (eMBB)")
    ax.step(steps, df["ue2_allocated_prbs"], where="post", color="#ff7f0e", linewidth=1.9, label="UE2 (eMBB)")
    ax.step(steps, df["ue3_allocated_prbs"], where="post", color="#2ca02c", linewidth=1.9, label="UE3 (eMBB)")
    ax.step(steps, df["ue4_allocated_prbs"], where="post", color="#d62728", linewidth=1.9, label="UE4 (eMBB)")

    # Upper reference line: Total eMBB Allocation (45 PRBs)
    ax.axhline(45, color="#555555", linestyle=":", linewidth=1.5, alpha=0.7, label="Total eMBB Slice Allocation (45 PRBs)")

    ax.set_title("V4 DS4 (500 Episodes): Per-UE eMBB PRB Allocation Across Rotating Hot-UE Windows", pad=12)
    ax.set_xlabel("Simulation Step (250 ms / step)")
    ax.set_ylabel("PRBs Allocated")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)

    # Set integer ticks on both axes
    ax.set_xticks(np.arange(0, 101, 10))
    ax.set_yticks(np.arange(0, 49, 5))

    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.92, ncol=2)

    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, f"{filename_prefix}.png")
    out_pdf = os.path.join(OUT_DIR, f"{filename_prefix}.pdf")
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")


def plot_post_reclaim_allocation(df: pd.DataFrame, hot_ue_trace: np.ndarray):
    """Plot effective post-reclaim per-UE PRB allocations."""
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)

    colors_win = ["#ccebc5", "#fed9a6", "#ffffcc", "#fbb4ae"]
    for w in range(4):
        start_step = w * 25
        end_step = (w + 1) * 25
        hue = int(hot_ue_trace[start_step]) + 1
        ax.axvspan(start_step, end_step, alpha=0.35, color=colors_win[w])
        ax.text(start_step + 12.5, 34, f"Window {w+1}\n(Hot: UE{hue})",
                ha="center", va="top", fontsize=9.5, fontweight="bold", alpha=0.85)

    steps = df["simulation_step"].values

    ax.step(steps, df["ue1_post_reclaim_prbs"], where="post", color="#1f77b4", linewidth=1.9, label="UE1 (Effective)")
    ax.step(steps, df["ue2_post_reclaim_prbs"], where="post", color="#ff7f0e", linewidth=1.9, label="UE2 (Effective)")
    ax.step(steps, df["ue3_post_reclaim_prbs"], where="post", color="#2ca02c", linewidth=1.9, label="UE3 (Effective)")
    ax.step(steps, df["ue4_post_reclaim_prbs"], where="post", color="#d62728", linewidth=1.9, label="UE4 (Effective)")

    ax.step(steps, df["total_embb_post_reclaim_prbs"], where="post", color="#555555", linestyle="--", linewidth=1.5, alpha=0.75, label="Total Effective eMBB PRBs (46â€“50)")

    ax.set_title("V4 DS4 (500 Episodes): Effective Post-Reclaim Per-UE eMBB PRB Allocation", pad=12)
    ax.set_xlabel("Simulation Step (250 ms / step)")
    ax.set_ylabel("Effective PRBs Allocated")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)

    ax.set_xticks(np.arange(0, 101, 10))
    ax.set_yticks(np.arange(0, 53, 5))

    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.92, ncol=2)

    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "fig_per_ue_embb_prb_allocation_post_reclaim.png")
    out_pdf = os.path.join(OUT_DIR, "fig_per_ue_embb_prb_allocation_post_reclaim.pdf")
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png}")


def main():
    print("=== Extracting and Plotting Per-UE eMBB PRB Allocations ===")
    df, trace = extract_per_ue_allocations(seed=3000, load="high")
    plot_per_ue_allocation(df, trace, "fig_per_ue_embb_prb_allocation")
    plot_post_reclaim_allocation(df, trace)
    print("=== Per-UE Allocation Graph and CSV Completed Successfully ===")


if __name__ == "__main__":
    main()

