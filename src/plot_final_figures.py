"""Generate publication-quality figures for final BTP report and presentation.

Outputs saved in results/final/:
1. fig1_rotating_hot_ue_traffic.png (.pdf)
2. fig2_action_selection_adaptation.png (.pdf)
3. fig3_cohort_and_per_ue_demand_satisfaction.png (.pdf)
4. fig4_overall_performance_comparison.png (.pdf)
5. fig5_training_curves.png (.pdf)
"""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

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


def plot_fig1_traffic(outdir: str):
    """Figure 1: Rotating hot-UE traffic pattern across the 100-step episode."""
    from src.oran_env_cohort import CohortAwareOranEnv

    env = CohortAwareOranEnv("high", seed=3000, scenario_family="rotating_hot_ue")
    env.reset(seed=3000)

    steps = 100
    traffic = np.zeros((steps, 8))
    for t in range(steps):
        offers = env._pending_arrivals.copy()
        traffic[t, :] = offers / 1000.0  # kBytes
        env.step(8)

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=300)

    # Shade the 4 rotation windows
    colors_win = ["#e8f4f8", "#fcf4e8", "#f4f8e8", "#f8e8f4"]
    for w in range(4):
        ax.axvspan(w * 25, (w + 1) * 25, alpha=0.5, color=colors_win[w], label=f"Window {w+1}: UE {w+1} Hot" if w==0 else f"Window {w+1}: UE {w+1} Hot")

    # Plot eMBB UEs (UE 1 to 4)
    styles = ["-", "--", "-.", ":"]
    ue_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for u in range(4):
        ax.plot(range(steps), traffic[:, u], label=f"eMBB UE {u+1}", color=ue_colors[u], linestyle=styles[u], linewidth=2.0)

    # Plot URLLC average as dashed gray
    urllc_avg = np.mean(traffic[:, 4:], axis=1)
    ax.plot(range(steps), urllc_avg, label="URLLC UEs (mean)", color="#7f7f7f", linestyle="-", linewidth=1.5, alpha=0.8)

    ax.set_xlabel("Simulation Step (250 ms / step)")
    ax.set_ylabel("Offered Traffic (kBytes / step)")
    ax.set_title("Rotating Hot-UE Dynamic Traffic Profile Across Episode Windows")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xlim(0, 100)
    ax.legend(loc="upper right", ncol=3, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_rotating_hot_ue_traffic.png"))
    fig.savefig(os.path.join(outdir, "fig1_rotating_hot_ue_traffic.pdf"))
    plt.close(fig)
    print("Saved Figure 1.")


def plot_fig2_adaptation(outdir: str):
    """Figure 2: DQN action selection aligned with hot-UE transitions (150ep vs 500ep)."""
    from src.oran_env_cohort import CohortAwareOranEnv
    from src.oran_env_dynamic import decode_action
    from src.dqn_agent import DQNAgent

    probe = CohortAwareOranEnv("high", seed=3000, scenario_family="rotating_hot_ue")
    agent_150 = DQNAgent(36, 15, seed=0)
    agent_150.load("models/double_dqn_150ep_baseline.pt")

    agent_500 = DQNAgent(36, 15, seed=0)
    agent_500.load("models/double_dqn_500ep_seed0_final.pt")

    # Run seed 3000 high load
    env150 = CohortAwareOranEnv("high", seed=3000, scenario_family="rotating_hot_ue")
    s150 = env150.reset(seed=3000)
    acts_150, embb_prbs_150 = [], []
    for _ in range(100):
        a = agent_150.act(s150, epsilon=0.0, greedy=True)
        eprb, _, _, _ = decode_action(a)
        acts_150.append(a)
        embb_prbs_150.append(eprb)
        s150, _, _, _ = env150.step(a)

    env500 = CohortAwareOranEnv("high", seed=3000, scenario_family="rotating_hot_ue")
    s500 = env500.reset(seed=3000)
    acts_500, embb_prbs_500 = [], []
    for _ in range(100):
        a = agent_500.act(s500, epsilon=0.0, greedy=True)
        eprb, _, _, _ = decode_action(a)
        acts_500.append(a)
        embb_prbs_500.append(eprb)
        s500, _, _, _ = env500.step(a)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, dpi=300)

    # Windows shading
    for ax in [ax1, ax2]:
        for w in range(4):
            ax.axvspan(w * 25, (w + 1) * 25, alpha=0.3, color=["#ccebc5", "#fed9a6", "#ffffcc", "#fbb4ae"][w])
            ax.text(w * 25 + 12.5, 48, f"Window {w+1} (Hot: UE{w+1})", ha="center", va="top", fontsize=9, fontweight="bold", alpha=0.7)

    # Panel 1: 150-ep model
    ax1.step(range(100), embb_prbs_150, where="post", color="#2b83ba", linewidth=2.0, label="150-ep DQN eMBB PRBs")
    ax1.axhline(40, color="#d7191c", linestyle="--", alpha=0.7, label="Action 8 (40 PRBs)")
    ax1.set_ylabel("eMBB PRBs Allocated")
    ax1.set_title("V4 DS4 (150 Episodes): Dynamic Inter-Slice Fluctuation")
    ax1.set_ylim(5, 52)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right")

    # Panel 2: 500-ep model
    ax2.step(range(100), embb_prbs_500, where="post", color="#1a9641", linewidth=2.0, label="500-ep Final DQN eMBB PRBs")
    ax2.axhline(40, color="#d7191c", linestyle="--", alpha=0.7, label="Action 8 (40 PRBs)")
    ax2.set_xlabel("Simulation Step (250 ms / step)")
    ax2.set_ylabel("eMBB PRBs Allocated")
    ax2.set_title("V4 DS4 (500 Episodes): Converged Optimal 45-PRB Allocation with URLLC Protection")
    ax2.set_ylim(5, 52)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "fig2_action_selection_adaptation.png"))
    fig.savefig(os.path.join(outdir, "fig2_action_selection_adaptation.pdf"))
    plt.close(fig)
    print("Saved Figure 2.")


def plot_fig3_per_ue_cohort_ds(outdir: str):
    """Figure 3: Per-UE and hot/calm cohort demand satisfaction on test set."""
    df_ep = pd.read_csv("results/final/eval_per_episode_test.csv")
    methods = ["dqn_500ep_final", "dqn_150ep_ds4", "fixed_act8", "fixed_act10", "equal_25_25"]
    labels = ["DQN 500ep", "DQN 150ep", "Fixed Act 8", "Fixed Act 10", "Equal 25:25"]
    colors = ["#1a9641", "#2b83ba", "#fdae61", "#d7191c", "#9970ab"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    # Panel 1: Per-UE Demand Satisfaction (High Load)
    sub_h = df_ep[df_ep.load == "high"]
    x = np.arange(8)
    width = 0.15

    for i, (m, lbl, col) in enumerate(zip(methods, labels, colors)):
        ue_means = [sub_h[sub_h.method == m][f"ue{u+1}_ds_pct"].mean() for u in range(8)]
        ax1.bar(x + i * width, ue_means, width=width, label=lbl, color=col, alpha=0.9)

    ax1.set_xlabel("User Equipment (UE 1-4: eMBB, UE 5-8: URLLC)")
    ax1.set_ylabel("Demand Satisfaction (%)")
    ax1.set_title("Per-UE Demand Satisfaction (High Load, Test Seeds)")
    ax1.set_xticks(x + width * 2)
    ax1.set_xticklabels([f"UE {u+1}" for u in range(8)])
    ax1.grid(True, linestyle="--", alpha=0.4, axis="y")
    ax1.set_ylim(0, 105)
    ax1.legend(loc="lower right")

    # Panel 2: Hot vs Calm Cohort DS
    x_coh = np.arange(2)
    width_coh = 0.15
    for i, (m, lbl, col) in enumerate(zip(methods, labels, colors)):
        hot_mean = sub_h[sub_h.method == m]["hot_cohort_ds_pct"].mean()
        calm_mean = sub_h[sub_h.method == m]["calm_cohort_ds_pct"].mean()
        hot_std = sub_h[sub_h.method == m]["hot_cohort_ds_pct"].std()
        calm_std = sub_h[sub_h.method == m]["calm_cohort_ds_pct"].std()
        ax2.bar(x_coh + i * width_coh, [hot_mean, calm_mean], yerr=[hot_std, calm_std], capsize=3,
                width=width_coh, label=lbl, color=col, alpha=0.9)

    ax2.set_xlabel("Traffic Cohort Group")
    ax2.set_ylabel("Cohort Demand Satisfaction (%)")
    ax2.set_title("Cohort-Level Demand Satisfaction (High Load, Test Seeds)")
    ax2.set_xticks(x_coh + width_coh * 2)
    ax2.set_xticklabels(["Hot-UE Cohorts (5.0x)", "Calm-UE Cohorts (0.5x)"])
    ax2.grid(True, linestyle="--", alpha=0.4, axis="y")
    ax2.set_ylim(0, 75)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "fig3_cohort_and_per_ue_demand_satisfaction.png"))
    fig.savefig(os.path.join(outdir, "fig3_cohort_and_per_ue_demand_satisfaction.pdf"))
    plt.close(fig)
    print("Saved Figure 3.")


def plot_fig4_overall_comparison(outdir: str):
    """Figure 4: Overall performance comparison across all methods on test seeds."""
    df_sum = pd.read_csv("results/final/summary_test.csv")

    methods = ["dqn_500ep_final", "dqn_150ep_ds4", "fixed_act8", "fixed_act10", "fixed_act7", "equal_25_25", "random"]
    labels = ["DQN 500ep", "DQN 150ep", "Fixed Act 8", "Fixed Act 10", "Fixed Act 7", "Equal 25:25", "Random"]
    colors = ["#1a9641", "#2b83ba", "#fdae61", "#d7191c", "#f46d43", "#9970ab", "#8c510a"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=300)

    # 1. Throughput (High Load)
    ax = axes[0, 0]
    sub = df_sum[df_sum.load == "high"].set_index("method")
    tputs = [sub.loc[m]["aggregate_throughput_mbps_mean"] for m in methods]
    tput_stds = [sub.loc[m]["aggregate_throughput_mbps_std"] for m in methods]
    bars = ax.bar(range(len(methods)), tputs, yerr=tput_stds, capsize=4, color=colors, alpha=0.9)
    ax.set_ylabel("Throughput (Mbps)")
    ax.set_title("Aggregate Throughput (High Load)")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(20, 28)
    ax.grid(True, linestyle=":", alpha=0.5, axis="y")

    # 2. Demand Satisfaction (Moderate & High)
    ax = axes[0, 1]
    sub_m = df_sum[df_sum.load == "moderate"].set_index("method")
    sub_h = df_sum[df_sum.load == "high"].set_index("method")
    ds_m = [sub_m.loc[m]["mean_demand_satisfaction_pct_mean"] for m in methods]
    ds_h = [sub_h.loc[m]["mean_demand_satisfaction_pct_mean"] for m in methods]
    w = 0.35
    x = np.arange(len(methods))
    ax.bar(x - w/2, ds_m, width=w, label="Moderate Load", color="#4393c3", alpha=0.9)
    ax.bar(x + w/2, ds_h, width=w, label="High Load", color="#d6604d", alpha=0.9)
    ax.set_ylabel("Demand Satisfaction (%)")
    ax.set_title("Demand Satisfaction Across Load Levels")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(55, 95)
    ax.grid(True, linestyle=":", alpha=0.5, axis="y")
    ax.legend(loc="lower left")

    # 3. Packet Delay (High Load)
    ax = axes[1, 0]
    delays = [sub_h.loc[m]["avg_packet_delay_ms_mean"] for m in methods]
    delay_stds = [sub_h.loc[m]["avg_packet_delay_ms_std"] for m in methods]
    ax.bar(range(len(methods)), delays, yerr=delay_stds, capsize=4, color=colors, alpha=0.9)
    ax.set_ylabel("Average Delay (ms)")
    ax.set_title("Average Packet Delay (High Load)")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(4500, 6200)
    ax.grid(True, linestyle=":", alpha=0.5, axis="y")

    # 4. URLLC Violation Rate (%)
    ax = axes[1, 1]
    viols_m = [sub_m.loc[m]["urllc_deadline_violation_pct_mean"] for m in methods]
    viols_h = [sub_h.loc[m]["urllc_deadline_violation_pct_mean"] for m in methods]
    ax.bar(x - w/2, viols_m, width=w, label="Moderate Load", color="#4393c3", alpha=0.9)
    ax.bar(x + w/2, viols_h, width=w, label="High Load", color="#d6604d", alpha=0.9)
    ax.set_ylabel("URLLC Violation Rate (%)")
    ax.set_title("URLLC Deadline Violation Rate (Target: 0%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(0, 25)
    ax.grid(True, linestyle=":", alpha=0.5, axis="y")
    ax.legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "fig4_overall_performance_comparison.png"))
    fig.savefig(os.path.join(outdir, "fig4_overall_performance_comparison.pdf"))
    plt.close(fig)
    print("Saved Figure 4.")


def plot_fig5_training_curves(outdir: str):
    """Figure 5: Training progression curves across 500 episodes."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8), dpi=300)

    seeds = [0, 1, 2]
    colors_seed = ["#1b9e77", "#d95f02", "#7570b3"]

    for s, col in zip(seeds, colors_seed):
        df_log = pd.read_csv(f"results/final/learning_curve_seed_{s}.csv")
        ep = df_log["episode"]
        ax1.plot(ep, df_log["moving_avg_reward"], label=f"Seed {s}", color=col, linewidth=1.8)
        ax2.plot(ep, df_log["training_loss"], label=f"Seed {s}", color=col, linewidth=1.5, alpha=0.85)

        # Validation curves (every 25 episodes)
        val_df = df_log[df_log["episode"] % 25 == 0]
        ax3.plot(val_df["episode"], val_df["val_demand_satisfaction_pct"], marker="o", label=f"Seed {s}", color=col, linewidth=1.5)
        ax4.plot(val_df["episode"], val_df["val_throughput_mbps"], marker="s", label=f"Seed {s}", color=col, linewidth=1.5)

    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward (Moving Avg 25)")
    ax1.set_title("Training Episode Reward Progression")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Smooth L1 Training Loss")
    ax2.set_title("DQN Bellman Training Loss")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Validation Demand Sat (%)")
    ax3.set_title("Validation Demand Satisfaction Convergence")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend()

    ax4.set_xlabel("Episode")
    ax4.set_ylabel("Validation Throughput (Mbps)")
    ax4.set_title("Validation Throughput Convergence")
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend()

    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "fig5_training_curves.png"))
    fig.savefig(os.path.join(outdir, "fig5_training_curves.pdf"))
    plt.close(fig)
    print("Saved Figure 5.")


def main():
    outdir = "results/final"
    os.makedirs(outdir, exist_ok=True)
    plot_fig1_traffic(outdir)
    plot_fig2_adaptation(outdir)
    plot_fig3_per_ue_cohort_ds(outdir)
    plot_fig4_overall_comparison(outdir)
    plot_fig5_training_curves(outdir)
    print("All publication-quality plots generated successfully.")


if __name__ == "__main__":
    main()

