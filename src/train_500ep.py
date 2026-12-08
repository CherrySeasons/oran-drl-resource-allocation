"""Train Double-DQN agent for 500 episodes on V4 cohort-reward environment (DS weight = 4.0).

Strict experimental controls matching V4:
- Architecture: 36 -> 128 -> 128 -> 15 MLP
- Double DQN, gamma=0.99, lr=1e-3, target_sync=500, replay=50000, batch=64
- Epsilon: 1.0 -> 0.05 linear over 90 episodes, then 0.05
- Scenario: rotating_hot_ue (hot_mult=5.0, calm_mult=0.5, window=25)
- Load mixture: 50% moderate, 50% high
- Logs training loss, episode reward, moving average reward, epsilon,
  and periodic validation metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from src.oran_env_cohort import CohortAwareOranEnv
from src.oran_env_dynamic import NUM_ACTIONS
from src.dqn_agent import DQNAgent


def evaluate_validation(agent: DQNAgent, val_seeds: list[int] = [2000, 2001, 2002, 2003],
                        loads: list[str] = ["moderate", "high"], ds_weight: float = 4.0) -> dict:
    """Quick validation probe on development seeds to monitor policy convergence without using test seeds."""
    rewards = []
    tputs = []
    dss = []
    for load in loads:
        for seed in val_seeds:
            env = CohortAwareOranEnv(load, seed=seed, scenario_family="rotating_hot_ue", ds_weight=ds_weight)
            state = env.reset(seed=seed)
            done = False
            ep_reward = 0.0
            while not done:
                action = agent.act(state, epsilon=0.0, greedy=True)
                state, reward, done, _ = env.step(action)
                ep_reward += reward
            m = env.episode_metrics()
            rewards.append(ep_reward)
            tputs.append(m["aggregate_throughput_mbps"])
            dss.append(m["mean_demand_satisfaction_pct"])
    return {
        "val_reward": float(np.mean(rewards)),
        "val_throughput_mbps": float(np.mean(tputs)),
        "val_demand_satisfaction_pct": float(np.mean(dss))
    }


def train_run(args):
    os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_log), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_config), exist_ok=True)

    best_model_path = args.out_model.replace(".pt", "_best_val.pt")

    cfg = {
        "seed": args.seed,
        "episodes": args.episodes,
        "family": "rotating_hot_ue",
        "hot_mult": 5.0,
        "calm_mult": 0.5,
        "hot_window": 25,
        "load_mix": "50% moderate / 50% high",
        "env_seed_formula": f"10000 + {args.seed}*10000 + episode",
        "ds_weight": args.ds_weight,
        "reward": f"bits/5e6 + {args.ds_weight}*DS_cohort(FIFO cohort-aware) - #URLLC misses",
        "algorithm": "Double DQN",
        "state_dim": 36,
        "action_dim": NUM_ACTIONS,
        "architecture": "36 -> 128 -> 128 -> 15 MLP",
        "gamma": args.gamma,
        "lr": args.lr,
        "clip": 10.0,
        "replay": args.buffer_capacity,
        "batch_size": args.batch_size,
        "target_sync": args.target_sync,
        "eps_start": args.eps_start,
        "eps_end": args.eps_end,
        "decay_episodes": args.decay_episodes,
        "eps_schedule": f"{args.eps_start} -> {args.eps_end} linear over {args.decay_episodes} episodes"
    }
    with open(args.out_config, "w") as f:
        json.dump(cfg, f, indent=2)

    rng = np.random.default_rng(args.seed)
    probe = CohortAwareOranEnv("moderate", seed=0, scenario_family="rotating_hot_ue", ds_weight=args.ds_weight)
    agent = DQNAgent(probe.state_dim, NUM_ACTIONS, seed=args.seed, lr=args.lr, gamma=args.gamma,
                     batch_size=args.batch_size, buffer_capacity=args.buffer_capacity,
                     target_sync=args.target_sync, double_dqn=True)

    log_rows = []
    t0 = time.time()
    best_val_score = -float("inf")
    recent_rewards = []

    last_val_reward = 0.0
    last_val_tput = 0.0
    last_val_ds = 0.0

    print(f"=== Starting 500-episode training run (Seed {args.seed}, DS weight {args.ds_weight}) ===", flush=True)

    for ep in range(args.episodes):
        load = "moderate" if rng.random() < 0.5 else "high"
        env_seed = 10_000 + args.seed * 10_000 + ep
        env = CohortAwareOranEnv(load, seed=env_seed, scenario_family="rotating_hot_ue", ds_weight=args.ds_weight)
        state = env.reset(seed=env_seed)

        if ep < args.decay_episodes:
            epsilon = args.eps_start - (args.eps_start - args.eps_end) * (ep / float(args.decay_episodes))
        else:
            epsilon = args.eps_end

        ep_reward = 0.0
        ep_bits = 0
        n_miss = 0
        ep_ds = []
        ep_losses = []

        for _ in range(100):
            action = agent.act(state, epsilon)
            next_state, reward, done, info = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.update()
            if loss is not None:
                ep_losses.append(loss)
            state = next_state
            ep_reward += reward
            ep_bits += info.bits_delivered
            n_miss += info.urllc_missed
            ep_ds.append(info.ds_step)

        recent_rewards.append(ep_reward)
        if len(recent_rewards) > 25:
            recent_rewards.pop(0)
        mov_avg_r = float(np.mean(recent_rewards))
        mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        # Periodic validation evaluation (every val_interval episodes)
        if (ep + 1) % args.val_interval == 0 or ep == 0:
            val_metrics = evaluate_validation(agent, ds_weight=args.ds_weight)
            last_val_reward = val_metrics["val_reward"]
            last_val_tput = val_metrics["val_throughput_mbps"]
            last_val_ds = val_metrics["val_demand_satisfaction_pct"]

            # Save best validation model
            if last_val_ds > best_val_score:
                best_val_score = last_val_ds
                agent.save(best_model_path)

        log_rows.append({
            "episode": ep + 1,
            "load": load,
            "family": "rotating_hot_ue",
            "epsilon": round(epsilon, 4),
            "episode_reward": round(ep_reward, 4),
            "moving_avg_reward": round(mov_avg_r, 4),
            "training_loss": round(mean_loss, 6),
            "bits_delivered": int(ep_bits),
            "urllc_missed": n_miss,
            "mean_ds_step_pct": round(float(np.mean(ep_ds)) * 100, 2),
            "val_reward": round(last_val_reward, 4),
            "val_throughput_mbps": round(last_val_tput, 3),
            "val_demand_satisfaction_pct": round(last_val_ds, 2)
        })

        if (ep + 1) % 25 == 0 or ep == 0:
            print(f"ep {ep+1:4d}/{args.episodes} {load:8s} eps={epsilon:.3f} "
                  f"avgR(25)={mov_avg_r:.2f} loss={mean_loss:.4f} "
                  f"miss={n_miss} ds={np.mean(ep_ds)*100:.1f}% "
                  f"valDS={last_val_ds:.1f}% valTput={last_val_tput:.2f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    agent.save(args.out_model)
    with open(args.out_log, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)

    print(f"Run completed in {time.time()-t0:.1f}s.")
    print(f"Saved final model -> {args.out_model}")
    print(f"Saved best val model -> {best_model_path}")
    print(f"Saved training log -> {args.out_log}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ds-weight", type=float, default=4.0)
    p.add_argument("--out-model", default="models/double_dqn_500ep_seed0_retrained.pt")
    p.add_argument("--out-log", default="results/final/learning_curve_seed_0.csv")
    p.add_argument("--out-config", default="results/final/config_seed_0.json")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--decay-episodes", type=int, default=90)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-capacity", type=int, default=50000)
    p.add_argument("--target-sync", type=int, default=500)
    p.add_argument("--val-interval", type=int, default=25)
    args = p.parse_args()

    train_run(args)


if __name__ == "__main__":
    main()

