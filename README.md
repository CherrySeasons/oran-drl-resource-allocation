# Deep Reinforcement Learning-Based Radio Resource Allocation in O-RAN

A Double Deep Q-Network (Double DQN) approach to inter-slice radio resource allocation in an O-RAN-inspired simulation environment.

## Overview

This project investigates how Deep Reinforcement Learning can support radio resource allocation between enhanced Mobile Broadband (eMBB) and Ultra-Reliable Low-Latency Communication (URLLC) traffic in a 5G-style O-RAN architecture.

A Double DQN agent operates at the Near-Real-Time RAN Intelligent Controller (Near-RT RIC) level. It selects a macro-level Physical Resource Block (PRB) partition and an eMBB scheduling policy. An internal MAC scheduler at the O-DU level handles per-UE allocation, channel-aware scheduling, and opportunistic PRB reclamation.

The final implementation uses FIFO cohort-aware demand satisfaction accounting to avoid incorrectly crediting service to newly arrived traffic when it actually serves older queued traffic.

**Important:** This is a reproducible Python simulation inspired by O-RAN functional architecture. It is not a deployment on a physical O-RAN testbed or a real Near-RT RIC platform.

## Research Objectives

- Investigate DRL-based inter-slice PRB allocation under changing traffic conditions.
- Model eMBB and URLLC traffic with different service requirements.
- Develop FIFO cohort-aware demand satisfaction accounting.
- Train and evaluate Double DQN agents under non-stationary traffic.
- Compare learned policies against fixed PRB allocation baselines.
- Audit the learned action policy and examine the division of responsibilities between the Near-RT RIC and O-DU scheduler.

## System Architecture

The simulation follows a hierarchical O-RAN-inspired functional split:

| Component | Responsibility |
|---|---|
| Non-RT RIC | Policy guidance and model training context |
| Near-RT RIC | Double DQN agent selecting macro-level PRB allocation and scheduling mode |
| O-DU MAC scheduler | Per-UE PRB apportionment, channel-aware scheduling, and cross-slice reclamation |
| UEs | Four eMBB and four URLLC users |

### Simulation Configuration

| Parameter | Configuration |
|---|---|
| Base stations | 1 |
| User equipments | 8 (4 eMBB + 4 URLLC) |
| Total radio resources | 50 PRBs |
| Simulation timestep | 250 ms |
| Episode length | 100 steps |
| Channel quality | Quantized CQI, 1–15 |
| Channel dynamics | AR(1) Gauss-Markov model |
| Main traffic scenario | `rotating_hot_ue` |
| Hot UE multiplier | 5.0× |
| Calm UE multiplier | 0.5× |
| Hot-UE rotation | Four windows of 25 steps |

The rotating hot-UE scenario changes which eMBB user experiences elevated traffic demand across successive windows.

## Double DQN Agent

The agent uses a feed-forward neural network with the following architecture:

| Component | Configuration |
|---|---|
| Algorithm | Double Deep Q-Network |
| State dimension | 36 |
| Hidden layers | 128 → 128 |
| Output dimension | 15 actions |
| Activation | ReLU |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Smooth L1 (Huber) |
| Discount factor | 0.99 |
| Replay buffer capacity | 50,000 |
| Batch size | 64 |
| Target network synchronization | Every 500 steps |
| Training duration | 500 episodes |
| Exploration | Linear epsilon decay from 1.0 to 0.05 over 90 episodes |

### Action Space

The 15 discrete macro-actions are formed by combining five eMBB/URLLC PRB partitions with three eMBB intra-slice scheduling modes.

The five partitions are:

- 10 / 40 PRBs
- 25 / 25 PRBs
- 40 / 10 PRBs
- 45 / 5 PRBs
- 50 / 0 PRBs

The three eMBB scheduling modes are:

1. Proportional-to-queue
2. Equal sharing
3. Channel-greedy

URLLC uses equal sharing. Action 11 corresponds to a 45/5 eMBB/URLLC split with channel-greedy eMBB scheduling.

## Cohort-Aware Reward Formulation

The final reward combines throughput, FIFO cohort demand satisfaction, and URLLC deadline violations:

\[
r_t =
\frac{\text{bits delivered}_t}{5 \times 10^6}
+ 4.0 \, DS_{\text{cohort},t}
- n_{\text{URLLC misses},t}
\]

The demand satisfaction component uses FIFO cohort accounting.

Traffic arrivals are grouped into 25-step cohorts. Delivered traffic is credited to the oldest unsatisfied cohort for the corresponding UE. This prevents service of older backlog from artificially inflating demand satisfaction for newly arrived traffic.

The final configuration uses a demand satisfaction weight of 4.0 (DS4).

## Experimental Results

The final Seed 0 model was evaluated on 12 held-out test seeds (3000–3011), with moderate and high traffic loads evaluated separately.

### Final Seed 0 Model

| Metric | Moderate load | High load |
|---|---:|---:|
| Throughput | 23.37 Mbps | 25.71 Mbps |
| Overall demand satisfaction | 85.46% | 74.20% |
| Hot-cohort demand satisfaction | 68.88% | 44.26% |
| Calm-cohort demand satisfaction | 77.38% | 62.42% |
| URLLC violations | 0.000% | 0.000% |
| Most frequent action | Action 11 (96.4%) | Action 11 (99.8%) |

Values are reported as mean performance across the 12 held-out test seeds. See `docs/results_summary.md` for standard deviations and detailed comparisons.

### Baseline Comparison

The learned policy was compared against fixed allocation strategies under matched test seeds.

| Strategy | Moderate-load DS | High-load DS |
|---|---:|---:|
| Double DQN (Seed 0) | 85.46% | 74.20% |
| Fixed Action 11 (45/5, channel-greedy) | 85.50% | 74.21% |
| Fixed Action 8 (40/10, channel-greedy) | 84.70% | 73.85% |
| Fixed Action 10 (45/5, equal) | 83.36% | 72.27% |
| Equal 25:25 (Action 4) | 81.42% | 71.51% |

Paired statistical testing on the 12 held-out test seeds found that the final DQN policy was statistically indistinguishable from Fixed Action 11 at both load conditions. It significantly outperformed the other listed baselines in demand satisfaction.

### Policy Audit and Architectural Insight

The final policy predominantly selects Action 11 rather than dynamically switching macro-actions in response to individual hot-UE changes.

This reveals an important distinction:

- The Near-RT RIC agent learns a strong macro-level slice partition.
- The O-DU MAC scheduler provides user-level responsiveness through channel-aware intra-slice allocation and opportunistic PRB reclamation.

The results therefore do not establish that the DQN dynamically tracks individual hot UEs at the macro-action level.

## Repository Structure

```text
oran-drl-resource-allocation/
│
├── config/
│   └── final_config/
│       ├── config_seed_0.json
│       ├── config_seed_1.json
│       └── config_seed_2.json
│
├── docs/
│   ├── architecture.md
│   ├── experimental_setup.md
│   ├── limitations_and_future_work.md
│   ├── methodology.md
│   ├── project_overview.md
│   └── results_summary.md
│
├── models/
│   ├── double_dqn_150ep_baseline.pt
│   ├── double_dqn_500ep_seed0_final.pt
│   ├── double_dqn_500ep_seed1_best_val.pt
│   └── double_dqn_500ep_seed2_best_val.pt
│
├── results/
│   └── final/
│       ├── action11_validation/
│       ├── evaluation CSV files
│       ├── training logs
│       ├── configuration files
│       ├── figures and plots
│       └── final_report.md
│
├── src/
│   ├── __init__.py
│   ├── cohort_accounting.py
│   ├── dqn_agent.py
│   ├── evaluate_500ep.py
│   ├── oran_env_cohort.py
│   ├── oran_env_dynamic.py
│   ├── plot_final_figures.py
│   ├── plot_per_ue_prb_allocation.py
│   ├── train_500ep.py
│   └── validate_action11.py
│
├── tests/
│   ├── test_cohort_accounting.py
│   ├── test_cohort_reward.py
│   └── test_oran_env_dynamic.py
│
├── .gitignore
└── requirements.txt
```

## Installation

### Requirements

- Python 3.10 or newer
- PyTorch
- NumPy
- Pandas
- Matplotlib
- SciPy
- Pytest

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Run Tests

From the repository root:

```bash
python -m pytest -v
```

The test suite covers cohort accounting, reward computation, action encoding, traffic scenarios, deterministic behavior, and resource allocation.

## Running the Project

Run commands from the repository root.

### 1. Train a Double DQN Agent

Example: train a new 500-episode Seed 0 model.

```bash
python -m src.train_500ep --episodes 500 --seed 0 --ds-weight 4.0 --out-model models/double_dqn_500ep_seed0_retrained.pt --out-log results/final/learning_curve_seed_0_retrained.csv --out-config results/final/config_seed_0_retrained.json
```

This example writes to new output paths so that the retained final checkpoint and experimental artifacts are not overwritten.

The training script also supports configuration of the learning rate, discount factor, replay buffer, batch size, exploration schedule, and target network synchronization.

### 2. Evaluate Saved Models

```bash
python -m src.evaluate_500ep
```

This evaluates the configured saved models on development and held-out test seeds and generates evaluation CSV files under `results/final/`.

### 3. Validate the Fixed Action 11 Policy

```bash
python -m src.validate_action11
```

This runs the fixed Action 11 evaluation, paired comparisons, action-policy audit, and validation summary generation.

### 4. Generate Figures

```bash
python -m src.plot_final_figures
```

Generate per-UE eMBB PRB allocation analysis:

```bash
python -m src.plot_per_ue_prb_allocation
```

**Note:** The evaluation, validation, and plotting scripts execute their workflows when invoked. They do not use `--help` as a command-line help option.

## Documentation

Further technical details are available in the `docs/` directory:

- `architecture.md` — O-RAN functional split, state representation, and action space.
- `experimental_setup.md` — Simulation parameters, channel dynamics, traffic models, and MAC scheduling.
- `methodology.md` — Cohort accounting, reward formulation, Double DQN, and statistical evaluation.
- `results_summary.md` — Held-out test results and paired baseline comparisons.
- `limitations_and_future_work.md` — Current limitations and research directions.
- `project_overview.md` — Research problem, objectives, and contributions.

## Limitations and Future Work

The current work is based on a single-cell, O-RAN-inspired simulation with eight UEs and a discrete macro-action space.

It does not include a real O-RAN E2 interface, multi-cell interference, handovers, or detailed MIMO channel modeling.

Potential extensions include:

- Hierarchical reinforcement learning for joint Near-RT RIC and O-DU scheduling.
- Multi-agent reinforcement learning for cooperative slice resource allocation.
- Constrained or safe reinforcement learning for stronger URLLC guarantees.
- Hardware-in-the-loop integration with an O-RAN-compatible testbed.

## Reproducibility

The repository retains the final model checkpoints, configuration files, training logs, evaluation outputs, validation artifacts, and figures used for the reported experiments.

The final reported results should be interpreted together with the evaluation protocol and limitations documented in `docs/`.

---

**Project:** Deep Reinforcement Learning-Based Dynamic Radio Resource Allocation in O-RAN  
**Institution:** Indian Institute of Technology Kharagpur  
**Project Type:** Bachelor of Technology Project
