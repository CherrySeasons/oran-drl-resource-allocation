# Project Overview

**Title:** Deep Reinforcement Learning-Based Dynamic Radio Resource Allocation in O-RAN  
**Author:** BTP Research Project  
**Repository:** `BTP_FINAL`

---

## 1. Problem Statement

Open Radio Access Networks (O-RAN) disaggregate cellular base stations into modular software-defined components: the Non-Real-Time Radio Intelligent Controller (Non-RT RIC), the Near-Real-Time RIC (Near-RT RIC), the Open Distributed Unit (O-DU), and the Open Centralized Unit (O-CU). 

In 5G and beyond networks, diverse service categories must share the same physical radio spectrum:
1. **enhanced Mobile Broadband (eMBB):** Characterized by high throughput demand, large payloads, and moderate latency tolerance.
2. **Ultra-Reliable Low-Latency Communication (URLLC):** Characterized by strict packet delivery deadlines (e.g. 250 ms in our discrete simulation), low latency requirements, and severe SLA violation penalties, though with smaller payload volumes.

The primary research question investigated is:
> *Can a Deep Q-Network (DQN) agent operating at the Near-RT RIC dynamically allocate Physical Resource Blocks (PRBs) between network slices to maximize throughput and demand satisfaction while strictly protecting URLLC latency constraints under non-stationary traffic?*

---

## 2. Motivation

Static resource partitioning between slices leads to spectral inefficiency:
- Reserving too many PRBs for URLLC wastes valuable capacity when URLLC traffic is low, starving throughput-hungry eMBB applications.
- Reserving too many PRBs for eMBB leads to catastrophic queue build-up and deadline violations for mission-critical URLLC traffic during sudden packet bursts.

While heuristic baselines (e.g., fixed partitions or equal sharing) fail to adapt to asymmetric, dynamic traffic surges, Deep Reinforcement Learning (DRL) provides a principled framework for discovering optimal resource sharing policies through interaction.

---

## 3. Core Objectives

1. Develop an O-RAN-inspired Python simulation modeling quantized channel quality dynamics (CQI 1–15), dual-slice queuing, URLLC packet deadline enforcement, and dynamic inter-slice/intra-slice PRB allocation.
2. Formulate a **Cohort-Aware Demand Satisfaction Reward (V4 DS4)** that attributes delivered bits strictly to the traffic cohort in which they arrived, eliminating temporal credit misassignment.
3. Train Double DQN agents over 500 episodes under non-stationary traffic conditions (`rotating_hot_ue`) across multiple independent seeds.
4. Statistically benchmark the converged policy against conventional baselines (Fixed Action 11, Fixed Action 8, Equal 25:25) on held-out test seeds.
5. Perform an action-policy audit and intra-slice allocation analysis to determine whether the DQN learns dynamic user-level adaptation or macro-slice partitioning.
6. Evaluate experience-replay sampling modifications (V5 recent-inclusive replay ablation) to investigate learning responsiveness under non-stationary traffic.

---

## 4. Key Contributions

- **FIFO Traffic Cohort Accounting:** Proved that traditional step-based demand satisfaction rewards inflate apparent performance by crediting stale backlog against new arrivals. Implemented `CohortTracker` to measure true arrival-cohort demand satisfaction.
- **Macro-Partition Convergence:** Demonstrated that under 500 episodes of Double DQN training, the Seed 0 agent converges predominantly to **Action 11** (45 eMBB PRBs / 5 URLLC PRBs with channel-greedy intra-slice scheduling). It achieves 85.46% demand satisfaction at moderate load and 74.20% at high load, with 0.000% URLLC violations. Its performance is statistically indistinguishable from the Fixed Action 11 baseline on the held-out test set.
- **Architectural Dissection of O-RAN Functional Slicing:** Disproved the assumption that the DRL macro-agent actively tracks individual user surges. Proved that user-level responsiveness is executed by the lower-layer O-DU MAC scheduler operating within the macro headroom established by the Near-RT RIC.
- **Empirical Replay Sampling Ablation (V5):** Conducted a controlled study on recency bias in experience replay, showing that deterministically forcing the latest transition into minibatches induces temporal autocorrelation and policy drift without conferring adaptive benefits.
