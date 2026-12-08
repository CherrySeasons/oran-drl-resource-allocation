# System Architecture & O-RAN Functional Split

This document describes the architectural framework, state representation, discrete action space, and functional hierarchy between the Near-RT RIC and O-DU.

---

## 1. O-RAN Hierarchical Functional Split

In the O-RAN Alliance specification, intelligent control operates at distinct timescales:

```
+-------------------------------------------------------------+
|                     Non-RT RIC (> 1 s)                      |
|          Policy guidance, model training, ML management     |
+-------------------------------------------------------------+
                              | A1 Interface
+-------------------------------------------------------------+
|                 Near-RT RIC (10 ms - 1 s)                   |
|       * DQN Agent deployed as an xApp (250 ms timestep)     |
|       * Macro PRB slice allocation: 45 eMBB / 5 URLLC       |
|       * Selects intra-slice scheduling policy (mode)        |
+-------------------------------------------------------------+
                              | E2 Interface
+-------------------------------------------------------------+
|                   O-DU / MAC Layer (< 10 ms)                |
|       * Sub-frame resource block assignment                 |
|       * Fast channel-greedy scheduling (weights by CQI)     |
|       * Opportunistic PRB reclamation & fluid queue service |
+-------------------------------------------------------------+
                              | Front-haul
+-------------------------------------------------------------+
|                 O-RU (Physical Antennas / UEs)              |
|        8 UEs: 4 eMBB (high throughput), 4 URLLC (low lat)   |
+-------------------------------------------------------------+
```

### The Division of Labor:
1. **Near-RT RIC (Macro-Agent):** Operating at 250 ms timesteps, the DQN agent monitors aggregate slice states and sets the inter-slice PRB budget and scheduling policy.
2. **O-DU MAC Scheduler (Micro-Scheduler):** Operating at TTI level, the MAC scheduler takes the PRBs granted to the slice and apportions them to individual UEs based on instantaneous queue sizes and channel quality, reclaiming idle PRBs across slices.

---

## 2. Deep Q-Network Architecture

The agent uses a **Double Deep Q-Network (Double DQN)** to mitigate value overestimation bias:

- **Input Dimension:** 36 features (normalized continuous state)
- **Hidden Layer 1:** 128 units, Linear + ReLU
- **Hidden Layer 2:** 128 units, Linear + ReLU
- **Output Dimension:** 15 units (Q-values for each discrete macro-action)
- **Optimizer:** Adam ($lpha = 10^{-3}$)
- **Loss Function:** Smooth L1 Loss (Huber loss)
- **Target Network Synchronization:** Hard parameter update every 500 steps ($	au = 500$)
- **Discount Factor ($\gamma$):** 0.99

---

## 3. State Representation (36 Dimensions)

The 36-dimensional observation vector $s_t$ captures all observable cell metrics:

| Indices | Dimension | Description | Normalization |
| :---: | :---: | :--- | :--- |
| $0$–$7$ | 8 | Channel Quality Indicator (CQI) per UE ($u=1..8$) | $	ext{CQI} / 15.0$ |
| $8$–$15$ | 8 | Queue backlog in bytes per UE ($u=1..8$) | $\min(1.0, 	ext{bytes} / 10^6)$ |
| $16$–$23$ | 8 | Head-of-Line (HoL) packet delay per UE ($u=1..8$) | $\min(1.0, 	ext{delay\_ms} / 250.0)$ |
| $24$–$31$ | 8 | PRB allocation from previous timestep ($u=1..8$) | $	ext{PRBs} / 50.0$ |
| $32$ | 1 | eMBB aggregate queue backlog | $\min(1.0, 	ext{total\_bytes} / 2	imes 10^6)$ |
| $33$ | 1 | URLLC aggregate queue backlog | $\min(1.0, 	ext{total\_bytes} / 10^5)$ |
| $34$ | 1 | Normalized simulation step | $t / 100.0$ |
| $35$ | 1 | Traffic load indicator | $1.0$ (High) or $0.0$ (Moderate) |

---

## 4. Compact 15-Action Discrete Space

The macro-action space defines 5 slice PRB partitions $	imes$ 3 eMBB intra-slice modes (URLLC mode is fixed to equal sharing):

$$	ext{Action} = 	ext{split\_index} 	imes 3 + 	ext{embb\_mode}$$

| Action Index | eMBB PRBs | URLLC PRBs | eMBB Intra-Slice Mode | URLLC Mode | Description |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | 10 | 40 | Proportional-to-Queue (0) | Equal (1) | Extreme URLLC protection |
| **1** | 10 | 40 | Equal (1) | Equal (1) | Extreme URLLC protection |
| **2** | 10 | 40 | Channel-Greedy (2) | Equal (1) | Extreme URLLC protection |
| **3** | 25 | 25 | Proportional-to-Queue (0) | Equal (1) | Equal 25:25 slice split |
| **4** | 25 | 25 | Equal (1) | Equal (1) | **Equal 25:25 Baseline** |
| **5** | 25 | 25 | Channel-Greedy (2) | Equal (1) | Equal 25:25 greedy |
| **6** | 40 | 10 | Proportional-to-Queue (0) | Equal (1) | 40/10 split |
| **7** | 40 | 10 | Equal (1) | Equal (1) | Fixed Action 7 Baseline |
| **8** | 40 | 10 | Channel-Greedy (2) | Equal (1) | **Fixed Action 8 Baseline** |
| **9** | 45 | 5 | Proportional-to-Queue (0) | Equal (1) | 45/5 proportional |
| **10** | 45 | 5 | Equal (1) | Equal (1) | Fixed Action 10 Baseline |
| **11** | 45 | 5 | Channel-Greedy (2) | Equal (1) | **Converged Final Action (DQN)** |
| **12** | 50 | 0 | Proportional-to-Queue (0) | Equal (1) | All-eMBB (violates URLLC) |
| **13** | 50 | 0 | Equal (1) | Equal (1) | All-eMBB (violates URLLC) |
| **14** | 50 | 0 | Channel-Greedy (2) | Equal (1) | All-eMBB (violates URLLC) |
