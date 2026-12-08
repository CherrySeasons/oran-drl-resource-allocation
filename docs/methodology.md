# Methodology & Reward Formulation

This document details the reward formulation, the FIFO cohort accounting mechanism, the Double DQN learning algorithm, and the statistical evaluation framework.

---

## 1. FIFO Cohort Accounting (`CohortTracker`)

In earlier versions (V1–V3), demand satisfaction was computed instantaneously on a per-step basis:

$$DS_{	ext{step}} = rac{1}{N} \sum_{i=1}^N \min\left(1.0, rac{	ext{bytes\_served}_{i, t}}{	ext{bytes\_arrived}_{i, t}}ight)$$

### The Stale Backlog Inflation Flaw:
When traffic is bursty, old backlog from step $t-10$ remains in the queue. In step $t$, if fresh arrivals are small, serving old backlog produces $	ext{bytes\_served}_{i, t} \gg 	ext{bytes\_arrived}_{i, t}$, causing $DS_{	ext{step}}$ to register $100\%$ satisfaction for step $t$, while the earlier arrivals that created the backlog were never credited!

### The V4 Solution:
The `CohortTracker` groups traffic arrivals into distinct 25-step FIFO cohorts. Bits delivered at step $t$ are decremented from the oldest unsatisfied arrival cohort for that UE:

$$DS_{	ext{cohort}, k, i} = rac{\sum_{t \in W_k} 	ext{served\_from\_cohort}_{k, i}(t)}{	ext{total\_arrivals\_in\_cohort}_{k, i}}$$

This guarantees:
1. Service is credited strictly to the traffic arrivals that generated it.
2. Demand satisfaction reflects true completion rate over the service window.

---

## 2. V4 DS4 Reward Formulation

The V4 reward function balances throughput, cohort satisfaction, and strict URLLC deadline enforcement:

$$r_t = 1.0 	imes \left(rac{	ext{bits\_delivered}_t}{5 	imes 10^6}ight) + w_{	ext{DS}} 	imes DS_{	ext{cohort}, t} - 1.0 	imes n_{	ext{URLLC\_misses}, t}$$

In our final configuration (**DS4**), $w_{	ext{DS}} = 4.0$:
- **Throughput Term ($1.0 	imes 	ext{bits} / 5	ext{MB}$):** Rewards high spectral efficiency.
- **Cohort Demand Satisfaction Term ($4.0 	imes DS_{	ext{cohort}}$):** Strongly penalizes queue starvation and ensures proportional fairness across all 8 UEs.
- **URLLC Penalty Term ($-1.0 	imes 	ext{misses}$):** Imposes a heavy negative penalty whenever a URLLC packet misses its 250 ms deadline.

---

## 3. Double DQN Learning Equations

To prevent maximization bias in Q-learning, the greedy action selection is decoupled from the target Q-value evaluation:

$$y_t = r_t + \gamma \, Q\left(s_{t+1}, rg\max_{a'} Q(s_{t+1}, a'; 	heta_t); 	heta_t^-ight)$$

where:
- $	heta_t$: Current online network weights.
- $	heta_t^-$: Target network weights (synchronized every 500 steps).

The loss is minimized using Huber loss (Smooth L1):

$$\mathcal{L}(	heta) = rac{1}{|B|} \sum_{(s, a, r, s') \in B} 	ext{SmoothL1}\left(y - Q(s, a; 	heta)ight)$$

---

## 4. Statistical Evaluation Protocol

All models are evaluated under strict experimental controls:
- **Development Seeds:** 2000–2011 ($N=12$)
- **Held-Out Test Seeds:** 3000–3011 ($N=12$)
- **Load Conditions:** Moderate ($1.0$) and High ($1.5$) evaluated separately.
- **Paired Hypothesis Testing:** Per-seed differences:
  $$\Delta = 	ext{Metric}_{	ext{DQN}} - 	ext{Metric}_{	ext{Baseline}}$$
  Sample mean $ar{\Delta}$, sample standard deviation $s_\Delta$, 95% Student's $t$ confidence interval, and two-tailed $p$-value from one-sample $t$-test ($H_0: \mu_\Delta = 0$).
