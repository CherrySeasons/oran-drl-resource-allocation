# Limitations & Future Work

This document outlines the theoretical and practical boundaries of the current implementation, supported strictly by empirical evidence.

---

## 1. Simulation Limitations

1. **Synthetic Simulation vs. Real-World O-RAN:**  
   The environment is an O-RAN-inspired Python simulation. It does not interface with real O-RAN E2 nodes, the OSC Near-RT RIC platform, or full protocol stacks (e.g. srsRAN, OpenAirInterface, or ns-3).
2. **Channel Model Abstraction:**  
   Channel fading is modeled via quantized CQI (1–15) with AR(1) random walk and linear spectral efficiency mapping. It does not account for fast multipath fading, Doppler shifts, beamforming, or multi-antenna (MIMO) channel matrices.
3. **Single-Cell Assumption:**  
   The environment models a single base station with 8 UEs. Inter-cell interference, cell-edge handovers, and coordinated multi-point (CoMP) transmissions are not modeled.

---

## 2. Reinforcement Learning & Control Boundaries

1. **Action Space Granularity:**  
   The Near-RT RIC action space is restricted to 15 discrete macro-actions (5 PRB splits $	imes$ 3 intra-slice modes). The agent cannot allocate PRBs directly to individual UEs; that responsibility is delegated to the internal heuristic MAC scheduler.
2. **Absence of User-Level Tracking at Macro Level:**  
   The action audit proved that the DRL policy selects Action 11 statically across all rotating hot-UE windows. While effective, the agent acts as a static macro-partition optimizer rather than a real-time dynamic user tracker.
3. **Fixed Learning Rate in Non-Stationary Environments:**  
   Training for 500 episodes with a constant learning rate ($10^{-3}$) under ongoing traffic rotation eventually induces policy drift after episode 300–400. Peak validation checkpointing is mandatory to preserve peak performance.

---

## 3. Promising Directions for Future Research

1. **Hierarchical Reinforcement Learning (HRL):**  
   Implement a two-tier RL framework: a high-level agent at the Near-RT RIC selecting slice budgets on a 250 ms timescale, and a low-level agent at the O-DU MAC layer scheduling individual UEs on a 1 ms TTI timescale.
2. **Multi-Agent Reinforcement Learning (MARL):**  
   Model each network slice as an independent agent negotiating for PRBs through a cooperative game-theoretic or auction-based mechanism.
3. **Safe Reinforcement Learning for Hard URLLC Guarantees:**  
   Incorporate Control Barrier Functions (CBF) or Constrained Markov Decision Process (CMDP) algorithms (e.g. PPO-Lagrangian) to mathematically guarantee zero URLLC deadline violations under any traffic surge.
4. **Hardware-in-the-Loop Integration:**  
   Deploy the trained DQN policy as an xApp on the OpenAirInterface or srsRAN E2 agent communicating over the real O-RAN E2 interface.
