# Experimental Setup & Simulation Environment

This document specifies the exact environment parameters, channel models, traffic generators, and scheduling mechanics.

---

## 1. Simulation Parameters

| Parameter | Value | Details |
| :--- | :---: | :--- |
| **Base Station (gNB)** | 1 | Single-cell downlink deployment |
| **Number of UEs** | 8 | 4 eMBB (UE1–UE4), 4 URLLC (UE5–UE8) |
| **Total Bandwidth** | 50 PRBs | 10 MHz channel (180 kHz PRB bandwidth) |
| **Simulation Timestep** | 250 ms | 1 Near-RT RIC scheduling period per step |
| **Episode Length** | 100 steps | 25.0 seconds of real-time cellular traffic |
| **CQI Range** | 1–15 | Quantized Channel Quality Indicator |
| **Spectral Efficiency Model** | Linear | $	ext{SE} = 0.15 + (	ext{CQI} - 1) 	imes 0.38$ bps/Hz |
| **Bits per PRB per Step** | Variable | $	ext{SE} 	imes 180	ext{ kHz} 	imes 0.25	ext{ s} = 	ext{SE} 	imes 45{,}000	ext{ bits}$ |

---

## 2. Channel & Fading Dynamics

Channel conditions follow an Autoregressive AR(1) Gauss-Markov random walk with quantised CQI:

$$	ext{CQI}_{i, t+1} = 	ext{clip}\left(	ext{round}\left(lpha \, 	ext{CQI}_{i, t} + (1-lpha) \, \mu_{	ext{CQI}} + \sigma \, \epsilon_{i, t}ight), 1, 15ight)$$

- Mean CQI: $\mu_{	ext{CQI}} = 8.0$
- Correlation parameter: $lpha = 0.85$
- Noise std: $\sigma = 1.5$
- Heterogeneous UE channel biases: eMBB UEs experience independent fading tracks.

---

## 3. Traffic Models

### 3.1 eMBB Traffic
- Base arrival model: Truncated Gaussian distribution: $\mathcal{N}(\mu, 0.35\mu)$ with minimum 0.
- Heterogeneous per-UE baseline multipliers: `[0.6, 0.9, 1.4, 2.1]`.
- Payload segmentation: Packets segmented into 12 KB transport blocks.

### 3.2 URLLC Traffic
- Poisson arrival process: $k \sim 	ext{Poisson}(\lambda)$ packets per step per UE.
- Payload size: 300 Bytes per packet.
- **Strict Drop Deadline:** Packets must be delivered within the current 250 ms timestep. Undelivered packets are dropped and registered as SLA deadline violations.

### 3.3 Rotating Hot-UE Scenario (`rotating_hot_ue`)
To evaluate policy responsiveness under non-stationary traffic, each 100-step episode is divided into four 25-step windows:
- **Hot UE Multiplier:** $5.0	imes$ baseline arrival rate.
- **Calm UE Multiplier:** $0.5	imes$ baseline arrival rate.
- **Permutation Order:** At episode `reset()`, a seeded random permutation of `{UE1, UE2, UE3, UE4}` is generated:
  - Window 1 (steps 0–24): Hot UE = `order[0]`
  - Window 2 (steps 25–49): Hot UE = `order[1]`
  - Window 3 (steps 50–74): Hot UE = `order[2]`
  - Window 4 (steps 75–99): Hot UE = `order[3]`

---

## 4. Intra-Slice MAC Scheduling & Opportunistic PRB Reclamation

1. **Intra-Slice Apportionment:**  
   When the macro-agent allocates $P$ PRBs to a slice with mode $m$:
   - Mode 0 (Proportional): Weights proportional to queue bytes.
   - Mode 1 (Equal): Equal weights across active UEs.
   - Mode 2 (Channel-Greedy): Weights proportional to $	ext{spectral\_efficiency}(	ext{CQI}_i)$, prioritizing high-yield channels.
2. **Per-UE Need Cap:**  
   A UE is never allocated more PRBs than needed to completely drain its queue:
   $$	ext{cap}_i = \left\lceil rac{	ext{queue\_bytes}_i 	imes 8}{	ext{prb\_bits}_i} ightceil$$
3. **Opportunistic Cross-Slice Reclamation:**  
   If URLLC queues are emptied using only 1–3 PRBs out of its 5-PRB allocation, the remaining 2–4 PRBs are automatically reclaimed and redistributed to eMBB UEs with backlog. No PRB is left idle when queue demand exists.
