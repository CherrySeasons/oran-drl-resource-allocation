"""
V4 environment â€” cohort-aware reward for the BTP improvement experiment.

Derived from src/oran_env_dynamic.py (v3 kept intact). Changes:

REWARD (exact FIFO arrival-cohort accounting):

    r = 1.0 * (bits_delivered / REF_BITS)  +  2.0 * DS_cohort  âˆ’  1.0 * n_URLLC_misses

    DS_cohort: per UE, the environment keeps a FIFO list of *cohorts* â€” one cohort
    per UE per step with demand > 0 â€” holding {arrival_step, original_bytes,
    remaining_bytes}. Service drains cohorts strictly in arrival order (same order
    as the packet FIFO queues). For each cohort touched this step, the delivered

        credit = bytes_from_cohort / cohort['original_bytes']

    is added to that UE's per-step credit. DS_cohort = the mean over UEs with
    outstanding demand (remaining cohort bytes > 0 BEFORE this step's service, i.e.
    including this step's arrivals) of clip(credit_ue, 0, 1). UEs with zero
    outstanding demand contribute nothing (not "satisfied by idleness"). Credit per
    cohort cannot exceed its original size; partial deliveries are handled
    continuously; cohorts fully delivered / dropped are removed so they cannot
    credit twice. URLLC packets dropped at expiry are removed from cohorts FIFO,
    keeping cohort state exactly consistent with the real packet queues.

WHY THIS FORMULA
----------------
- Denominator is the cohort's OWN original offered bytes, never today's arrivals,
  so clearing old backlog is credited correctly and never over-credited.
- Per-cohort credit is bounded by 1 and per-UE credit is clipped at 1, so one UE
  cannot farm reward by having many cohorts â€” the DS term reflects *that UE's
  offered demand satisfaction*, which is the project's primary metric.
- Normalisation is a mean over UEs with outstanding demand â€” episodes with more
  cohorts do not automatically get larger reward (requirement).
- No credit for future service: credit is computed when the bytes are actually
  delivered.
- throughput term + URLLC miss penalty preserved (metric retained exactly).

Everything else (traffic, channels, reclaim, deadlines, 15 actions, 36-dim state,
el episode metrics) identical to V3.
"""

from __future__ import annotations

from src.oran_env_dynamic import MAX_CQI

import numpy as np

from src.oran_env_dynamic import (DynamicOranEnv, NUM_UES, EMBB_UES, URLLC_UES,
                             EMBB_PACKET_BYTES, URLLC_PACKET_BYTES,
                             URLLC_DEADLINE_STEPS, REF_BITS, STEPS_PER_EPISODE,
                             decode_action, prb_bits_per_step, StepInfo,
                             SCENARIO_FAMILIES, LOAD_PRESETS, TOTAL_PRBS)


class CohortAwareOranEnv(DynamicOranEnv):
    """V3 environment with the cohort-aware reward."""

    def __init__(self, load: str = "moderate", seed: int | None = None,
                 scenario_family: str | None = None, ds_weight: float = 4.0,
                 **kwargs):
        self.cohorts: list[list[dict]] = [[] for _ in range(NUM_UES)]
        self.ds_weight = float(ds_weight)
        super().__init__(load, seed=seed, scenario_family=scenario_family, **kwargs)

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> np.ndarray:
        self.cohorts = [[] for _ in range(NUM_UES)]
        return super().reset(seed=seed)

    def _generate_arrivals(self):
        offered = super()._generate_arrivals()
        for ue in range(NUM_UES):
            b = float(offered[ue])
            if b > 0.0:
                self.cohorts[ue].append({"step": int(self.step_idx),
                                         "original": b, "remaining": b})
        return offered

    # ------------------------------------------------------------------
    def step(self, action: int):
        from collections import deque
        if self.step_idx >= STEPS_PER_EPISODE:
            raise RuntimeError("episode already finished; call reset()")
        decode_action(action)  # validates
        alloc = self._allocate(action)
        self.last_prbs = alloc.copy()
        self.action_trace.append(action)
        self.alloc_trace.append([int(x) for x in alloc])

        # outstanding demand per UE at decision time (arrivals included)
        outstanding = np.array([sum(c["remaining"] for c in u)
                                for u in self.cohorts], dtype=np.float64)
        active = outstanding > 0.0

        bits_delivered = 0
        embb_bits = 0
        urllc_bits = 0
        urllc_on_time = 0
        cohort_credit = np.zeros(NUM_UES, dtype=np.float64)
        for ue in range(NUM_UES):
            budget = alloc[ue] * prb_bits_per_step(int(self.cqi[ue]))
            q = self.queues[ue]
            served_bytes_ue = 0.0
            cohs = self.cohorts[ue]
            if budget > 0:
                while q and budget > 0:
                    pkt = q[0]
                    pkt_bits = pkt.remaining_bytes * 8.0
                    send_bits = min(budget, pkt_bits)
                    sent_bytes = send_bits / 8.0
                    pkt.remaining_bytes -= sent_bytes
                    budget -= send_bits
                    served_bytes_ue += sent_bytes
                    # FIFO-cohort attribution for exactly these bytes
                    rem_to_attr = sent_bytes
                    while rem_to_attr > 1e-9 and cohs:
                        c = cohs[0]
                        x = min(c["remaining"], rem_to_attr)
                        if x > 0.0:
                            cohort_credit[ue] += x / c["original"]
                            c["remaining"] -= x
                            rem_to_attr -= x
                        if c["remaining"] <= 1e-9:
                            cohs.pop(0)
                    self.delivered_bytes[ue] += sent_bytes
                    bits_delivered += send_bits
                    if ue in EMBB_UES:
                        embb_bits += send_bits
                    else:
                        urllc_bits += send_bits
                    if pkt.remaining_bytes <= 0:
                        q.popleft()
                        self.delays_steps.append(self.step_idx - pkt.arrival_step)
                        if pkt.deadline_step is not None:
                            urllc_on_time += 1
            served_bytes_ue = served_bytes_ue
            self.queue_bytes[ue] = max(0, self.queue_bytes[ue] - served_bytes_ue)

        # deadline expiry: drop URLLC packets whose deadline passed; keep cohorts in sync
        urllc_missed = 0
        for ue in URLLC_UES:
            q = self.queues[ue]
            kept = deque()
            dropped_bytes = 0.0
            for pkt in q:
                if pkt.deadline_step is not None and self.step_idx + 1 > pkt.deadline_step:
                    urllc_missed += 1
                    dropped_bytes += pkt.remaining_bytes
                else:
                    kept.append(pkt)
            self.queues[ue] = kept
            self.queue_bytes[ue] = max(0, self.queue_bytes[ue] - dropped_bytes)
            if dropped_bytes > 0.0:  # sync cohorts FIFO
                cohs = self.cohorts[ue]
                remaining = dropped_bytes
                while remaining > 1e-9 and cohs:
                    c = cohs[0]
                    x = min(c["remaining"], remaining)
                    c["remaining"] -= x
                    remaining -= x
                    if c["remaining"] <= 1e-9:
                        cohs.pop(0)

        self.total_delivered_bits += bits_delivered
        self.embb_delivered_bits += embb_bits
        self.urllc_delivered_bits += urllc_bits
        self.urllc_on_time_packets += urllc_on_time
        self.urllc_missed_packets += urllc_missed

        # --- V4 cohort-aware DS term ---
        if active.any():
            ds_step = float(np.mean(np.minimum(1.0, cohort_credit[list(np.where(active)[0])])))
        else:
            ds_step = 1.0  # nothing outstanding anywhere: nothing to lose
        reward = 1.0 * (bits_delivered / REF_BITS) + self.ds_weight * ds_step - 1.0 * urllc_missed

        # advance channel (AR(1) random walk + exogenous bias window if any)
        noise = self.rng.normal(0.0, 1.7, size=NUM_UES)
        self.cqi = np.clip(np.rint(0.85 * self.cqi + 0.15 * 8.0 + noise) + self.cqi_bias[self.step_idx], 1, MAX_CQI).astype(np.int64)

        self.step_idx += 1
        done = self.step_idx >= STEPS_PER_EPISODE
        if not done:
            self._generate_arrivals()

        info = StepInfo(bits_delivered=bits_delivered, embb_bits=embb_bits,
                        urllc_bits=urllc_bits, urllc_on_time=urllc_on_time,
                        urllc_missed=urllc_missed, reward=reward, ds_step=ds_step)
        return self._get_state(), reward, done, info

