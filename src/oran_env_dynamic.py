"""
V3 environment â€” dynamic-scenario extension of the V2 environment.

Dynamic O-RAN environment with configurable traffic scenarios.
reproducible, parameterized synthetic scenario families with time-varying
traffic and channel conditions. Everything else â€” V2 reward (bits/5e6 +
2*DS_step - misses), compact 15-action space, reclaim rule, deadlines,
metrics, matched-seed evaluation â€” is IDENTICAL to V2.

Dynamic scenario families (picked reproducibly from the episode seed;
``scenario_family="static"`` reproduces V2 traffic exactly and is used only
for sanity tests):

  smooth_wave     : eMBB offered load follows a slow sinusoidal wave per UE
                    (random mid-episode rise/fall, ~35-60 step period).
  step_change     : 1-2 abrupt load changes per episode (segments at random
                    changepoints in [15, 85]; segment levels from
                    {0.6, 1.0, 1.5}; >=1 non-neutral segment enforced).
  bursty_urllc    : mild eMBB wave + 2-3 URLLC burst windows (6-13 steps);
                    URLLC arrival rate multiplied x5 during bursts.
  capacity_stress  : sustained-high eMBB multiplier with a ~20-30 step
                    mid-episode channel dip (all CQIs shifted -3.5) and one
                    coincident URLLC burst inside the dip window.
  rotating_hot_ue  : one eMBB UE per 25-step window is "hot" (default 3.5x
                    offered demand) while the other three eMBB UEs go quiet
                    (default 0.5x). The hot UE rotates through all four eMBB
                    UEs in a seeded (per-episode) order. Window length and
                    multipliers are constructor-configurable
                    (hot_window/hot_mult/calm_mult).

Scenario parameters are drawn from the episode RNG in a FIXED ORDER
(family -> family params) before CQI initialisation, so any (load, seed,
scenario_family) triple is exactly reproducible. All scenarios are
parameterized synthetic constructs â€” NOT real O-RAN traces.

State (36 features: 34 V2 + 2 observable surge ratios):
  surge_embb = clip(sum_current_embb_offered / max(sum_embb_EMA, eps), 0, 2)
  surge_urllc = clip(sum_current_urllc_offered / max(sum_urllc_EMA, eps), 0, 2)
Both use CURRENT-slot offered traffic vs the running EMA â€” information the
Near-RT RIC observes in-band. NO future/schedule information is exposed.

Per-step traces recorded for diagnostics: action_trace, alloc_trace
(post-reclaim effective 8-UE PRB vector), embb_mult_trace, urllc_mult_trace,
cqi_bias_trace.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

SCENARIO_FAMILIES = ["smooth_wave", "step_change", "bursty_urllc", "capacity_stress",
                     "rotating_hot_ue"]
DYNAMIC_SEEDS_NOTE = "V3 test seeds 3000-3011; dev 2000-2011; train 10000+episode"
DEFAULT_HOT_WINDOW = 25      # steps per hot-UE window (100 steps / 4 eMBB UEs)
DEFAULT_HOT_MULT = 5.0       # demand multiplier of the hot eMBB UE (final experiment, was 3.5)
DEFAULT_CALM_MULT = 0.5      # demand multiplier of the non-hot eMBB UEs

NUM_UES = 8
EMBB_UES = [0, 1, 2, 3]
URLLC_UES = [4, 5, 6, 7]
NUM_EMBB = 4
NUM_URLLC = 4
TOTAL_PRBS = 50
STEP_SECONDS = 0.250
STEPS_PER_EPISODE = 100
MAX_CQI = 15
EMBB_PACKET_BYTES = 12_000          # aggregated transport block / frame segment
URLLC_PACKET_BYTES = 300            # small URLLC payload
URLLC_DEADLINE_STEPS = 0            # deadline = arrival step (250 ms)
REF_BITS = 5e6                      # normalisation constant for reward (bits/step)
MAX_QUEUE_BYTES = 600_000           # state normalisation for queue length
MAX_EMA_BYTES = 600_000             # state normalisation for arrival EMA
# ---------------------------------------------------------------------------
# Load presets (create real contention; tune only with evidence)
# ---------------------------------------------------------------------------
LOAD_PRESETS = {
    # Per-UE eMBB demand multipliers (heterogeneous UEs: cell-center vs
    # cell-edge-like mix). Totals: moderate ~700 KB/step (~80% of capacity),
    # high ~1250 KB/step (~143% of capacity) -> real contention in both regimes.
    "moderate": {"embb_base_bytes": 140_000, "urllc_lambda": 0.5},
    "high":     {"embb_base_bytes": 250_000, "urllc_lambda": 0.9},
}
EMBB_MEAN_MULTIPLIERS = np.array([0.6, 0.9, 1.4, 2.1])  # per eMBB UE (documented)

# ---------------------------------------------------------------------------
# Compact discrete action space (15 actions)
# action = split_index * 3 + embb_mode   (URLLC mode fixed to equal weights)
#   split_index: (eMBB PRBs, URLLC PRBs) pairs below
#   eMBB mode 0 = proportional-to-queue, mode 1 = equal, mode 2 = channel-greedy
# ---------------------------------------------------------------------------
SLICE_SPLITS = [(10, 40), (25, 25), (40, 10), (45, 5), (50, 0)]
NUM_SPLITS = len(SLICE_SPLITS)
NUM_ACTIONS = NUM_SPLITS * 3   # 15
URLLC_FIXED_MODE = 1           # equal weights (diagnostic: URLLC mode variations
                               # produce identical effective allocations)


def decode_action(action: int) -> tuple[int, int, int, int]:
    """action -> (embb_prbs, urllc_prbs, embb_mode, urllc_mode=1)."""
    if not 0 <= action < NUM_ACTIONS:
        raise ValueError(f"action {action} out of range [0, {NUM_ACTIONS})")
    split_idx, embb_mode = divmod(action, 3)
    urllc_mode = URLLC_FIXED_MODE
    embb_prbs, urllc_prbs = SLICE_SPLITS[split_idx]
    assert embb_prbs + urllc_prbs == TOTAL_PRBS
    return embb_prbs, urllc_prbs, embb_mode, urllc_mode


def spectral_efficiency(cqi: int) -> float:
    """Simplified linear CQI -> spectral efficiency mapping [bits/s/Hz]."""
    cqi = int(np.clip(cqi, 1, MAX_CQI))
    return 0.15 + (cqi - 1) * 0.38


def prb_bits_per_step(cqi: int) -> float:
    return spectral_efficiency(cqi) * 180e3 * STEP_SECONDS  # SE * 45000


@dataclass
class Packet:
    size_bytes: int
    arrival_step: int
    deadline_step: int | None      # None -> no deadline (eMBB)
    ue_id: int = -1
    remaining_bytes: float = field(init=False)

    def __post_init__(self):
        self.remaining_bytes = float(self.size_bytes)


@dataclass
class StepInfo:
    bits_delivered: int
    embb_bits: int
    urllc_bits: int
    urllc_on_time: int          # URLLC packets delivered before deadline this step
    urllc_missed: int           # URLLC packets expired (dropped) this step
    reward: float
    ds_step: float               # mean per-UE demand satisfaction THIS step (V2 diagnostic)


class DynamicOranEnv:
    """Interactive O-RAN-inspired resource allocation environment with
    time-varying synthetic scenarios (V3)."""

    def __init__(self, load: str = "moderate", seed: int | None = None,
                 scenario_family: str | None = None,
                 hot_window: int = DEFAULT_HOT_WINDOW,
                 hot_mult: float = DEFAULT_HOT_MULT,
                 calm_mult: float = DEFAULT_CALM_MULT):
        if load not in LOAD_PRESETS:
            raise ValueError(f"load must be one of {list(LOAD_PRESETS)}")
        self.load = load
        self.load_cfg = LOAD_PRESETS[load]
        self._seed = seed
        self._scenario_family = scenario_family
        self._hot_window = int(hot_window)
        self._hot_mult = float(hot_mult)
        self._calm_mult = float(calm_mult)
        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Scenario generator (reproducible, parameterized)
    # ------------------------------------------------------------------
    def _build_scenario(self):
        """Build per-step multiplier arrays. Draw order is FIXED:
        (only for dynamic families) family -> family params.
        "static" performs ZERO rng draws (V2-traffic equivalence)."""
        T = STEPS_PER_EPISODE
        self.embb_mult = np.ones((T, NUM_EMBB))     # eMBB per-UE offered multiplier, per step
        self.urllc_mult = np.ones(T)                # URLLC lambda multiplier, per step
        self.cqi_bias = np.zeros(T)                 # additive shift applied to CQI after AR walk
        self.hot_ue_trace = np.full(T, -1, dtype=np.int64)   # rotating_hot_ue diagnostics only
        self.scenario_family = "static"
        if self._scenario_family == "static":
            return

        if self._scenario_family is None:
            self.scenario_family = SCENARIO_FAMILIES[int(self.rng.integers(len(SCENARIO_FAMILIES)))]
        else:
            if self._scenario_family not in SCENARIO_FAMILIES:
                raise ValueError(f"scenario_family must be one of {SCENARIO_FAMILIES} or 'static'")
            self.scenario_family = self._scenario_family

        fam = self.scenario_family
        if fam == "smooth_wave":
            period = self.rng.uniform(35.0, 60.0)
            amp = self.rng.uniform(0.45, 0.65)
            phase = self.rng.uniform(0.0, 2 * np.pi)
            gain = self.rng.uniform(0.8, 1.2, size=NUM_EMBB)
            t = np.arange(T)
            wave = amp * np.sin(2 * np.pi * t / period + phase)
            self.embb_mult = np.clip(1.0 + np.outer(wave, gain), 0.35, 1.9)
        elif fam == "step_change":
            n_changes = int(self.rng.integers(1, 3))          # 1-2 changepoints
            cps = sorted(self.rng.uniform(15, 85, size=n_changes))
            levels = [float(self.rng.choice([0.6, 1.0, 1.5])) for _ in range(n_changes + 1)]
            if all(abs(L - 1.0) < 0.2 for L in levels):       # guarantee a non-neutral regime
                levels[int(self.rng.integers(len(levels)))] = 1.5
            gains = self.rng.uniform(0.85, 1.15, size=NUM_EMBB)
            bounds = [0] + [int(round(c)) for c in cps] + [T]
            for seg in range(len(levels)):
                self.embb_mult[bounds[seg]:bounds[seg + 1]] = np.clip(
                    levels[seg] * gains[None, :], 0.35, 1.9)
        elif fam == "bursty_urllc":
            period = self.rng.uniform(38.0, 55.0)
            amp = self.rng.uniform(0.2, 0.3)
            phase = self.rng.uniform(0.0, 2 * np.pi)
            gains = self.rng.uniform(0.85, 1.15, size=NUM_EMBB)
            t = np.arange(T)
            wave = amp * np.sin(2 * np.pi * t / period + phase)
            self.embb_mult = np.clip(1.0 + np.outer(wave, gains), 0.35, 1.9)
            n_bursts = int(self.rng.integers(2, 4))           # 2-3 bursts
            for _ in range(n_bursts):
                start = int(self.rng.integers(8, 76))
                length = int(self.rng.integers(6, 14))
                self.urllc_mult[start:start + length] = 5.0
        elif fam == "capacity_stress":
            period = self.rng.uniform(42.0, 60.0)
            amp = self.rng.uniform(0.3, 0.45)
            phase = self.rng.uniform(0.0, 2 * np.pi)
            gains = self.rng.uniform(0.9, 1.1, size=NUM_EMBB)
            t = np.arange(T)
            wave = amp * np.sin(2 * np.pi * t / period + phase)
            self.embb_mult = np.clip(1.25 + np.outer(wave, gains), 1.0, 1.75)
            dip_start = int(self.rng.integers(28, 46))
            dip_len = int(self.rng.integers(18, 33))
            self.cqi_bias[dip_start:dip_start + dip_len] = -3.5
            burst_start = dip_start + int(self.rng.integers(0, max(1, dip_len - 8)))
            self.urllc_mult[burst_start:burst_start + 8] = 4.0
        elif fam == "rotating_hot_ue":
            # one eMBB UE is "hot" per window; hot UE rotates through eMBB UEs.
            # Rotation order drawn from rng (seeded) -> reproducible under the seed.
            order = self.rng.permutation(NUM_EMBB)
            gains = self.rng.uniform(0.9, 1.1, size=NUM_EMBB)   # mild per-UE jitter
            for k, ue in enumerate(order):
                start = k * self._hot_window
                end = min(T, start + self._hot_window)
                for other in range(NUM_EMBB):
                    if other == ue:
                        self.embb_mult[start:end, other] = self._hot_mult * gains[other]
                    else:
                        self.embb_mult[start:end, other] = self._calm_mult * gains[other]
        # per-step hot eMBB UE (argmax over per-UE multipliers); for diagnostics
        self.hot_ue_trace = (np.argmax(self.embb_mult, axis=1) if fam == "rotating_hot_ue"
                             else np.full(T, -1, dtype=np.int64))

    # ------------------------------------------------------------------
    # Reset / state
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._build_scenario()                    # consumes scenario rng draws FIRST (dynamic only)
        self.step_idx = 0
        self.cqi = self.rng.integers(4, 13, size=NUM_UES).astype(np.int64)
        self.queues: list[deque] = [deque() for _ in range(NUM_UES)]
        self.queue_bytes = np.zeros(NUM_UES, dtype=np.float64)
        self.demand_ema = np.zeros(NUM_UES, dtype=np.float64)   # EMA of offered bytes/step
        self.last_prbs = np.zeros(NUM_UES, dtype=np.int64)
        # episode statistics
        self.offered_bytes = np.zeros(NUM_UES, dtype=np.float64)
        self.delivered_bytes = np.zeros(NUM_UES, dtype=np.float64)
        self.embb_delivered_bits = 0
        self.urllc_delivered_bits = 0
        self.total_delivered_bits = 0
        self.urllc_arrived_packets = 0
        self.urllc_on_time_packets = 0
        self.urllc_missed_packets = 0
        self.delays_steps: list[int] = []      # per delivered packet (all slices)
        self._pending_arrivals = np.zeros(NUM_UES, dtype=np.int64)
        # diagnostic traces
        self.action_trace: list[int] = []
        self.alloc_trace: list[list[int]] = []
        self.embb_mult_trace = self.embb_mult.copy()
        self.urllc_mult_trace = self.urllc_mult.copy()
        self.cqi_bias_trace = self.cqi_bias.copy()
        # pre-fill one step of arrivals so queues are not all empty at t=0
        self._generate_arrivals()
        return self._get_state()

    # ------------------------------------------------------------------
    # Traffic generation
    # ------------------------------------------------------------------
    def _generate_arrivals(self) -> np.ndarray:
        """Generate arrivals for the *current* step; queue them; return offered bytes/UE."""
        offered = np.zeros(NUM_UES, dtype=np.float64)
        embb_base = self.load_cfg["embb_base_bytes"]
        step_mult = self.embb_mult[self.step_idx]           # per-eMBB-UE multiplier
        for i, ue in enumerate(EMBB_UES):
            mu = embb_base * EMBB_MEAN_MULTIPLIERS[i] * step_mult[i]
            n_bytes = int(max(0.0, self.rng.normal(mu, 0.35 * mu)))
            offered[ue] = n_bytes
            full, rem = divmod(n_bytes, EMBB_PACKET_BYTES)
            sizes = [EMBB_PACKET_BYTES] * full + ([rem] if rem > 0 else [])
            for s in sizes:
                self.queues[ue].append(Packet(s, self.step_idx, None, ue_id=ue))
        urllc_lambda = self.load_cfg["urllc_lambda"] * self.urllc_mult[self.step_idx]
        for ue in URLLC_UES:
            n_pkts = self.rng.poisson(urllc_lambda)
            for _ in range(n_pkts):
                pkt = Packet(URLLC_PACKET_BYTES, self.step_idx,
                             self.step_idx + URLLC_DEADLINE_STEPS, ue_id=ue)
                self.queues[ue].append(pkt)
                offered[ue] += URLLC_PACKET_BYTES
                self.urllc_arrived_packets += 1
        self.offered_bytes += offered
        self.queue_bytes += offered
        alpha = 0.3
        self.demand_ema = alpha * offered + (1 - alpha) * self.demand_ema
        self._pending_arrivals = offered
        return offered

    @staticmethod
    def _queue_len(q: deque) -> int:
        return sum(p.size_bytes for p in q)

    # ------------------------------------------------------------------
    # State vector
    # ------------------------------------------------------------------
    def _get_state(self) -> np.ndarray:
        feats = []
        for ue in range(NUM_UES):
            feats.append(np.clip(self.queue_bytes[ue] / MAX_QUEUE_BYTES, 0.0, 2.0))
            feats.append(self.cqi[ue] / MAX_CQI)
            feats.append(np.clip(self.demand_ema[ue] / MAX_EMA_BYTES, 0.0, 2.0))
            feats.append(self.last_prbs[ue] / TOTAL_PRBS)
        feats.append(np.clip(self.queue_bytes[EMBB_UES].sum() / (2 * MAX_QUEUE_BYTES * NUM_EMBB), 0.0, 2.0))
        feats.append(np.clip(self.queue_bytes[URLLC_UES].sum() / (2 * MAX_QUEUE_BYTES * NUM_URLLC), 0.0, 2.0))
        # V3: observable demand-surge ratios (current-slot offered vs EMA). No
        # schedule/future information is exposed; both are in-band RIC observations.
        ema_e = float(self.demand_ema[EMBB_UES].sum())
        ema_u = float(self.demand_ema[URLLC_UES].sum())
        surge_e = float(self._pending_arrivals[EMBB_UES].sum()) / max(ema_e, 1_000.0)
        surge_u = float(self._pending_arrivals[URLLC_UES].sum()) / max(ema_u, 60.0)
        feats.append(np.clip(surge_e, 0.0, 2.0))
        feats.append(np.clip(surge_u, 0.0, 2.0))
        return np.asarray(feats, dtype=np.float32)

    @property
    def state_dim(self) -> int:
        return NUM_UES * 4 + 4   # 36

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------
    def _allocate_slice(self, prbs: int, ues: list[int], mode: int) -> np.ndarray:
        """Distribute `prbs` among `ues` with the following rules (repeated
        passes of largest-remainder apportionment, capped by per-UE need):
          - UEs with empty queues receive 0.
          - A UE never receives more PRBs than needed to drain its backlog
            this step (cap = ceil(queue_bits / prb_bits_i)); unusable PRBs
            are reclaimed and redistributed to still-capped-out-of-need UEs
            in the same slice. If the whole slice cannot use them they are
            left for the caller to redirect to the other slice.
        mode 0 = weights proportional to queue bytes, mode 1 = equal weights."""
        alloc = np.zeros(NUM_UES, dtype=np.int64)
        remaining = int(prbs)
        for _ in range(8):  # bounded iterations; caps only grow scarcer
            active = [ue for ue in ues
                      if len(self.queues[ue]) > 0 and
                      alloc[ue] < math.ceil(self.queue_bytes[ue] * 8 / prb_bits_per_step(int(self.cqi[ue])))]
            if remaining <= 0 or not active:
                break
            if mode == 0:
                weights = np.array([self.queue_bytes[ue] for ue in active], dtype=np.float64)
            elif mode == 1:
                weights = np.ones(len(active), dtype=np.float64)
            else:  # mode 2: channel-greedy â€” best PRB yield first
                weights = np.array([spectral_efficiency(int(self.cqi[ue])) for ue in active],
                                   dtype=np.float64)
            total = weights.sum()
            raw = remaining * weights / total
            floors = np.floor(raw).astype(np.int64)
            rem = int(remaining - floors.sum())
            order = np.argsort(-(raw - floors))
            for i in order[:rem]:
                floors[i] += 1
            placed = 0
            for ue, f in zip(active, floors):
                cap = math.ceil(self.queue_bytes[ue] * 8 / prb_bits_per_step(int(self.cqi[ue])))
                take = int(min(f, cap - alloc[ue]))
                if take > 0:
                    alloc[ue] += take
                    placed += take
            if placed == 0:
                break
            remaining -= placed
        return alloc, remaining

    def _allocate(self, action: int):
        embb_prbs, urllc_prbs, embb_mode, urllc_mode = decode_action(action)
        alloc = np.zeros(NUM_UES, dtype=np.int64)
        a_embb, left_e = self._allocate_slice(embb_prbs, EMBB_UES, embb_mode)
        alloc += a_embb
        # redistribute reclaimed eMBB PRBs to URLLC if it can use them
        if left_e > 0:
            extra, left_e2 = self._allocate_slice(left_e, URLLC_UES, urllc_mode)
            alloc += extra
            left_e = left_e2
        a_urllc, left_u = self._allocate_slice(urllc_prbs, URLLC_UES, urllc_mode)
        alloc += a_urllc
        if left_u > 0:
            extra, left_u2 = self._allocate_slice(left_u, EMBB_UES, embb_mode)
            alloc += extra
            left_u = left_u2
        # final fallback: any still-reclaimed PRBs go back to any UE with need
        leftover = left_e + left_u
        if leftover > 0:
            extra, _ = self._allocate_slice(leftover, EMBB_UES + URLLC_UES, 0)
            alloc += extra
        assert alloc.sum() <= TOTAL_PRBS
        return alloc

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action: int):
        if self.step_idx >= STEPS_PER_EPISODE:
            raise RuntimeError("episode already finished; call reset()")
        decode_action(action)  # validates
        alloc = self._allocate(action)
        self.last_prbs = alloc.copy()
        self.action_trace.append(action)            # diagnostics: chosen action
        self.alloc_trace.append([int(x) for x in alloc])  # effective (post-reclaim) allocation

        bits_delivered = 0
        embb_bits = 0
        urllc_bits = 0
        urllc_on_time = 0
        served_by_ue = np.zeros(NUM_UES, dtype=np.float64)   # bytes served THIS step per UE
        for ue in range(NUM_UES):
            budget = alloc[ue] * prb_bits_per_step(int(self.cqi[ue]))
            q = self.queues[ue]
            served_bytes_ue = 0
            if budget > 0:
                while q and budget > 0:
                    pkt = q[0]
                    pkt_bits = pkt.remaining_bytes * 8.0
                    send_bits = min(budget, pkt_bits)
                    sent_bytes = send_bits / 8.0
                    pkt.remaining_bytes -= sent_bytes
                    budget -= send_bits
                    served_bytes_ue += sent_bytes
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
            served_by_ue[ue] = served_bytes_ue
            self.queue_bytes[ue] = max(0, self.queue_bytes[ue] - served_bytes_ue)

        # deadline expiry: drop URLLC packets whose deadline passed
        urllc_missed = 0
        for ue in URLLC_UES:
            q = self.queues[ue]
            kept = deque()
            dropped_bytes = 0
            for pkt in q:
                if pkt.deadline_step is not None and self.step_idx + 1 > pkt.deadline_step:
                    urllc_missed += 1
                    dropped_bytes += pkt.remaining_bytes
                else:
                    kept.append(pkt)
            self.queues[ue] = kept
            self.queue_bytes[ue] = max(0, self.queue_bytes[ue] - dropped_bytes)

        self.total_delivered_bits += bits_delivered
        self.embb_delivered_bits += embb_bits
        self.urllc_delivered_bits += urllc_bits
        self.urllc_on_time_packets += urllc_on_time
        self.urllc_missed_packets += urllc_missed

        # --- V2 reward: throughput term + per-UE demand satisfaction - URLLC miss penalty
        offered = self._pending_arrivals  # offered bytes per UE for THIS step
        active = offered > 0
        if active.any():
            ds_step = float(np.mean(np.minimum(1.0, served_by_ue[active] / offered[active])))
        else:
            ds_step = 1.0  # nobody asked for anything: nothing to lose
        reward = 1.0 * (bits_delivered / REF_BITS) + 2.0 * ds_step - 1.0 * urllc_missed

        # advance channel (AR(1) random walk + exogenous bias window if any)
        noise = self.rng.normal(0.0, 1.7, size=NUM_UES)
        self.cqi = np.clip(np.rint(0.85 * self.cqi + 0.15 * 8.0 + noise) + self.cqi_bias[self.step_idx],
                           1, MAX_CQI).astype(np.int64)

        self.step_idx += 1
        done = self.step_idx >= STEPS_PER_EPISODE
        if not done:
            self._generate_arrivals()

        info = StepInfo(bits_delivered=bits_delivered, embb_bits=embb_bits,
                        urllc_bits=urllc_bits, urllc_on_time=urllc_on_time,
                        urllc_missed=urllc_missed, reward=reward, ds_step=ds_step)
        return self._get_state(), reward, done, info

    # ------------------------------------------------------------------
    # Episode metrics
    # ------------------------------------------------------------------
    def episode_metrics(self) -> dict:
        dur_s = STEPS_PER_EPISODE * STEP_SECONDS
        offered = self.offered_bytes.astype(np.float64)
        delivered = self.delivered_bytes.astype(np.float64)
        ds = np.where(offered > 0, np.minimum(1.0, delivered / np.maximum(offered, 1)), 1.0) * 100.0
        ue_bits = delivered * 8.0
        jain = (ue_bits.sum() ** 2) / (NUM_UES * np.sum(ue_bits ** 2)) if ue_bits.sum() > 0 else 1.0
        urllc_total = self.urllc_arrived_packets
        viol = (self.urllc_missed_packets / urllc_total * 100.0) if urllc_total > 0 else 0.0
        avg_delay_ms = float(np.mean(self.delays_steps)) * STEP_SECONDS * 1000 if self.delays_steps else 0.0
        per_ue_tp = ue_bits / dur_s / 1e6
        return {
            "scenario_family": self.scenario_family,
            "aggregate_throughput_mbps": self.total_delivered_bits / dur_s / 1e6,
            "embb_throughput_mbps": self.embb_delivered_bits / dur_s / 1e6,
            "urllc_throughput_mbps": self.urllc_delivered_bits / dur_s / 1e6,
            "mean_demand_satisfaction_pct": float(ds.mean()),
            "per_ue_demand_satisfaction_pct": ds.tolist(),
            "per_ue_throughput_mbps": per_ue_tp.tolist(),
            "urllc_deadline_violation_pct": float(viol),
            "avg_packet_delay_ms": avg_delay_ms,
            "jain_fairness_index": float(jain),
            "urllc_arrived_packets": urllc_total,
            "urllc_missed_packets": int(self.urllc_missed_packets),
            "total_delivered_bits": int(self.total_delivered_bits),
        }

