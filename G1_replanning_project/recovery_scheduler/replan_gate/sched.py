"""Q-scheduler on top of the box-moved recovery (2026-12-10).

While the robot approaches the box, a tabular semi-Markov Q-learner picks how long to run each GR00T plan before
switching to a fresh one: 8, 16 or 50 steps (50 = use the whole plan, the shipped behaviour). Once the box is lifted
it always uses 50 (constant switching during the carry stops delivery: always-switch lifted 15/15, delivered 0/15).
While the recovery (recovery.py) is driving, the scheduler neither decides nor learns.

Plans: GR00T is queried every 8 control steps and each new plan arrives 6 steps late (simulated ~120 ms inference,
GateScheduler in qgate mode). Periods 1 and 4 were dropped because a plan takes about 6 steps to compute.

Decision epochs (per env): the first plan release after GR00T (re)takes control, and every switch after that. The
action is the period for the plan that runs next; at each release the scheduler switches once the current plan has
run that many steps (period 50 never switches by choice: the plan runs until it is used up, ~36 steps here).

State = (d_n bin, walking-speed bin, time-since-GR00T-took-control bin) = 4 x 3 x 3 = 36 states; actions = 3 periods.
d_n: difference between the new plan and the running one over their overlap (same as the Q-gate).
Walking speed: GR00T's last walking command (robot-side; the scheduler never sees the box).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch

PERIODS = (8, 16, 50)
I50 = PERIODS.index(50)


@dataclass
class SchedBins:
    dn_edges: tuple[float, ...] = (0.5, 1.0, 2.0)
    walk_edges: tuple[float, float] = (0.3, 0.7)
    """Walking-speed (normalised 0..1) cut points -> standing / slow / walking."""
    time_edges: tuple[int, int] = (50, 150)
    """Steps since GR00T (re)took control: < 1 s, 1-3 s, > 3 s."""

    @property
    def n_states(self) -> int:
        return (len(self.dn_edges) + 1) * (len(self.walk_edges) + 1) * (len(self.time_edges) + 1)


def featurize(b: SchedBins, dn: np.ndarray, walk: np.ndarray, tsince: np.ndarray) -> np.ndarray:
    nw, nt = len(b.walk_edges) + 1, len(b.time_edges) + 1
    return (np.digitize(dn, b.dn_edges) * nw + np.digitize(walk, b.walk_edges)) * nt + np.digitize(tsince, b.time_edges)


@dataclass
class SchedQConfig:
    alpha: float = 0.1
    gamma_step: float = 0.9995
    eps_start: float = 0.3
    eps_end: float = 0.05
    eps_episodes: int = 100
    q_init: float = 0.0


class SchedQ:
    """Q[s, a] over a = index into PERIODS. Unvisited states and ties go to 50 (shipped behaviour)."""

    def __init__(self, bins: SchedBins, qcfg: SchedQConfig, seed: int = 0):
        self.bins, self.qcfg = bins, qcfg
        self.Q = np.full((bins.n_states, len(PERIODS)), qcfg.q_init, dtype=np.float64)
        self.N = np.zeros((bins.n_states, len(PERIODS)), dtype=np.int64)
        self.episodes = 0
        self.rng = np.random.default_rng(seed)

    def epsilon(self) -> float:
        c = self.qcfg
        frac = min(1.0, self.episodes / max(1, c.eps_episodes))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def greedy(self, s: int) -> int:
        if self.N[s].sum() == 0:
            return I50
        q = self.Q[s]
        best = np.flatnonzero(q >= q.max() - 1e-12)
        return I50 if I50 in best else int(best[0])

    def act(self, s: int, explore: bool) -> int:
        if explore and self.rng.random() < self.epsilon():
            return int(self.rng.integers(0, len(PERIODS)))
        return self.greedy(s)

    def update(self, s: int, a: int, G: float, steps: int, s_next: int | None) -> float:
        target = G
        if s_next is not None:
            target += (self.qcfg.gamma_step**steps) * self.Q[s_next].max()
        td = target - self.Q[s, a]
        self.Q[s, a] += self.qcfg.alpha * td
        self.N[s, a] += 1
        return td

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, Q=self.Q, N=self.N, episodes=self.episodes)
        with open(os.path.splitext(path)[0] + ".json", "w") as f:
            json.dump({"periods": PERIODS, "bins": asdict(self.bins), "qcfg": asdict(self.qcfg),
                       "episodes": self.episodes}, f, indent=2)

    def load(self, path: str) -> None:
        d = np.load(path)
        assert d["Q"].shape == self.Q.shape, f"Q-table shape mismatch: {d['Q'].shape} vs {self.Q.shape}"
        self.Q, self.N, self.episodes = d["Q"], d["N"], int(d["episodes"])


class SchedContext:
    """GateScheduler decide_fn + semi-MDP bookkeeping. One instance per run (all envs of a batch).

    agent None + fixed=P: fixed period P (8, 16 or 50) before the lift, 50 after (ablation, no learning).
    """

    def __init__(self, n: int, agent: SchedQ | None, bins: SchedBins, train: bool, delay: int, fixed: int | None = None):
        self.n, self.agent, self.bins, self.train, self.delay = n, agent, bins, train, delay
        self.fixed = fixed
        assert agent is not None or fixed in PERIODS
        self.walk = np.zeros(n)
        self.t = 0
        self.log: list[dict] = []
        self.reset()

    # ------------------------------------------------------------------ episode state
    def reset(self):
        n = self.n
        self.alive = np.ones(n, dtype=bool)
        self.frozen = np.zeros(n, dtype=bool)   # recovery is driving
        self.lifted = np.zeros(n, dtype=bool)   # box lifted: always 50 from now on
        self.period = np.zeros(n, dtype=np.int64)  # 0 = no decision yet for this control stretch
        self.start_idx = np.zeros(n, dtype=np.int64)  # plan index at which the current plan started
        self.ctrl_t0 = np.zeros(n, dtype=np.int64)  # step at which GR00T (re)took control
        self.has_last = np.zeros(n, dtype=bool)
        self.last_s = np.zeros(n, dtype=np.int64)
        self.last_a = np.zeros(n, dtype=np.int64)
        self.G = np.zeros(n)
        self.disc = np.ones(n)
        self.steps = np.zeros(n, dtype=np.int64)
        self.n_dec = np.zeros((n, len(PERIODS)), dtype=np.int64)
        self.n_updates = 0
        self.td_abs = 0.0
        self.t = 0

    def _period_of(self, a: int) -> int:
        return PERIODS[a]

    def _choose(self, s: int) -> int:
        if self.agent is None:
            return PERIODS.index(self.fixed)
        return self.agent.act(s, explore=self.train)

    def _update(self, e: int, s_next: int | None):
        if self.train and self.agent is not None and self.has_last[e]:
            td = self.agent.update(int(self.last_s[e]), int(self.last_a[e]), float(self.G[e]), int(self.steps[e]), s_next)
            self.n_updates += 1
            self.td_abs += abs(td)

    # ------------------------------------------------------------------ hooks from the runner
    def on_recovery_start(self, ids: np.ndarray):
        """Recovery took over: drop the open decision (no update), stop deciding until the hand-back."""
        for e in ids:
            self.has_last[e] = False
        self.frozen[ids] = True
        self.period[ids] = 0

    def on_handoff(self, ids: np.ndarray, t: int):
        """GR00T took over again with a fresh plan (gate.reset): a new control stretch starts."""
        self.frozen[ids] = False
        self.period[ids] = 0
        self.start_idx[ids] = 0
        self.ctrl_t0[ids] = t

    def on_lift(self, ids: np.ndarray):
        """Box lifted: no more decisions; the open decision keeps collecting reward until the episode ends."""
        self.lifted[ids] = True

    def add_reward(self, r: np.ndarray, gamma: float):
        m = self.alive & self.has_last & ~self.frozen
        self.G[m] += self.disc[m] * r[m]
        self.disc[m] *= gamma
        self.steps[m] += 1

    def terminal(self, ended: np.ndarray):
        for e in np.nonzero(ended & self.has_last)[0]:
            self._update(e, None)
            self.has_last[e] = False

    # ------------------------------------------------------------------ GateScheduler decide_fn
    def decide(self, dn, age, forced, due):
        dn_np = dn.detach().cpu().numpy().astype(np.float64)
        age_np = age.detach().cpu().numpy().astype(np.int64)
        forced_np = forced.detach().cpu().numpy().astype(bool)
        due_np = due.detach().cpu().numpy().astype(bool)
        want = np.zeros(self.n, dtype=bool)
        for e in np.nonzero(due_np)[0]:
            if not self.alive[e] or self.frozen[e] or self.lifted[e]:
                # KEEP (a forced switch at the end of a plan still happens: that is the 50-step behaviour)
                if forced_np[e]:
                    self.start_idx[e] = self.delay
                continue
            ran = age_np[e] - self.start_idx[e]
            first = self.period[e] == 0
            if first:
                epoch = True
            else:
                epoch = bool(forced_np[e] or ran >= self.period[e])
            if not epoch:
                continue
            tsince = self.t - self.ctrl_t0[e]
            s = int(featurize(self.bins, np.array([dn_np[e]]), np.array([self.walk[e]]), np.array([tsince]))[0])
            a = self._choose(s)
            self._update(e, s)
            self.has_last[e] = True
            self.last_s[e], self.last_a[e] = s, a
            self.G[e], self.disc[e], self.steps[e] = 0.0, 1.0, 0
            self.period[e] = self._period_of(a)
            self.n_dec[e, a] += 1
            sw = (not first) or forced_np[e] or ran >= self.period[e]
            want[e] = sw
            if sw or forced_np[e]:
                self.start_idx[e] = self.delay
            self.log.append({"t": self.t, "env": int(e), "state": s, "period": int(self.period[e]), "dn": float(dn_np[e]),
                             "walk": float(self.walk[e]), "tsince": int(tsince), "ran": int(ran),
                             "first": int(first), "switched": int(sw), "forced": int(forced_np[e])})
        return torch.as_tensor(want, device=dn.device)
