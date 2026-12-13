"""Tabular Q-learning gate: state = (d_n bin, previous d_n high, hand state, plan age bin), action = KEEP/SWITCH.

Decisions happen every k control steps, so the per-decision discount is gamma_step ** steps_elapsed.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np

KEEP, SWITCH = 0, 1


@dataclass
class Bins:
    dn_edges: tuple[float, ...] = (0.5, 1.0, 2.0)
    """d_n cut points (normally the nominal p50 / p90 / p99) -> 4 bins."""
    dn_high: float = 1.0
    """'High' threshold for the previous-d_n flag (normally the nominal p90)."""
    hand_edges: tuple[float, float] = (0.3, 0.7)
    """Normalised hand closure cut points -> open / transitioning / closed."""
    age_edges: tuple[int, int] = (8, 24)
    """Plan age (steps since the executing plan's image) cut points -> 3 bins."""
    use_dn: bool = True
    """False gives the 'phase-only' ablation (M6): d_n features are zeroed."""

    @property
    def n_states(self) -> int:
        return (len(self.dn_edges) + 1) * 2 * (len(self.hand_edges) + 1) * (len(self.age_edges) + 1)


def featurize(bins: Bins, dn: np.ndarray, prev_high: np.ndarray, hand: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Map per-env features to integer state ids (vectorised)."""
    nd, nh, na = len(bins.dn_edges) + 1, len(bins.hand_edges) + 1, len(bins.age_edges) + 1
    if bins.use_dn:
        b_dn = np.digitize(dn, bins.dn_edges)
        b_prev = prev_high.astype(np.int64)
    else:
        b_dn = np.zeros_like(dn, dtype=np.int64)
        b_prev = np.zeros_like(dn, dtype=np.int64)
    b_hand = np.digitize(hand, bins.hand_edges)
    b_age = np.digitize(age, bins.age_edges, right=True)
    return ((b_dn * 2 + b_prev) * nh + b_hand) * na + b_age


@dataclass
class QConfig:
    alpha: float = 0.1
    gamma_step: float = 0.9995
    eps_start: float = 0.05
    eps_end: float = 0.01
    eps_episodes: int = 150
    q_init: float = 0.0
    """Initial value for KEEP."""
    q_init_switch: float = -1.0
    """Initial value for SWITCH. Pessimistic on purpose: every step costs a little, so an optimistic (0)
    untried action always looks better than a tried one and the greedy policy flips back and forth
    (~50% switching in the first run), which breaks the box-release motion. SWITCH must earn its value."""


class QGate:
    def __init__(self, bins: Bins, qcfg: QConfig, seed: int = 0):
        self.bins = bins
        self.qcfg = qcfg
        self.Q = np.full((bins.n_states, 2), qcfg.q_init, dtype=np.float64)
        self.Q[:, SWITCH] = qcfg.q_init_switch
        self.N = np.zeros((bins.n_states, 2), dtype=np.int64)
        self.episodes = 0
        self.rng = np.random.default_rng(seed)

    def epsilon(self) -> float:
        c = self.qcfg
        frac = min(1.0, self.episodes / max(1, c.eps_episodes))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def act(self, states: np.ndarray, explore: bool) -> np.ndarray:
        q = self.Q[states]
        greedy = np.where(q[:, SWITCH] > q[:, KEEP], SWITCH, KEEP)
        # Unvisited states default to KEEP: with forced switches at plan end this reproduces the shipped
        # policy (which completes the task), whereas always-switching failed in the pilot (0/5 nominal).
        unvisited = (self.N[states].sum(axis=1) == 0)
        greedy = np.where(unvisited, KEEP, greedy)
        if not explore:
            return greedy
        rand = self.rng.random(len(states)) < self.epsilon()
        return np.where(rand, self.rng.integers(0, 2, len(states)), greedy)

    def update(self, s: int, a: int, G: float, steps: int, s_next: int | None) -> float:
        """Semi-MDP TD update. G = sum_i gamma^i r_i over the `steps` executed; s_next None = terminal."""
        target = G
        if s_next is not None:
            target += (self.qcfg.gamma_step**steps) * self.Q[s_next].max()
        td = target - self.Q[s, a]
        self.Q[s, a] += self.qcfg.alpha * td
        self.N[s, a] += 1
        return td

    # ----------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, Q=self.Q, N=self.N, episodes=self.episodes)
        with open(os.path.splitext(path)[0] + ".json", "w") as f:
            json.dump({"bins": asdict(self.bins), "qcfg": asdict(self.qcfg), "episodes": self.episodes}, f, indent=2)

    def load(self, path: str) -> None:
        data = np.load(path)
        assert data["Q"].shape == self.Q.shape, f"Q-table shape mismatch: {data['Q'].shape} vs {self.Q.shape}"
        self.Q = data["Q"]
        self.N = data["N"]
        self.episodes = int(data["episodes"])
