"""Unit tests for the parts that don't need Isaac Sim: GateScheduler, Q-learning, analysis helpers.

  cd G1_replanning_project/code && python -m pytest -q tests
"""

import json
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from replan_gate.analyze import auc_mann_whitney, wilson  # noqa: E402
from replan_gate.gate_scheduler import GateConfig, GateScheduler  # noqa: E402
from replan_gate.qlearn import SWITCH, Bins, QConfig, QGate, featurize  # noqa: E402

N, H, A = 3, 50, 5


class FakeVLA:
    """Chunk whose action at absolute step s equals base + s (plus an optional offset from `jump_at`)."""

    def __init__(self, jump_at=None, jump=0.0):
        self.t = 0
        self.calls = []
        self.jump_at, self.jump = jump_at, jump

    def __call__(self):
        self.calls.append(self.t)
        steps = torch.arange(self.t, self.t + H, dtype=torch.float32)
        chunk = steps.view(1, H, 1).expand(N, H, A).clone()
        if self.jump_at is not None and self.t >= self.jump_at:
            chunk += self.jump
        return chunk


def run(mode, steps=40, k=4, delay=4, vla=None, **kw):
    vla = vla or FakeVLA()
    cfg = GateConfig(mode=mode, k=k, delay=delay, chunk_len=H, **kw)
    g = GateScheduler(N, H, A, cfg)
    acts = []
    for t in range(steps):
        vla.t = t
        acts.append(g.get_action(vla)[0, 0].item())
    return g, vla, acts


def test_chunk_mode_matches_stock_scheduler():
    g, vla, acts = run("chunk", steps=120)
    assert vla.calls == [0, 50, 100]
    # each chunk starts at its own query time, so the executed action equals the step index
    assert acts == [float(t) for t in range(120)]


def test_always_mode_timeline_and_alignment():
    g, vla, acts = run("always", steps=30, k=4, delay=4)
    # boot fetch at t=0, then scheduled queries at 4, 8, ... (the t=0 boot covers the t=0 schedule)
    assert vla.calls[:4] == [0, 4, 8, 12]
    # Plans are time-consistent, so switching never changes the executed value: action == step.
    assert acts == [float(t) for t in range(30)]
    # identical plans -> d_n == 0 at every release
    assert all(r["dn"] == 0.0 for r in g.release_log)
    # releases happen `delay` steps after each query
    assert [r["t"] for r in g.release_log if r["env"] == 0][:3] == [8, 12, 16]


def test_dn_detects_offset_and_switch_uses_new_plan():
    vla = FakeVLA(jump_at=12, jump=10.0)
    g, _, acts = run("always", steps=30, k=4, delay=4, vla=vla)
    rel = [r for r in g.release_log if r["env"] == 0]
    by_t = {r["t"]: r["dn"] for r in rel}
    assert by_t[12] == 0.0  # plan from t=8, no jump yet
    assert by_t[16] == pytest.approx(10.0)  # plan queried at t=12 differs by 10 in every channel
    # after the switch at t=16 the executed action jumps by 10
    assert acts[15] == 15.0 and acts[16] == 26.0


def test_threshold_keeps_plan_until_age_limit():
    g, vla, acts = run("threshold", steps=60, k=4, delay=4, dn_threshold=1.0, max_age=24)
    sw = [r for r in g.release_log if r["env"] == 0 and r["switched"]]
    assert sw, "should switch once the plan gets old"
    assert all(r["age"] > 24 or r["forced"] for r in sw)


def test_forced_switch_before_plan_runs_out():
    g, vla, acts = run("threshold", steps=200, k=4, delay=4, dn_threshold=1e9, max_age=10**6)
    assert all(0 <= int(i) < H for i in g.idx)
    assert any(r["forced"] for r in g.release_log)
    assert acts == [float(t) for t in range(200)]


def test_crossfade_is_continuous():
    vla = FakeVLA(jump_at=12, jump=10.0)
    g, _, acts = run("crossfade", steps=40, k=4, delay=4, vla=vla, crossfade_len=8)
    d = np.diff(acts)
    assert d.max() < 3.0, f"crossfade should spread the jump, max step {d.max()}"


def test_qgate_decide_fn_is_called_and_respected():
    seen = []

    def decide(dn, age, forced, due):
        seen.append(int(due.sum()))
        return torch.zeros_like(due)  # always KEEP (forced still switches)

    vla = FakeVLA()
    cfg = GateConfig(mode="qgate", k=4, delay=4, chunk_len=H)
    g = GateScheduler(N, H, A, cfg, decide_fn=decide)
    for t in range(120):
        vla.t = t
        g.get_action(vla)
    assert seen and all(s == N for s in seen)
    assert all((not r["switched"]) or r["forced"] for r in g.release_log)


def test_reset_rebootstraps_env():
    vla = FakeVLA()
    g, _, _ = run("always", steps=10, vla=vla)
    g.reset(torch.tensor([1]))
    assert not bool(g.cur_valid[1]) and bool(g.cur_valid[0])
    n_before = len(vla.calls)
    vla.t = 10
    g.get_action(vla)
    assert len(vla.calls) == n_before + 1


def test_qlearning_update_matches_hand_computation():
    bins = Bins()
    agent = QGate(bins, QConfig(alpha=0.5, gamma_step=0.9))
    assert agent.act(np.array([0, 5]), explore=False).tolist() == [0, 0], "untrained gate must KEEP"
    agent.Q[3, SWITCH] = 1.0
    agent.Q[7] = [2.0, 4.0]
    td = agent.update(3, SWITCH, G=0.5, steps=2, s_next=7)
    target = 0.5 + 0.9**2 * 4.0
    assert td == pytest.approx(target - 1.0)
    assert agent.Q[3, SWITCH] == pytest.approx(1.0 + 0.5 * (target - 1.0))
    agent.update(3, SWITCH, G=-3.0, steps=1, s_next=None)  # terminal: no bootstrap


def test_featurize_range_and_ablation():
    bins = Bins(dn_edges=(1, 2, 3))
    s = featurize(bins, np.array([0.0, 5.0]), np.array([False, True]), np.array([0.0, 1.0]), np.array([0, 100]))
    assert s.min() >= 0 and s.max() < bins.n_states
    nodn = Bins(dn_edges=(1, 2, 3), use_dn=False)
    s2 = featurize(nodn, np.array([0.0, 5.0]), np.array([False, True]), np.array([0.5, 0.5]), np.array([5, 5]))
    assert s2[0] == s2[1], "phase-only ablation must ignore d_n"


def test_analysis_helpers():
    assert auc_mann_whitney(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auc_mann_whitney(np.array([1.0]), np.array([1.0])) == 0.5
    p, lo, hi = wilson(5, 10)
    assert p == 0.5 and lo < 0.5 < hi


def test_save_load(tmp_path):
    a = QGate(Bins(), QConfig())
    a.Q[0, 1] = 3.0
    a.episodes = 7
    path = str(tmp_path / "q.npz")
    a.save(path)
    b = QGate(Bins(), QConfig())
    b.load(path)
    assert b.Q[0, 1] == 3.0 and b.episodes == 7
    assert json.load(open(str(tmp_path / "q.json")))["episodes"] == 7
