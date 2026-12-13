"""Offline check of SchedContext + GateScheduler (no simulator, fake GR00T). Run from recovery_scheduler/:
    python fake_sched_test.py
Env 0: box moved, recovery drives steps 26..169, hand-back at 170, box lifted at 320.
Env 1: nominal, lifted at 200. Fixed periods 8, 16, 50 and a Q-learner are checked."""

import numpy as np
import torch

from replan_gate.gate_scheduler import GateConfig, GateScheduler
from replan_gate.sched import PERIODS, SchedBins, SchedContext, SchedQ, SchedQConfig


def run(fixed=None, train=False, agent=None, T=400):
    n, H, A = 2, 50, 4
    cfg = GateConfig(mode="qgate", k=8, delay=6, chunk_len=50)
    bins = SchedBins()
    ctx = SchedContext(n, agent, bins, train=train, delay=6, fixed=fixed)
    g = GateScheduler(n, H, A, cfg, decide_fn=ctx.decide)
    ctx.reset()
    switches = {0: [], 1: []}
    frozen_decisions = 0
    for t in range(T):
        ctx.t = t
        ctx.walk = np.array([0.5, 0.5])
        ctx.alive = np.ones(n, dtype=bool)
        before = g.n_switch.clone()
        g.get_action(lambda: torch.randn(n, H, A))
        nlog = len(ctx.log)
        for e in range(n):
            if g.n_switch[e] > before[e]:
                switches[e].append(t)
        # recovery for env 0
        if t == 25:
            ctx.on_recovery_start(np.array([0]))
        if 25 < t < 170 and any(d["env"] == 0 and d["t"] == t for d in ctx.log):
            frozen_decisions += 1
        if t == 169:
            g.reset(torch.tensor([0]))
            ctx.on_handoff(np.array([0]), t + 1)
        if t == 319:
            ctx.on_lift(np.array([0]))
        if t == 199:
            ctx.on_lift(np.array([1]))
        r = np.full(n, -0.001)
        ctx.add_reward(r, 0.9995)
    ctx.terminal(np.ones(n, dtype=bool))
    return ctx, switches, frozen_decisions


for P in PERIODS:
    ctx, sw, fz = run(fixed=P)
    d0 = np.diff([s for s in sw[0] if 170 < s < 320])
    d1 = np.diff([s for s in sw[1] if s < 200])
    post0 = np.diff([s for s in sw[0] if s >= 320])
    print(f"fixed {P:2d}: env0 approach gaps {d0.tolist()} | after lift {post0.tolist()} | env1 gaps {d1.tolist()} | "
          f"decisions while recovery drives: {fz} | n_dec {ctx.n_dec.tolist()}")
    assert fz == 0
    if P < 50:
        assert len(d0) and set(d0.tolist()) == {P}, d0
    assert all(x >= 30 for x in post0.tolist()), post0  # 50-step behaviour after the lift

agent = SchedQ(SchedBins(), SchedQConfig(eps_start=0.5), seed=0)
for ep in range(5):
    ctx, sw, fz = run(train=True, agent=agent)
    agent.episodes += 2
    assert fz == 0
print("Q-learner: updates", ctx.n_updates, "visited states", int((agent.N.sum(1) > 0).sum()), "of", agent.N.shape[0],
      "N per action", agent.N.sum(0).tolist(), "decision log rows", len(ctx.log))
ctx, sw, fz = run(train=False, agent=agent)
print("greedy eval: n_dec", ctx.n_dec.tolist(), "updates", ctx.n_updates)
assert ctx.n_updates == 0
print("ALL OK")
