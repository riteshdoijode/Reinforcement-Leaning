"""Print what each trained scheduler learned (needs numpy; run on the cluster with the GR00T venv python):
    python -I dump_q.py out/train_A/qtable.npz [...]
For every visited state: visits per period, Q-values, and the greedy period (unvisited states -> 50)."""

import sys

import numpy as np

DN = ["dn<p50", "dn p50-90", "dn p90-99", "dn>p99"]
WALK = ["standing", "slow", "walking"]
TIME = ["<1s", "1-3s", ">3s"]
P = (8, 16, 50)

for path in sys.argv[1:]:
    d = np.load(path)
    Q, N, ep = d["Q"], d["N"], int(d["episodes"])
    print(f"== {path}: {ep} episodes, {int(N.sum())} updates, {int((N.sum(1) > 0).sum())}/{len(N)} states visited; "
          f"updates per period 8/16/50 = {N.sum(0).tolist()}")
    greedy = []
    for s in range(len(N)):
        if N[s].sum() == 0:
            greedy.append(50)
            continue
        best = np.flatnonzero(Q[s] >= Q[s].max() - 1e-12)
        g = 50 if 2 in best else P[int(best[0])]
        greedy.append(g)
        i_dn, rem = divmod(s, 9)
        i_w, i_t = divmod(rem, 3)
        print(f"  {DN[i_dn]:10s} {WALK[i_w]:8s} {TIME[i_t]:5s} N={N[s].tolist()} Q={np.round(Q[s], 2).tolist()} -> {g}")
    vis = N.sum(1)
    w = {p: int(vis[[i for i, g in enumerate(greedy) if g == p]].sum()) for p in P}
    print(f"  greedy period weighted by visits: {w}")
