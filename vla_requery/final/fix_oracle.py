"""Fix: the observation used by a query at the push step was rendered BEFORE the push
(displace() runs after venv.step), so oracle tau=0 re-planned blind and then reset the
query grid (first query that SEES the push came ~h steps later). Apply in-place to
rtc_eval.py / tc_rho.py / fit_sr.py in the given directory. Idempotent."""
import sys, os
D = sys.argv[1] if len(sys.argv) > 1 else "."
E = {
    "rtc_eval.py": [("trig_t = t + QA.oracle_tau\n",
                     "trig_t = t + max(QA.oracle_tau, 1)  # obs of step t predates the push\n")],
    "tc_rho.py": [("nq = [q for q in qs if q >= p]", "nq = [q for q in qs if q > p]  # query at p sees pre-push obs")],
    "fit_sr.py": [("nxt = [q for q in qs if q >= p]", "nxt = [q for q in qs if q > p]  # query at p sees pre-push obs"),
                  ("trig = p + tau\n", "trig = p + max(tau, 1)\n"),
                  ("(first query time q >= push time p)", "(first query time q > push time p; obs at p predates the push)")],
}
for f, reps in E.items():
    p = os.path.join(D, f); s = open(p).read()
    for a, b in reps:
        if b in s: print(f"{f}: already fixed"); continue
        if a not in s: sys.exit(f"{f}: pattern not found: {a.strip()}")
        s = s.replace(a, b); print(f"{f}: fixed")
    open(p, "w").write(s)
