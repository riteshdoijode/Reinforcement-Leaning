#!/usr/bin/env python3
"""Pass/fail check of a force-shove smoke run (stdlib only, runs on the login node).

    python3 check_shove_smoke.py <eval_dir> [target_m]

Pass = every shoved episode: box 15 cm (+/- 1.5 cm) from its pre-shove position 1 s after onset, the force
loop reported 'settled', and the box stayed on the shelf (z within 2 cm of its rest height) from onset until
the hands first touch it; every nominal episode: no displacement at +0.5 s. Exit code 0 = pass, 1 = fail.
"""

import csv
import math
import os
import sys


def main() -> int:
    d = sys.argv[1]
    target = float(sys.argv[2].lstrip("tp")) if len(sys.argv) > 2 else 0.15  # "tp0.15" = teleport
    eps = list(csv.DictReader(open(os.path.join(d, "episodes.csv"))))
    tr = list(csv.DictReader(open(os.path.join(d, "trace.csv"))))
    ok = True

    def bad(msg):
        nonlocal ok
        ok = False
        print("FAIL", msg)

    pushed = [e for e in eps if e["cond"] == "push"]
    nominal = [e for e in eps if e["cond"] == "nominal"]
    if not pushed or not nominal:
        bad(f"expected nominal and push episodes, got {len(nominal)} / {len(pushed)}")
    for e in pushed:
        r25, r50 = float(e["resid_disp_25_m"]), float(e["resid_disp_50_m"])
        line = (f"push env {e['env']}: +0.5 s {100 * r25:.1f} cm, +1 s {100 * r50:.1f} cm, "
                f"force on {e['shove_steps']} steps, settled {e['shove_settled']}, contact_t {e['contact_t']}")
        print(line)
        if math.isnan(r50) or abs(r50 - target) > 0.015:
            bad(f"env {e['env']}: displacement at +1 s is {100 * r50:.1f} cm, not {100 * target:.0f} +/- 1.5 cm")
        if e.get("push_mode") == "shove" and e["shove_settled"] != "1":
            bad(f"env {e['env']}: force loop did not settle (released by timeout or wrist proximity)")
    for e in nominal:
        if float(e["resid_disp_25_m"]) > 0.005:
            bad(f"nominal env {e['env']}: box moved {100 * float(e['resid_disp_25_m']):.1f} cm without a shove")

    # box stays on the shelf: z near its rest height from onset until first contact (or the end of the trace)
    contact = {e["env"]: int(e["contact_t"]) for e in pushed}
    rows = [r for r in tr if r["cond"] == "push"]
    for env in sorted({r["env"] for r in rows}):
        rr = sorted((r for r in rows if r["env"] == env), key=lambda r: int(r["t"]))
        z0 = next((float(r["box_z"]) for r in rr if int(r["t"]) == 24), None)
        end = contact.get(env, -1)
        seg = [r for r in rr if int(r["t"]) >= 25 and (end < 0 or int(r["t"]) < end)]
        if z0 is None or not seg:
            bad(f"env {env}: no trace rows around the shove")
            continue
        dz = max(abs(float(r["box_z"]) - z0) for r in seg)
        fmax = max(abs(float(r["push_f"])) for r in seg)
        print(f"push env {env}: max |dz| before contact {100 * dz:.2f} cm, peak force {fmax:.2f} N")
        if dz > 0.02:
            bad(f"env {env}: box height changed by {100 * dz:.1f} cm before contact (tipped or fell off)")
    print("SMOKE PASSED" if ok else "SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
