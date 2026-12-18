# Print greedy Q policy per λ/seed. State order: div bin (lo/mid/hi) x gripper (open/closed) x time (<60,<120,>=120 steps).
# Each state -> F (interval d, re-query ASAP) / M (16) / S (24) / ? (tie or never visited). Also max |Q| gap.
import json, glob, os, numpy as np
for p in sorted(glob.glob("qtrain/**/q.json", recursive=True)):
    Q = np.array(json.load(open(p))["Q"]); s = ""
    for b in range(3):
        for g in range(2):
            for t in range(3):
                q = Q[b, g, t]; s += "?" if (q == q.max()).sum() > 1 else "FMS"[int(q.argmax())]
            s += " "
        s += "| "
    print(f"{os.path.dirname(p):26s} {s}")
print("format: [div lo: grip-open t0t1t2, grip-closed t0t1t2] | [div mid ...] | [div hi ...]")
