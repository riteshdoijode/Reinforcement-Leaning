"""lerobot-eval + per-query timing. Usage: QLOG=out.jsonl python timed_eval.py <lerobot-eval args>
Logs per episode: n_steps (env steps), n_queries (VLA calls), query time stats (ms, cuda-synced)."""
import json, os, time, torch
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

LOG = os.environ.get("QLOG", "query_log.jsonl")
S = {"ep": -1, "steps": 0, "q": []}

def flush():
    if S["ep"] >= 0 and S["steps"] > 0:
        q = S["q"]
        rec = {"episode": S["ep"], "n_steps": S["steps"], "n_queries": len(q),
               "query_ms_mean": sum(q) / len(q) if q else None,
               "query_ms_max": max(q) if q else None, "query_ms_total": sum(q)}
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")

_reset, _sel, _pred = PI05Policy.reset, PI05Policy.select_action, PI05Policy.predict_action_chunk

def reset(self, *a, **k):
    flush(); S["ep"] += 1; S["steps"] = 0; S["q"] = []
    return _reset(self, *a, **k)

def select_action(self, *a, **k):
    S["steps"] += 1
    return _sel(self, *a, **k)

def predict_action_chunk(self, *a, **k):
    torch.cuda.synchronize(); t = time.perf_counter()
    out = _pred(self, *a, **k)
    torch.cuda.synchronize(); S["q"].append((time.perf_counter() - t) * 1000)
    return out

PI05Policy.reset, PI05Policy.select_action, PI05Policy.predict_action_chunk = reset, select_action, predict_action_chunk

if __name__ == "__main__":
    from lerobot.scripts.lerobot_eval import main
    try:
        main()
    finally:
        flush()
