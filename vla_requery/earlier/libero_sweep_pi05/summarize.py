import json, glob, os, statistics as st
print(f"{'h':>3} {'succ%':>6} {'eps':>4} {'steps/ep':>8} {'queries/ep':>10} {'ms/query':>8} {'GPU-s/ep':>8} {'wall s/ep':>9}")
for d in sorted(glob.glob(os.path.expandvars("$SCRATCH/sweep_h/h*")), key=lambda p: int(p.split("/h")[-1])):
    h = d.split("/h")[-1]
    try: ag = json.load(open(f"{d}/eval/eval_info.json"))["overall"]
    except Exception as e: print(f"{h:>3}  (no eval_info yet: {type(e).__name__})"); continue
    q = [json.loads(l) for l in open(f"{d}/query_log.jsonl")] if os.path.exists(f"{d}/query_log.jsonl") else []
    m = lambda k: st.mean(r[k] for r in q if r[k] is not None) if q else float("nan")
    print(f"{h:>3} {ag['pc_success']:6.1f} {ag['n_episodes']:4d} {m('n_steps'):8.1f} {m('n_queries'):10.1f} "
          f"{m('query_ms_mean'):8.1f} {m('query_ms_total')/1000:8.2f} {ag.get('eval_ep_s', float('nan')):9.1f}")
