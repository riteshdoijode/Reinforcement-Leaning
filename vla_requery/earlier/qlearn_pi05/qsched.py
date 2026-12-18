"""Semi-Markov tabular Q-learning scheduler for pi0.5 on MuJoCo LIBERO (Setup B).

At every VLA query the scheduler sees a 27-state summary and picks how many actions h of the
new 50-step chunk to execute before the next query. The policy is loaded ONCE; all episodes run
in this process.

State (3 x 3 x 3 = 27):
  div  : plan divergence of the new chunk vs the unexecuted suffix of the previous chunk
         (0 = no overlap / first query, 1 = low, 2 = high; split at running median or --div_thresh)
  grip : 0 = gripper commanded open, 1 = closed and fingers apart (holding), 2 = closed on nothing
  phase: env step t binned by --t_bins
Reward: +r_success on success, r_timeout on timeout, -c_query per query, -c_step per env step.
Update: Q(s,a) += alpha * (R_seg + gamma^tau * max_a' Q(s',a') - Q(s,a)), tau = steps executed.
Perturbation: once per episode, when the gripper is open and within --trigger_dist of the target
object, the object is shifted horizontally by 1-2 cm (mild) or 2-4 cm (moderate).

Usage (same args as lerobot-eval, plus ours):
  python qsched.py --mode train --out DIR --run_seed 0 --n_episodes 200 \
     --policy.path=lerobot/pi05_libero_finetuned --policy.compile_model=false \
     --env.type=libero --env.task=libero_object --eval.batch_size=1 --output_dir=DIR/lerobot
  python qsched.py --mode eval --q_path DIR/q.npy ...   (greedy learned scheduler)
  python qsched.py --mode eval --fixed_h 8 ...          (fixed-h baseline)
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch

# ---------------------------------------------------------------- our args (rest -> lerobot parser)
ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--mode", choices=["train", "eval"], default="train")
ap.add_argument("--out", required=True)
ap.add_argument("--hs", default="1,4,8,16,50")
ap.add_argument("--fixed_h", type=int, default=0)
ap.add_argument("--q_path", default="")
ap.add_argument("--n_episodes", type=int, default=200)
ap.add_argument("--run_seed", type=int, default=0)
ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--gamma", type=float, default=0.9995)
ap.add_argument("--eps_start", type=float, default=0.3)
ap.add_argument("--eps_end", type=float, default=0.05)
ap.add_argument("--eps_decay_eps", type=int, default=150)
ap.add_argument("--r_success", type=float, default=10.0)
ap.add_argument("--r_timeout", type=float, default=-2.0)
ap.add_argument("--c_query", type=float, default=0.005)
ap.add_argument("--c_step", type=float, default=0.001)
ap.add_argument("--conditions", default="none,mild,moderate")
ap.add_argument("--trigger_dist", type=float, default=0.08)
ap.add_argument("--train_init_states", default="0-24")
ap.add_argument("--eval_init_states", default="25,26,27")
ap.add_argument("--t_bins", default="60,120")
ap.add_argument("--div_window", type=int, default=8)
ap.add_argument("--div_thresh", type=float, default=-1.0, help="<0: running median of observed divergences")
ap.add_argument("--hold_width", type=float, default=0.01, help="finger gap (m) above which closed = holding")
QA, _rest = ap.parse_known_args()
sys.argv = [sys.argv[0]] + _rest

HS = [int(x) for x in QA.hs.split(",")]
T_BINS = [int(x) for x in QA.t_bins.split(",")]
COND_RANGE = {"none": (0.0, 0.0), "mild": (0.01, 0.02), "moderate": (0.02, 0.04)}
N_S, N_A = 27, len(HS)


def parse_ids(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


# ---------------------------------------------------------------- lerobot imports (version tolerant)
from lerobot.configs import parser  # noqa: E402
from lerobot.configs.eval import EvalPipelineConfig  # noqa: E402
from lerobot.envs import make_env, make_env_pre_post_processors  # noqa: E402
from lerobot.policies import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.utils.constants import ACTION  # noqa: E402
from lerobot.utils.random_utils import set_seed  # noqa: E402

try:
    from lerobot.envs import preprocess_observation
except ImportError:
    preprocess_observation = None
try:
    from lerobot.envs.utils import prepare_canonical_observation
except ImportError:
    prepare_canonical_observation = None
try:
    from lerobot.processor import policy_output_to_transition, transition_to_policy_action
except ImportError:
    policy_output_to_transition = transition_to_policy_action = lambda x: x
try:
    from lerobot.processor import bind_relative_anchor
except ImportError:
    bind_relative_anchor = None
try:
    from lerobot.sim.integrations.libero import LiberoEnv
except ImportError:
    from lerobot.envs.libero import LiberoEnv
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402

# ---------------------------------------------------------------- patches: env registry + query hook
REG = {"env": None, "init_override": None, "grip": None, "eef": None}
_orig_reset, _orig_fmt = LiberoEnv.reset, LiberoEnv._format_raw_obs


def _reset(self, *a, **k):
    if REG["init_override"] is not None:
        self.init_state_id = REG["init_override"]
    REG["env"] = self
    return _orig_reset(self, *a, **k)


def _fmt(self, raw_obs):
    REG["grip"] = raw_obs.get("robot0_gripper_qpos")
    REG["eef"] = raw_obs.get("robot0_eef_pos")
    return _orig_fmt(self, raw_obs)


LiberoEnv.reset, LiberoEnv._format_raw_obs = _reset, _fmt

QSTAT = {"new": False, "chunk": None, "ms": []}
_orig_pred = PI05Policy.predict_action_chunk


def _pred(self, *a, **k):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _orig_pred(self, *a, **k)
    torch.cuda.synchronize()
    QSTAT["ms"].append((time.perf_counter() - t0) * 1000)
    QSTAT["new"] = True
    QSTAT["chunk"] = out[0].float().cpu().numpy()  # (chunk, action_dim), normalized space
    return out


PI05Policy.predict_action_chunk = _pred


# ---------------------------------------------------------------- perturbation helpers
def _problem_env():
    e = REG["env"]
    return e._env.env  # OffScreenRenderEnv -> LIBERO problem env


def target_object():
    le = _problem_env()
    for name in list(getattr(le, "obj_of_interest", [])):
        obj = le.objects_dict.get(name) if hasattr(le, "objects_dict") else None
        if obj is not None and getattr(obj, "joints", None):
            bid = le.obj_body_id[name] if hasattr(le, "obj_body_id") else le.sim.model.body_name2id(obj.root_body)
            return name, obj, bid
    return None, None, None


def obj_pos(bid):
    return np.array(_problem_env().sim.data.body_xpos[bid])


def displace(obj, dist, rng):
    sim = _problem_env().sim
    j = obj.joints[-1]
    q = np.array(sim.data.get_joint_qpos(j), dtype=float)
    ang = rng.uniform(0, 2 * np.pi)
    q[0] += dist * np.cos(ang)
    q[1] += dist * np.sin(ang)
    sim.data.set_joint_qpos(j, q)
    try:
        sim.data.set_joint_qvel(j, np.zeros(6))
    except Exception:
        pass
    sim.forward()
    return float(ang)


# ---------------------------------------------------------------- scheduler
class Sched:
    def __init__(self, out):
        self.out = out
        self.Q = np.zeros((N_S, N_A))
        self.N = np.zeros((N_S, N_A), dtype=int)
        self.divs = []
        self.ep = 0
        self.fixed_thresh = QA.div_thresh if QA.div_thresh > 0 else None
        if QA.mode == "train" and os.path.exists(f"{out}/q.npy"):
            self.load(out)
            logging.info(f"RESUME from episode {self.ep}")
        if QA.mode == "eval" and QA.q_path:
            self.load(os.path.dirname(QA.q_path))
            self.fixed_thresh = self.thresh()  # freeze

    def thresh(self):
        if self.fixed_thresh is not None:
            return self.fixed_thresh
        return float(np.median(self.divs)) if len(self.divs) >= 20 else 0.1

    def state(self, div, grip_cmd_close, t):
        if div is None:
            d = 0
        else:
            d = 1 if div <= self.thresh() else 2
        g = 0
        if grip_cmd_close:
            q = REG["grip"]
            width = float(q[0] - q[1]) if q is not None else 0.0
            g = 1 if width > QA.hold_width else 2
        p = int(np.searchsorted(T_BINS, t, side="right"))
        return d * 9 + g * 3 + min(p, 2), (d, g, min(p, 2))

    def eps(self):
        f = min(1.0, self.ep / max(1, QA.eps_decay_eps))
        return QA.eps_start + f * (QA.eps_end - QA.eps_start)

    def act(self, s, rng, explore):
        if QA.fixed_h:
            return HS.index(QA.fixed_h) if QA.fixed_h in HS else -1
        if explore and rng.random() < self.eps():
            return int(rng.integers(N_A))
        qs = self.Q[s]
        return int(rng.choice(np.flatnonzero(qs == qs.max())))

    def update(self, seg, s_next):
        s, a = seg["s"], seg["a"]
        target = seg["R"] + (0.0 if s_next is None else QA.gamma ** seg["tau"] * self.Q[s_next].max())
        self.Q[s, a] += QA.alpha * (target - self.Q[s, a])
        self.N[s, a] += 1

    def save(self):
        np.save(f"{self.out}/q.npy", self.Q)
        np.save(f"{self.out}/n.npy", self.N)
        json.dump({"ep": self.ep, "divs": self.divs, "thresh": self.thresh(), "hs": HS, "t_bins": T_BINS,
                   "args": vars(QA)}, open(f"{self.out}/meta.json", "w"))

    def load(self, d):
        self.Q = np.load(f"{d}/q.npy")
        self.N = np.load(f"{d}/n.npy")
        m = json.load(open(f"{d}/meta.json"))
        self.ep, self.divs = m["ep"], m["divs"]
        assert m["hs"] == HS, f"Q was trained with hs={m['hs']}, now {HS}"


def divergence(prev, k, new):
    if prev is None:
        return None
    m = min(QA.div_window, prev.shape[0] - k, new.shape[0])
    if m <= 0:
        return None
    return float(np.linalg.norm(new[:m, :6] - prev[k:k + m, :6], axis=1).mean())


def parse_success(info, n=1):
    if "final_info" in info:
        fi = info["final_info"]
        if isinstance(fi, dict):
            v = fi.get("is_success", False)
            return bool(np.any(v))
        return any(isinstance(x, dict) and x.get("is_success") for x in fi)
    if "is_success" in info:
        return bool(np.any(info["is_success"]))
    return False


def get_queue(policy):
    for name in ("_action_queue",):
        q = getattr(policy, name, None)
        if q is not None:
            return q
    qs = getattr(policy, "_queues", {})
    if ACTION in qs:
        return qs[ACTION]
    raise RuntimeError("cannot find the policy action queue")


# ---------------------------------------------------------------- one episode
def run_episode(ctx, sched, task_id, init_state, cond, rng, ep_seed, explore):
    venv, policy, env_pre, env_post, pre, post = ctx
    REG["init_override"] = init_state
    policy.reset()
    pre.reset()
    post.reset()
    obs, info = venv.reset(seed=[ep_seed])
    if bind_relative_anchor is not None:
        bind_relative_anchor(policy, pre)
    canon = venv.metadata.get("canonical_observations", False) and prepare_canonical_observation is not None
    prep = prepare_canonical_observation if canon else preprocess_observation
    max_steps = int(venv.call("_max_episode_steps")[0])
    QSTAT["ms"] = []

    tname, tobj, tbid = (None, None, None)
    pert = {"cond": cond, "done": cond == "none", "t": None, "dist": 0.0, "err": None}
    if not pert["done"]:
        try:
            tname, tobj, tbid = target_object()
            if tobj is None:
                raise RuntimeError("no movable object of interest")
        except Exception as e:  # noqa: BLE001
            pert.update(done=True, err=repr(e))
            logging.warning(f"perturbation disabled this episode: {e!r}")

    t, success, timeout, ret = 0, False, False, 0.0
    seg, prev_chunk, k_exec, grip_close = None, None, 0, False
    decisions = []
    while t < max_steps:
        o = prep(obs)
        try:
            o["task"] = list(venv.call("task_description"))
        except Exception:  # noqa: BLE001
            o["task"] = [""]
        o = env_pre(o)
        o = pre(o)
        QSTAT["new"] = False
        with torch.inference_mode():
            a = transition_to_policy_action(policy_output_to_transition(policy.select_action(o)))
        if QSTAT["new"]:  # decision point (a fresh chunk was just predicted)
            chunk = QSTAT["chunk"]
            div = divergence(prev_chunk, k_exec, chunk)
            s, sb = sched.state(div, grip_close, t)
            if seg is not None and explore:
                sched.update(seg, s)
            ai = sched.act(s, rng, explore)
            h = HS[ai] if ai >= 0 else QA.fixed_h
            q = get_queue(policy)
            while len(q) > h - 1:
                q.pop()
            if div is not None and explore and sched.fixed_thresh is None:
                sched.divs.append(div)
            decisions.append([t, s, h, None if div is None else round(div, 4)])
            seg = {"s": s, "a": ai, "R": -QA.c_query, "tau": 0}
            ret -= QA.c_query
            prev_chunk, k_exec = chunk, 0
        a = post(a)
        a = env_post({ACTION: a})[ACTION]
        an = a.to("cpu").numpy()
        obs, r, term, trunc, info = venv.step(an)
        t += 1
        k_exec += 1
        grip_close = bool(an[0, -1] > 0)
        success = parse_success(info) or (bool(term[0]) and REG["env"]._env.check_success())
        ended = bool(term[0] or trunc[0]) or success or t >= max_steps
        rs = -QA.c_step
        if success:
            rs += QA.r_success
        elif ended:
            timeout = True
            rs += QA.r_timeout
        seg["R"] += QA.gamma ** seg["tau"] * rs
        seg["tau"] += 1
        ret += rs
        # perturbation trigger: once, gripper open, eef within trigger_dist of the object
        if not pert["done"] and not grip_close and REG["eef"] is not None:
            try:
                if np.linalg.norm(obj_pos(tbid) - np.asarray(REG["eef"])) < QA.trigger_dist:
                    lo, hi = COND_RANGE[cond]
                    dist = float(rng.uniform(lo, hi))
                    displace(tobj, dist, rng)
                    pert.update(done=True, t=t, dist=round(dist, 4))
            except Exception as e:  # noqa: BLE001
                pert.update(done=True, err=repr(e))
                logging.warning(f"perturbation failed: {e!r}")
        if ended:
            break
    if seg is not None and explore:
        sched.update(seg, None)
    hist = {str(h): sum(1 for d in decisions if d[2] == h) for h in HS}
    return {"task": task_id, "init": init_state, "cond": cond, "success": bool(success),
            "timeout": timeout, "steps": t, "n_queries": len(QSTAT["ms"]),
            "query_ms_total": round(sum(QSTAT["ms"]), 1),
            "query_ms_mean": round(float(np.mean(QSTAT["ms"])), 1) if QSTAT["ms"] else None,
            "return": round(ret, 4), "h_hist": hist, "perturb": pert, "obj": tname, "decisions": decisions}


# ---------------------------------------------------------------- main
@parser.wrap()
def main(cfg: EvalPipelineConfig):
    os.makedirs(QA.out, exist_ok=True)
    set_seed(cfg.seed if cfg.seed is not None else 1000)
    torch.backends.cudnn.benchmark = True
    if hasattr(cfg.policy, "compile_model"):
        cfg.policy.compile_model = False
    cfg.policy.n_action_steps = cfg.policy.chunk_size  # we truncate the queue ourselves
    assert max(HS) <= cfg.policy.chunk_size, f"h must be <= chunk_size {cfg.policy.chunk_size}"

    envs = make_env(cfg.env, n_envs=1, use_async_envs=False)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
    suite = next(iter(envs))
    task_ids = sorted(envs[suite].keys())
    first = envs[suite][task_ids[0]]
    desc = getattr(first, "descriptor", None)
    if desc is not None:
        try:
            from lerobot.envs.factory import descriptor_features
            cfg.env.features = descriptor_features(desc)
        except Exception as e:  # noqa: BLE001
            logging.warning(f"descriptor_features failed: {e!r}")

    t0 = time.time()
    policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg.policy, pretrained_path=cfg.policy.pretrained_path,
        pretrained_revision=getattr(cfg.policy, "pretrained_revision", None),
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                "rename_observations_processor": {"rename_map": cfg.rename_map}})
    logging.info(f"policy loaded in {time.time() - t0:.0f}s; suite={suite} tasks={task_ids} HS={HS}")

    sched = Sched(QA.out)
    conds = QA.conditions.split(",")
    log_name = "train_log.jsonl" if QA.mode == "train" else "eval_log.jsonl"
    logf = open(f"{QA.out}/{log_name}", "a")

    if QA.mode == "train":
        init_pool = parse_ids(QA.train_init_states)
        jobs = []
        for ep in range(sched.ep, QA.n_episodes):
            rng = np.random.default_rng(QA.run_seed * 100003 + ep)
            jobs.append((ep, int(rng.choice(task_ids)), int(rng.choice(init_pool)), str(rng.choice(conds)), rng))
    else:
        jobs, ep = [], 0
        for c in conds:
            for tid in task_ids:
                for ini in parse_ids(QA.eval_init_states):
                    jobs.append((ep, tid, ini, c, np.random.default_rng(QA.run_seed * 100003 + ep)))
                    ep += 1
        done = set()
        if os.path.exists(f"{QA.out}/{log_name}"):
            done = {json.loads(line)["ep"] for line in open(f"{QA.out}/{log_name}")}
        jobs = [j for j in jobs if j[0] not in done]

    with torch.no_grad():
        for ep, tid, ini, cond, rng in jobs:
            ctx = (envs[suite][tid], policy, env_pre, env_post, pre, post)
            te = time.time()
            eps_now = sched.eps() if QA.mode == "train" and not QA.fixed_h else 0.0
            rec = run_episode(ctx, sched, tid, ini, cond, rng, ep_seed=QA.run_seed * 100003 + ep,
                              explore=(QA.mode == "train" and not QA.fixed_h))
            rec.update(ep=ep, eps=round(eps_now, 4), wall_s=round(time.time() - te, 1),
                       div_thresh=round(sched.thresh(), 4))
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if QA.mode == "train":
                sched.ep = ep + 1
                sched.save()
            logging.info(f"ep {ep} task {tid} init {ini} {cond:8s} succ={rec['success']} steps={rec['steps']} "
                         f"queries={rec['n_queries']} h={rec['h_hist']} pert={rec['perturb']} "
                         f"{rec['wall_s']}s")
    logf.close()


if __name__ == "__main__":
    try:
        from lerobot.utils.utils import init_logging
        init_logging()
    except Exception:  # noqa: BLE001
        logging.basicConfig(level=logging.INFO)
    try:
        from lerobot.utils.import_utils import register_third_party_plugins
        register_third_party_plugins()
    except Exception:  # noqa: BLE001
        pass
    main()
