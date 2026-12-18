"""Latency-realistic closed-loop evaluation of SmolVLA on MuJoCo LIBERO: fixed-h vs RTC.

The simulator does NOT pause for inference. Each query's GPU time is measured (cuda-synchronized)
and converted to d = ceil(ms / dt_ms) env steps (dt = 50 ms at 20 Hz), or d is fixed with
--delay fixed:N to emulate a slower onboard GPU. During those d steps the simulation keeps stepping:

  sync  : robot HOLDS (zero delta pose, same gripper) for d steps, then runs the new chunk from
          index 0 for h steps, then queries again.            (classic blocking chunking, h=50 = baseline)
  async : robot keeps executing the old chunk for d steps, then switches to the new chunk at index d
          (the first d actions are stale). Queries every s = max(h, d) steps. No RTC = naive async.
  rtc   : like async, but the new chunk is generated with Real-Time Chunking guidance
          (LeRobot RTCProcessor): prev_chunk_left_over = unexecuted part of the old chunk,
          inference_delay = estimated d. Queries every s = max(h, d) steps (h=0 -> s=d, max rate).

Push conditions (reused from qsched.py): once per episode, when the gripper is open and the eef is
within --trigger_dist of the target object, the object is shifted 1-2 cm (mild) / 2-4 cm (moderate).

Per episode we log: success, steps, queries, GPU ms, delays, hold (idle) steps, starve steps,
action jump at chunk switches, mean |delta action|, and plan divergence (new chunk vs overlapping
part of the old one) for a later scheduler.

Usage (lerobot-eval args + ours):
  python rtc_eval.py --method rtc --h 8 --delay measured --out DIR \
    --policy.path=lerobot/smolvla_libero --policy.device=cuda \
    --env.type=libero --env.task=libero_object --eval.batch_size=1 --eval.n_episodes=1 \
    --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
    --output_dir=DIR/lerobot
"""
import argparse
import inspect
import json
import logging
import math
import os
import sys
import time

import numpy as np
import torch

# ---------------------------------------------------------------- our args (rest -> lerobot parser)
ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--method", choices=["sync", "async", "rtc"], required=True)
ap.add_argument("--res", type=int, default=256, help="LIBERO camera resolution (px). smolvla_libero was trained at 256; LeRobot 56d1c5b env default is 360")
ap.add_argument("--h", type=int, default=8, help="steps between queries (sync: executed actions per chunk)")
ap.add_argument("--delay", default="measured", help="measured | fixed:N (N env steps) | zero")
ap.add_argument("--dt_ms", type=float, default=50.0, help="control period (LIBERO 20 Hz)")
ap.add_argument("--out", required=True)
ap.add_argument("--run_seed", type=int, default=777)
ap.add_argument("--conditions", default="none,mild,moderate")
ap.add_argument("--init_states", default="25,26,27")
ap.add_argument("--task_ids", default="", help="subset, e.g. 0-4; empty = all tasks of the suite")
ap.add_argument("--max_eps", type=int, default=0, help=">0: stop after this many episodes (smoke test)")
ap.add_argument("--trigger_dist", type=float, default=0.08)
ap.add_argument("--rtc_horizon", type=int, default=0, help="RTC soft-mask end; 0 = length of the leftover")
ap.add_argument("--rtc_max_w", type=float, default=10.0)
ap.add_argument("--rtc_schedule", default="EXP", help="ZEROS|ONES|LINEAR|EXP")
ap.add_argument("--div_window", type=int, default=8)
ap.add_argument("--adapt_thr", type=float, default=0.0,
                help=">0: rule-based adaptive query interval (async/rtc). After each query: if plan divergence "
                     "> thr (or unknown) next query after s_fast steps, else after s_slow steps")
ap.add_argument("--s_fast", type=int, default=0, help="adaptive: fast interval (0 -> d, i.e. re-query at once)")
ap.add_argument("--s_slow", type=int, default=16, help="adaptive: slow interval")
# tabular semi-Markov Q-learning scheduler on top of RTC/async (decides the next query interval)
ap.add_argument("--oracle_tau", type=int, default=-1,
                help=">=0: oracle push detector. Force one extra query tau steps after the push (sim knows the push time). -1 = off")
ap.add_argument("--rand_trigger", type=int, default=0,
                help="1: control. In pushed episodes, force one extra query at a random step U[rand_lo, rand_hi] (same count as oracle, no information)")
ap.add_argument("--oracle_miss", type=float, default=0.0,
                help="degraded oracle: probability that the push is NOT detected (own rng)")
ap.add_argument("--fa_rate", type=float, default=0.0,
                help="false alarms: per-step probability of a spurious extra query trigger (own rng, whole episode)")
ap.add_argument("--fd_k", type=float, default=0.0,
                help=">0: frame-difference sensor. Trigger an extra query when the mean |frame_t - frame_t-1| of the "
                     "main camera (64x64 gray) exceeds running mean + k*std of earlier steps of the episode")
ap.add_argument("--pt_sigma", type=float, default=0.0,
                help=">0: noisy object pose tracker. Each step (same time as the camera frame) measures the target "
                     "object xy + N(0, sigma^2) [m]; trigger an extra query when the measurement deviates more than "
                     "--pt_thr from the mean of the previous --pt_win measurements")
ap.add_argument("--pt_thr", type=float, default=0.03)
ap.add_argument("--pt_win", type=int, default=5)
ap.add_argument("--lidar_sigma", type=float, default=0.0,
                help=">0: three planar 2D LiDARs (MuJoCo ray casting, mj_ray) around the workspace, scan plane "
                     "1.5 cm above the target object's start height, range noise N(0, sigma^2) [m]. The sensor does "
                     "NOT know which object moved: trigger an extra query when >= --lidar_m rays change by more than "
                     "--lidar_thr vs the median of the previous --pt_win scans (robot arm crossing the plane = false alarm)")
ap.add_argument("--lidar_thr", type=float, default=0.03)
ap.add_argument("--lidar_m", type=int, default=3)
ap.add_argument("--lidar_rays", type=int, default=48, help="rays per scanner (fan +-35 deg)")
ap.add_argument("--lidar_radius", type=float, default=0.45, help="scanner distance from the target's start xy [m]")
ap.add_argument("--fd_gap", type=int, default=8, help="min steps between two sensor/false-alarm triggered queries")
ap.add_argument("--fd_warm", type=int, default=10, help="sensor off for the first steps (running stats warm-up)")
ap.add_argument("--rand_lo", type=int, default=10)
ap.add_argument("--rand_hi", type=int, default=150)
ap.add_argument("--q_mode", default="", choices=["", "train", "eval"])
ap.add_argument("--q_path", default="", help="Q table json (train: saved after every episode; eval: loaded)")
ap.add_argument("--q_eps", type=int, default=200, help="train: number of training episodes")
ap.add_argument("--q_train_inits", default="0-24")
ap.add_argument("--q_actions", default="0,16,24", help="query intervals, applied as max(a, d) (0 -> d). 8 was dropped: with measured d~11, 8 == d")
ap.add_argument("--q_div_bins", default="0.05,0.15", help="2 thresholds -> 3 divergence bins (unknown -> top bin)")
ap.add_argument("--q_lam", type=float, default=0.1, help="cost per query")
ap.add_argument("--q_rsucc", type=float, default=10.0)
ap.add_argument("--q_alpha", type=float, default=0.1)
ap.add_argument("--q_gamma", type=float, default=0.999, help="per env step")
ap.add_argument("--q_eps_start", type=float, default=0.3)
ap.add_argument("--q_eps_end", type=float, default=0.05)
QA, _rest = ap.parse_known_args()
if QA.res > 0 and not any(x.startswith("--env.observation_height") for x in _rest):
    _rest += [f"--env.observation_height={QA.res}", f"--env.observation_width={QA.res}"]
sys.argv = [sys.argv[0]] + _rest
COND_RANGE = {"none": (0.0, 0.0), "mild": (0.01, 0.02), "moderate": (0.02, 0.04),
              "strong": (0.04, 0.08)}  # strong: positive-case test (use with --trigger_dist 0.03)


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
    from lerobot.envs.utils import preprocess_observation
try:
    from lerobot.envs.utils import prepare_canonical_observation
except ImportError:
    prepare_canonical_observation = None
try:
    from lerobot.processor import policy_output_to_transition, transition_to_policy_action
except ImportError:
    policy_output_to_transition = transition_to_policy_action = lambda x: x
try:
    from lerobot.sim.integrations.libero import LiberoEnv
except ImportError:
    from lerobot.envs.libero import LiberoEnv
from lerobot.policies.rtc.configuration_rtc import RTCConfig  # noqa: E402

try:
    from lerobot.configs import RTCAttentionSchedule
except ImportError:
    from lerobot.configs.types import RTCAttentionSchedule

# ---------------------------------------------------------------- patches: env registry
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


# ---------------------------------------------------------------- perturbation helpers (from qsched.py)
def _problem_env():
    return REG["env"]._env.env


def target_object():
    le = _problem_env()
    for name in list(getattr(le, "obj_of_interest", [])):
        obj = le.objects_dict.get(name) if hasattr(le, "objects_dict") else None
        if obj is not None and getattr(obj, "joints", None):
            bid = le.obj_body_id[name] if hasattr(le, "obj_body_id") else le.sim.model.body_name2id(obj.root_body)
            return name, obj, bid
    return None, None, None


class Lidar:
    """3 planar LiDARs at 0/120/240 deg around c (target start xy), facing c, fan +-35 deg, max range 2 m."""
    def __init__(self, c, z):
        import mujoco
        self.mj = mujoco
        sim = _problem_env().sim
        self.m = getattr(sim.model, "_model", sim.model)
        self.d = getattr(sim.data, "_data", sim.data)
        self.rays = []
        for k in range(3):
            ph = 2 * np.pi * k / 3
            o = np.array([c[0] + QA.lidar_radius * np.cos(ph), c[1] + QA.lidar_radius * np.sin(ph), z])
            for a in np.linspace(-np.radians(35), np.radians(35), QA.lidar_rays):
                b = ph + np.pi + a
                self.rays.append((o, np.array([np.cos(b), np.sin(b), 0.0])))
        self.gid = np.zeros(1, dtype=np.int32)

    def scan(self, rng):
        out = np.empty(len(self.rays))
        for i, (o, v) in enumerate(self.rays):
            x = self.mj.mj_ray(self.m, self.d, o, v, None, 1, -1, self.gid)
            out[i] = 2.0 if (x < 0 or x > 2.0) else x
        return out + rng.normal(0.0, QA.lidar_sigma, len(out))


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
    except Exception:  # noqa: BLE001
        pass
    sim.forward()


def parse_success(info):
    if "final_info" in info:
        fi = info["final_info"]
        if isinstance(fi, dict):
            return bool(np.any(fi.get("is_success", False)))
        return any(isinstance(x, dict) and x.get("is_success") for x in fi)
    if "is_success" in info:
        return bool(np.any(info["is_success"]))
    return False


# ---------------------------------------------------------------- delay model
def delay_steps(ms):
    if QA.delay == "zero":
        return 0
    if QA.delay.startswith("fixed:"):
        return int(QA.delay.split(":")[1])
    return int(math.ceil(ms / QA.dt_ms))


class DelayEst:
    """Conservative estimate of d before a query (RTC needs it up front): max of the last 5."""

    def __init__(self):
        self.hist = []

    def get(self):
        if QA.delay != "measured":
            return delay_steps(0.0)
        return max(self.hist[-5:]) if self.hist else 2

    def add(self, d):
        self.hist.append(d)


# ---------------------------------------------------------------- Q-learning scheduler
class QSched:
    """State = divergence bin (3) x gripper closed (2) x time bin (3) = 18; action = next query interval."""

    def __init__(self):
        self.acts = [int(x) for x in QA.q_actions.split(",")]
        self.bins = [float(x) for x in QA.q_div_bins.split(",")]
        self.Q = np.zeros((3, 2, 3, len(self.acts)))
        self.eps, self.train, self.prev = 0.0, QA.q_mode == "train", None
        self.rng = np.random.default_rng(QA.run_seed)
        if QA.q_path and os.path.exists(QA.q_path):
            self.Q = np.array(json.load(open(QA.q_path))["Q"])

    def state(self, div, last_env, t):
        b = 2 if div is None else int(np.searchsorted(self.bins, div))
        g = int(last_env is not None and last_env[0, -1] > 0)
        return (b, g, 0 if t < 60 else 1 if t < 120 else 2)

    def act(self, st):
        if self.train and self.rng.random() < self.eps:
            return int(self.rng.integers(len(self.acts)))
        q = self.Q[st]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def update(self, r, t, st=None):
        if not self.train or self.prev is None:
            return
        ps, pa, pt = self.prev
        target = r + (0.0 if st is None else QA.q_gamma ** (t - pt) * self.Q[st].max())
        self.Q[ps + (pa,)] += QA.q_alpha * (target - self.Q[ps + (pa,)])

    def save(self):
        if self.train and QA.q_path:
            json.dump({"Q": self.Q.tolist(), "acts": self.acts, "bins": self.bins, "args": vars(QA)},
                      open(QA.q_path + ".tmp", "w"))
            os.replace(QA.q_path + ".tmp", QA.q_path)


QL = None


# ---------------------------------------------------------------- one episode
def infer(policy, batch, leftover, d_est):
    kw = {}
    if QA.method == "rtc" and leftover is not None and leftover.shape[1] > 0:
        kw = dict(inference_delay=int(d_est), prev_chunk_left_over=leftover,
                  execution_horizon=int(QA.rtc_horizon or leftover.shape[1]))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    chunk = policy.predict_action_chunk(batch, **kw)  # (1, H, A) in normalized space
    torch.cuda.synchronize()
    return chunk, (time.perf_counter() - t0) * 1000.0


def _frame(obs):
    """main camera -> 64x64-ish gray float array, or None. Prefers key 'image' (agentview) over wrist."""
    found = []

    def walk(x, k=""):
        if isinstance(x, dict):
            for kk, v in x.items():
                walk(v, f"{k}/{kk}")
        else:
            a = x.cpu().numpy() if torch.is_tensor(x) else x
            if isinstance(a, np.ndarray) and a.ndim >= 3 and a.shape[-1] == 3:
                found.append((k, a))
    walk(obs)
    if not found:
        return None
    found.sort(key=lambda kv: (not kv[0].endswith("image"), "2" in kv[0] or "wrist" in kv[0], kv[0]))
    a = found[0][1]
    a = a[0] if a.ndim == 4 else a
    st = max(1, a.shape[0] // 64)
    return a[::st, ::st].astype(np.float32).mean(-1)


def run_episode(ctx, task_id, init_state, cond, rng, ep_seed):
    venv, policy, env_pre, env_post, pre, post = ctx
    REG["init_override"] = init_state
    policy.reset()
    pre.reset()
    post.reset()
    torch.manual_seed(ep_seed)
    obs, info = venv.reset(seed=[ep_seed])
    canon = venv.metadata.get("canonical_observations", False) and prepare_canonical_observation is not None
    prep = prepare_canonical_observation if canon else preprocess_observation
    max_steps = int(venv.call("_max_episode_steps")[0])
    try:
        task_desc = list(venv.call("task_description"))
    except Exception:  # noqa: BLE001
        task_desc = [""]

    pert = {"cond": cond, "done": cond == "none", "t": None, "dist": 0.0, "err": None,
            "t_close": None, "n_close": 0}  # t_close: first gripper close after the push; n_close: open->close events (grasp attempts)
    _was_closed = False
    tname, tobj, tbid = None, None, None
    if not pert["done"]:
        try:
            tname, tobj, tbid = target_object()
            if tobj is None:
                raise RuntimeError("no movable object of interest")
        except Exception as e:  # noqa: BLE001
            pert.update(done=True, err=repr(e))

    est = DelayEst()
    cur, anchor = None, 0  # active chunk (1,H,A) normalized; index i <-> time anchor+i
    pending = None  # (chunk, anchor, activate_t)
    next_q = 0
    last_env = None
    ms_list, d_list, divs, jumps, dacts = [], [], [], [], []
    hold, starve, switches, n_fast = 0, 0, 0, 0
    q_acts = [0] * (len(QL.acts) if QL is not None else 0)
    if QL is not None:
        QL.prev = None
    t, success = 0, False
    trig_t, trig_fired = None, None  # oracle / random extra query time
    if QA.rand_trigger and cond != "none":
        trig_t = int(np.random.default_rng(ep_seed + 99991).integers(QA.rand_lo, QA.rand_hi + 1))  # own rng: keeps push draws identical to other methods
    orng = np.random.default_rng(ep_seed + 77777)  # own rng for miss / false alarms (push draws unchanged)
    missed = bool(orng.random() < QA.oracle_miss) if QA.oracle_tau >= 0 else False
    fa_times = set(np.nonzero(orng.random(max_steps + 1) < QA.fa_rate)[0].tolist()) if QA.fa_rate > 0 else set()
    extra_due, last_extra, n_extra, n_fa, n_fd = False, -10**6, 0, 0, 0
    fd_list, fd_fire, f_prev, fd_sum, fd_sq, fd_n = [], [], None, 0.0, 0.0, 0
    q_times = []
    pt_hist, pt_fire, pt_new, n_pt = [], [], False, 0
    lidar, ld_hist, ld_err, ld_nchg = None, [], None, []
    if QA.lidar_sigma > 0 and tbid is not None:
        try:
            p0 = obj_pos(tbid)
            lidar = Lidar(p0[:2], float(p0[2]) + 0.015)
        except Exception as e:  # noqa: BLE001
            ld_err = repr(e)
    while t < max_steps:
        # ---- sensor / false alarm. NOTE a push logged at step p shows up in obs only from loop step p+1 on
        if QA.fd_k > 0 or QA.fa_rate > 0 or QA.pt_sigma > 0 or lidar is not None:
            fired_now = False
            if lidar is not None and pt_new and len(ld_hist) > QA.pt_win:
                ref = np.median(np.array(ld_hist[-QA.pt_win - 1:-1]), axis=0)
                nchg = int(np.sum(np.abs(ld_hist[-1] - ref) > QA.lidar_thr))
                ld_nchg.append(nchg)
                if nchg >= QA.lidar_m and t - last_extra >= QA.fd_gap:
                    fired_now = True
                    n_pt += 1
                    pt_fire.append(t)
            if QA.pt_sigma > 0 and pt_new and len(pt_hist) > QA.pt_win:
                ref = np.mean(pt_hist[-QA.pt_win - 1:-1], axis=0)
                if float(np.linalg.norm(pt_hist[-1] - ref)) > QA.pt_thr and t - last_extra >= QA.fd_gap:
                    fired_now = True
                    n_pt += 1
                    pt_fire.append(t)
            pt_new = False
            if t in fa_times and t - last_extra >= QA.fd_gap:
                fired_now = True
                n_fa += 1
            if QA.fd_k > 0:
                try:
                    f = _frame(obs)
                except Exception:  # noqa: BLE001
                    f = None
                if f is not None and f_prev is not None:
                    v = float(np.abs(f - f_prev).mean())
                    fd_list.append(round(v, 3))
                    if fd_n >= QA.fd_warm:
                        mu = fd_sum / fd_n
                        sd = math.sqrt(max(fd_sq / fd_n - mu * mu, 1e-12))
                        if v > mu + QA.fd_k * sd and t - last_extra >= QA.fd_gap:
                            fired_now = True
                            n_fd += 1
                            fd_fire.append(t)
                    fd_sum += v
                    fd_sq += v * v
                    fd_n += 1
                f_prev = f
            if fired_now:
                extra_due, last_extra = True, t
        # ---- query
        trig_now = trig_t is not None and trig_fired is None and t >= trig_t
        if (t >= next_q or trig_now or extra_due) and pending is None:
            if extra_due:
                extra_due = False
                n_extra += 1
            q_times.append(t)
            if trig_now:
                trig_fired = t
            o = prep(obs)
            o["task"] = task_desc
            batch = pre(env_pre(o))
            leftover = None
            if cur is not None and 0 <= t - anchor < cur.shape[1]:
                leftover = cur[:, t - anchor:]
            d_est = est.get()
            chunk, ms = infer(policy, batch, leftover, d_est)
            d = delay_steps(ms)
            est.add(int(math.ceil(ms / QA.dt_ms)))
            ms_list.append(ms)
            d_list.append(d)
            if QA.method == "sync":
                new_anchor = t + d
                next_q = t + d + QA.h
            else:
                new_anchor = t
                next_q = t + max(QA.h, d, 1)
            pending = (chunk, new_anchor, t + d)
            div_now = None
            # plan divergence: new vs old chunk on overlapping future times [t+d, t+d+W)
            if leftover is not None:
                k0 = d  # leftover index 0 <-> time t
                j0 = t + d - new_anchor
                m = min(QA.div_window, leftover.shape[1] - k0, chunk.shape[1] - j0)
                if m > 0:
                    div_now = float((chunk[0, j0:j0 + m, :6] - leftover[0, k0:k0 + m, :6]).norm(dim=-1).mean())
                    divs.append(div_now)
            if QA.adapt_thr > 0 and QA.method != "sync":
                fast = div_now is None or div_now > QA.adapt_thr
                n_fast += int(fast)
                next_q = t + max(QA.s_fast if fast else QA.s_slow, d, 1)
            if QL is not None and QA.method != "sync":
                st = QL.state(div_now, last_env, t)
                QL.update(-QA.q_lam, t, st)  # cost of this query, bootstrapped
                a_i = QL.act(st)
                q_acts[a_i] += 1
                QL.prev = (st, a_i, t)
                next_q = t + max(QL.acts[a_i], d, 1)
        # ---- activate pending chunk
        switched = False
        if pending is not None and t >= pending[2]:
            cur, anchor = pending[0], pending[1]
            pending = None
            switches += 1
            switched = True
        # ---- choose action
        a_env = None
        if not (QA.method == "sync" and pending is not None) and cur is not None:
            i = t - anchor
            if 0 <= i < cur.shape[1]:
                a = cur[:, i]
                a = transition_to_policy_action(policy_output_to_transition(a))
                a = post(a)
                a = env_post({ACTION: a})[ACTION]
                a_env = a.to("cpu").numpy() if torch.is_tensor(a) else np.asarray(a)
            else:
                starve += 1
        else:
            hold += 1
        if a_env is None:  # hold still: zero delta pose, keep the gripper command
            a_env = np.zeros((1, 7), dtype=np.float32) if last_env is None else last_env.copy()
            a_env[:, :6] = 0.0
            if last_env is None:
                a_env[:, -1] = -1.0
        if last_env is not None:
            dv = float(np.linalg.norm(a_env[0, :6] - last_env[0, :6]))
            dacts.append(dv)
            if switched:
                jumps.append(dv)
        last_env = a_env
        obs, r, term, trunc, info = venv.step(a_env)
        if lidar is not None:  # scan at camera time (before a push at this step)
            try:
                ld_hist.append(lidar.scan(orng))
                ld_hist = ld_hist[-(QA.pt_win + 2):]
                pt_new = True
            except Exception as e:  # noqa: BLE001
                ld_err, lidar = repr(e), None
        if QA.pt_sigma > 0 and tbid is not None:  # tracker sample at camera time (before a push at this step)
            try:
                pt_hist.append(obj_pos(tbid)[:2] + orng.normal(0.0, QA.pt_sigma, 2))
                pt_new = True
            except Exception:  # noqa: BLE001
                pass
        t += 1
        grip_close = bool(a_env[0, -1] > 0)
        if grip_close and not _was_closed:
            pert["n_close"] += 1
            if pert["t"] is not None and pert["t_close"] is None:
                pert["t_close"] = t
        _was_closed = grip_close
        success = parse_success(info) or (bool(term[0]) and REG["env"]._env.check_success())
        ended = bool(term[0] or trunc[0]) or success or t >= max_steps
        if not pert["done"] and not grip_close and REG["eef"] is not None:
            try:
                if np.linalg.norm(obj_pos(tbid) - np.asarray(REG["eef"])) < QA.trigger_dist:
                    lo, hi = COND_RANGE[cond]
                    dist = float(rng.uniform(lo, hi))
                    displace(tobj, dist, rng)
                    pert.update(done=True, t=t, dist=round(dist, 4))
                    pert["missed"] = missed
                    if QA.oracle_tau >= 0 and not missed:
                        trig_t = t + max(QA.oracle_tau, 1)  # obs of step t predates the push
            except Exception as e:  # noqa: BLE001
                pert.update(done=True, err=repr(e))
        if ended:
            break

    if QL is not None:
        QL.update(QA.q_rsucc * float(success), t, None)  # terminal
        QL.prev = None

    def r(x, n=2):
        return round(float(x), n)

    return {"task": task_id, "init": init_state, "cond": cond, "success": bool(success), "steps": t,
            "n_queries": len(ms_list), "gpu_ms_total": r(sum(ms_list), 1),
            "ms_mean": r(np.mean(ms_list), 1) if ms_list else None,
            "ms_max": r(np.max(ms_list), 1) if ms_list else None,
            "d_mean": r(np.mean(d_list)) if d_list else None, "hold_steps": hold, "starve_steps": starve,
            "switches": switches, "n_fast": n_fast, "q_acts": q_acts, "jump_mean": r(np.mean(jumps), 4) if jumps else None,
            "dact_mean": r(np.mean(dacts), 4) if dacts else None,
            "div_mean": r(np.mean(divs), 4) if divs else None, "divs": [round(x, 4) for x in divs],
            "perturb": pert, "obj": tname, "trig_t": trig_t, "trig_fired": trig_fired,
            "q_times": q_times, "n_extra": n_extra, "n_fa": n_fa, "n_fd": n_fd, "fd_fire": fd_fire + pt_fire, "n_pt": n_pt,
            "lidar_err": ld_err, "lidar_nchg": ld_nchg, "fd": fd_list}


# ---------------------------------------------------------------- main
@parser.wrap()
def main(cfg: EvalPipelineConfig):
    os.makedirs(QA.out, exist_ok=True)
    _lp = f"{QA.out}/eval_log.jsonl"  # never mix resolutions in one log (old runs have no "res" key = 360px)
    if os.path.exists(_lp):
        _old = {json.loads(x).get("res", 360) for x in open(_lp) if x.strip()}
        if _old and _old != {QA.res}:
            sys.exit(f"[rtc_eval] {_lp} has res={_old} but --res={QA.res}; use a new --out dir (or --res 360 to resume old runs)")
    logging.info(f"camera resolution: {getattr(cfg.env, 'observation_height', '?')}x{getattr(cfg.env, 'observation_width', '?')} (--res {QA.res})")
    set_seed(cfg.seed if cfg.seed is not None else 1000)
    if hasattr(cfg.policy, "compile_model"):
        cfg.policy.compile_model = False
    if QA.method != "sync":
        assert QA.h < cfg.policy.chunk_size, "async/rtc need h < chunk_size"

    envs = make_env(cfg.env, n_envs=1, use_async_envs=False)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
    suite = next(iter(envs))
    task_ids = sorted(envs[suite].keys())
    if QA.task_ids:
        task_ids = [t for t in task_ids if t in parse_ids(QA.task_ids)]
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
    if QA.method == "rtc":
        policy.config.rtc_config = RTCConfig(
            enabled=True, execution_horizon=10, max_guidance_weight=QA.rtc_max_w,
            prefix_attention_schedule=RTCAttentionSchedule[QA.rtc_schedule])
        policy.init_rtc_processor()
    else:
        policy.config.rtc_config = None
        if hasattr(policy, "init_rtc_processor"):
            policy.init_rtc_processor()
    sig = inspect.signature(policy.predict_action_chunk)
    logging.info(f"predict_action_chunk signature: {sig}; rtc_processor={getattr(policy, 'rtc_processor', None)}")
    pre, post = make_pre_post_processors(
        policy_cfg=cfg.policy, pretrained_path=cfg.policy.pretrained_path,
        pretrained_revision=getattr(cfg.policy, "pretrained_revision", None),
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                "rename_observations_processor": {"rename_map": cfg.rename_map}})
    logging.info(f"policy loaded in {time.time() - t0:.0f}s; suite={suite} tasks={task_ids} "
                 f"chunk={cfg.policy.chunk_size} method={QA.method} h={QA.h} delay={QA.delay}")
    json.dump({"args": vars(QA), "chunk_size": cfg.policy.chunk_size, "policy": str(cfg.policy.pretrained_path),
               "suite": suite, "res": [getattr(cfg.env, "observation_height", None), getattr(cfg.env, "observation_width", None)], "gpu": torch.cuda.get_device_name(0)}, open(f"{QA.out}/meta.json", "w"))

    global QL
    if QA.q_mode:
        QL = QSched()
        logging.info(f"Q scheduler mode={QA.q_mode} acts={QL.acts} bins={QL.bins} loaded={os.path.exists(QA.q_path)}")
    jobs, ep = [], 0
    if QA.q_mode == "train":  # deterministic random training curriculum (so resume works)
        jr = np.random.default_rng(QA.run_seed + 1)
        conds, inits = QA.conditions.split(","), parse_ids(QA.q_train_inits)
        for ep in range(QA.q_eps):
            jobs.append((ep, int(jr.choice(task_ids)), int(jr.choice(inits)), str(jr.choice(conds))))
    else:
        for c in QA.conditions.split(","):
            for tid in task_ids:
                for ini in parse_ids(QA.init_states):
                    jobs.append((ep, tid, ini, c))
                    ep += 1
    log_path = f"{QA.out}/eval_log.jsonl"
    done = set()
    if os.path.exists(log_path):
        done = {json.loads(line)["ep"] for line in open(log_path) if line.strip()}
    jobs = [j for j in jobs if j[0] not in done]
    if QA.max_eps > 0:
        jobs = jobs[: QA.max_eps]
    logf = open(log_path, "a")
    with torch.no_grad():  # warm-up so the first measured query is not inflated by CUDA init
        venv = envs[suite][task_ids[0]]
        obs, _ = venv.reset(seed=[0])
        canon = venv.metadata.get("canonical_observations", False) and prepare_canonical_observation is not None
        o = (prepare_canonical_observation if canon else preprocess_observation)(obs)
        try:
            o["task"] = list(venv.call("task_description"))
        except Exception:  # noqa: BLE001
            o["task"] = [""]
        b = pre(env_pre(o))
        for _ in range(3):
            c, ms = infer(policy, b, None, 0)
        if QA.method == "rtc":
            c, ms = infer(policy, b, c[:, 8:], 2)
        logging.info(f"warm-up done: last query {ms:.1f} ms, chunk {tuple(c.shape)}")
        policy.reset()
    with torch.no_grad():  # NOT inference_mode: RTC guidance needs autograd inside
        for ep, tid, ini, cond in jobs:
            seed = QA.run_seed * 100003 + ep
            te = time.time()
            if QL is not None and QL.train:
                frac = min(1.0, ep / max(1, 0.75 * QA.q_eps))
                QL.eps = QA.q_eps_start + frac * (QA.q_eps_end - QA.q_eps_start)
            rec = run_episode((envs[suite][tid], policy, env_pre, env_post, pre, post), tid, ini, cond,
                              np.random.default_rng(seed), seed)
            rec.update(ep=ep, wall_s=round(time.time() - te, 1))
            if QL is not None:
                QL.save()  # Q saved right after the episode it learned from (resume-safe)
                rec["q_eps_greedy"] = round(QL.eps, 3)
            rec["res"] = QA.res
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            logging.info(f"ep {ep} task {tid} init {ini} {cond:8s} succ={rec['success']} steps={rec['steps']} "
                         f"q={rec['n_queries']} ms={rec['ms_mean']} d={rec['d_mean']} hold={rec['hold_steps']} "
                         f"jump={rec['jump_mean']} pert={rec['perturb']} {rec['wall_s']}s")
    logf.close()


if __name__ == "__main__":
    try:
        from lerobot.utils.utils import init_logging
        init_logging()
    except Exception:  # noqa: BLE001
        logging.basicConfig(level=logging.INFO)
    main()
