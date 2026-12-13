"""Episode runner (recovery copy of run.py): adds --recovery (box-moved recovery, see recovery.py) and --episode_s.

Arena G1 loco-manipulation + remote GR00T + GateScheduler + push + Q-learning.

Run INSIDE the Arena container from the repo root (/workspaces/isaaclab_arena), with the GR00T server up:

  python -m replan_gate.run --mode eval --method always --conditions nominal,push --batches 4 \
      --out /eval/replan/pilot_always \
      galileo_g1_locomanip_pick_and_place --object brown_box --embodiment g1_wbc_joint \
      --num_envs 5 --enable_cameras --headless --device cpu

Everything before the environment name is ours; everything from it on is passed to Arena unchanged.
One process = one method. Batch b of every condition uses seed (seed0 + b), so methods are paired.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

METHODS = ("chunk", "always", "crossfade", "threshold", "qgate", "qgate_nodn", "qsched", "fixsched8", "fixsched16", "fixsched50")
SCHED_METHODS = ("qsched", "fixsched8", "fixsched16", "fixsched50")
DEFAULT_YAML = "isaaclab_arena_gr00t/policy/config/g1_locomanip_gr00t_closedloop_config.yaml"


def parse_own_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    # allow_abbrev=False: otherwise Arena's --seed would be swallowed as an abbreviation of our --seed0.
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False, add_help=False
    )
    p.add_argument("--help_replan", action="help", help="show this help (plain --help goes to Arena)")
    p.add_argument("--mode", choices=("eval", "train", "calib_force"), default="eval")
    p.add_argument("--method", choices=METHODS, default="always")
    p.add_argument("--label", default=None, help="name written to the CSV 'method' column (default: --method)")
    p.add_argument("--conditions", default="nominal,push", help="comma list of nominal,push")
    p.add_argument("--batches", type=int, default=2, help="batches per condition (each batch = num_envs episodes)")
    p.add_argument("--seed0", type=int, default=1000, help="batch b uses seed seed0+b (keep equal across methods)")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--calib", default=None, help="calib.json from `analyze.py calibrate`")
    p.add_argument("--qtable", default=None, help="Q-table .npz (loaded if it exists; saved in train mode)")
    p.add_argument("--k", type=int, default=8, help="query period (control steps); 8 = 160 ms ~ measured GR00T latency")
    p.add_argument("--delay", type=int, default=None, help="simulated latency (steps); default = calib or k")
    p.add_argument("--max_steps", type=int, default=1510)
    p.add_argument("--policy_yaml", default=DEFAULT_YAML)
    p.add_argument("--remote_host", default="127.0.0.1")
    p.add_argument("--remote_port", type=int, default=5555)
    # gate
    p.add_argument("--dn_threshold", type=float, default=None, help="threshold mode; default = calib p99")
    p.add_argument("--max_age", type=int, default=24)
    p.add_argument("--crossfade_len", type=int, default=8)
    # push
    p.add_argument("--push_mode", choices=("force", "velocity", "teleport", "shove"), default=None,
                   help="default = calib or force; teleport = lasting box displacement by --teleport_dist; "
                        "shove = closed-loop force at the box CoM that moves it --shove_dist and stops it")
    p.add_argument("--teleport_dist", type=float, default=0.04, help="m, sideways box shift in teleport mode")
    p.add_argument("--shove_dist", type=float, default=0.15, help="m, target box displacement in shove mode")
    p.add_argument("--shove_kv", type=float, default=None, help="1/s, shove target speed per metre to go (default: push.py)")
    p.add_argument("--shove_vmax", type=float, default=None, help="m/s, shove target-speed cap (default: push.py)")
    p.add_argument("--shove_amax", type=float, default=None, help="m/s^2, shove force limit / mass (default: push.py)")
    p.add_argument("--shove_max_steps", type=int, default=None, help="shove force released after this many steps")
    p.add_argument("--shove_mass", type=float, default=None, help="kg; default: read the box mass from the sim")
    p.add_argument("--box_mass", type=float, default=None,
                   help="kg; set the box mass (inertia scaled to match) for the whole run, nominal and push alike")
    p.add_argument("--shove_push_height", type=float, default=None,
                   help="m above the box bottom where the shove force acts (<0 = centre of mass; default: push.py)")
    p.add_argument("--push_direction", choices=("random_y", "+y", "-y"), default=None,
                   help="push direction (world); write --push_direction=-y; default random_y (paired across methods by seed)")
    p.add_argument("--trigger", choices=("proximity", "time"), default=None,
                   help="push trigger: wrist proximity (default) or time (--push_time_step); calib_force forces time")
    p.add_argument("--push_force", type=float, default=None, help="N; default = calib or 2")
    p.add_argument("--push_dv", type=float, default=None, help="m/s for velocity pushes; default = calib or 0.3")
    p.add_argument("--push_time_step", type=int, default=25, help="time trigger (and calib_force mode): push at this step")
    p.add_argument("--pulse_steps", type=int, default=5)
    p.add_argument("--trigger_dist", type=float, default=None, help="m; default = calib or 0.38")
    p.add_argument("--forces", default="0.5,1,2,4", help="calib_force mode: forces to sweep (N)")
    # reward / learning
    p.add_argument("--jerk_coef", type=float, default=0.01)
    p.add_argument("--switch_cost", type=float, default=0.3,
                   help="reward cost per voluntary (non-forced) plan switch: the consistency cost of re-targeting")
    p.add_argument("--walk_ref", type=float, default=0.3, help="walking-command speed mapped to phase 1.0 (m/s)")
    p.add_argument("--fall_drop", type=float, default=0.45,
                   help="fall = pelvis more than this many metres below its height at step 10 (scene floor is not at z=0)")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.9995)
    p.add_argument("--eps_episodes", type=int, default=100)
    p.add_argument("--save_ms", action="store_true", default=True)
    p.add_argument("--record_video", action="store_true", help="record third-person viewport + robot head-camera mp4s")
    p.add_argument("--trace", action="store_true", help="write a per-step trace.csv (box, hands, plan index, switches)")
    p.add_argument("--third_person", default="", help="comma list of scene cameras to add and record (see VIEWS)")
    p.add_argument("--snapshot_step", type=int, default=-1, help="save a PNG of every third-person view at this step")
    p.add_argument("--film_envs", default="0", help="comma list of envs filmed by the third-person cameras (env 0 keeps "
                   "the original file name; others get _env<e>)")
    # box-moved recovery (recovery.py)
    p.add_argument("--recovery", action="store_true", help="enable the box-moved recovery (back up, sidestep, replan)")
    # Q-scheduler (sched.py): plan period 8/16/50 before the lift, 50 after
    p.add_argument("--sched_eps_start", type=float, default=0.3)
    p.add_argument("--sched_eps_end", type=float, default=0.05)
    p.add_argument("--sched_eps_episodes", type=int, default=100)
    p.add_argument("--episode_s", type=float, default=None,
                   help="override the env's episode length in seconds (default 30); success_30s is logged either way")
    for f_, typ in (("detect_dist", float), ("hands_clear", float), ("kp", float), ("vmax_x", float), ("vmax_y", float),
                    ("vmin", float), ("pos_tol", float), ("settle_steps", int), ("max_steps", int), ("ref_step", int)):
        p.add_argument(f"--rec_{f_}", type=typ, default=None, help=f"recovery: override RecoveryConfig.{f_}")

    # Split at the first token that is not one of our options (the Arena environment name or an Arena flag).
    own, rest = p.parse_known_args(argv)
    return own, rest


# --------------------------------------------------------------------------- decision context (Q-gate)
class DecisionContext:
    """Holds per-env features and Q-learning bookkeeping; its .decide is GateScheduler's decide_fn."""

    def __init__(self, n: int, device, agent, bins, dn_high: float, train: bool):
        self.n, self.device, self.agent, self.bins, self.train = n, device, agent, bins, train
        self.dn_high = dn_high
        self.hand = np.zeros(n)
        self.prev_high = np.zeros(n, dtype=bool)
        self.alive = np.ones(n, dtype=bool)
        self.reset()

    def reset(self):
        n = self.n
        self.prev_high[:] = False
        self.alive[:] = True
        self.has_last = np.zeros(n, dtype=bool)
        self.last_s = np.zeros(n, dtype=np.int64)
        self.last_a = np.zeros(n, dtype=np.int64)
        self.G = np.zeros(n)
        self.disc = np.ones(n)
        self.steps = np.zeros(n, dtype=np.int64)
        self.n_updates = 0
        self.td_abs = 0.0

    def decide(self, dn, age, forced, due):
        from replan_gate.qlearn import featurize

        dn_np = dn.detach().cpu().numpy().astype(np.float64)
        age_np = age.detach().cpu().numpy()
        forced_np = forced.detach().cpu().numpy()
        due_np = due.detach().cpu().numpy()
        s = featurize(self.bins, dn_np, self.prev_high, self.hand, age_np)
        a = self.agent.act(s, explore=self.train) if self.agent is not None else np.ones(self.n, dtype=np.int64)
        a = np.where(forced_np, 1, a)
        if self.train and self.agent is not None:
            for e in np.nonzero(due_np & self.alive)[0]:
                if self.has_last[e]:
                    td = self.agent.update(int(self.last_s[e]), int(self.last_a[e]), float(self.G[e]), int(self.steps[e]), int(s[e]))
                    self.n_updates += 1
                    self.td_abs += abs(td)
                self.has_last[e] = True
                self.last_s[e], self.last_a[e] = s[e], a[e]
                self.G[e], self.disc[e], self.steps[e] = 0.0, 1.0, 0
        self.prev_high = np.where(due_np, dn_np > self.dn_high, self.prev_high)
        return torch.as_tensor(a.astype(bool), device=dn.device)

    def add_reward(self, r: np.ndarray, gamma: float):
        m = self.alive & self.has_last
        self.G[m] += self.disc[m] * r[m]
        self.disc[m] *= gamma
        self.steps[m] += 1

    def terminal(self, ended: np.ndarray):
        if not (self.train and self.agent is not None):
            return
        for e in np.nonzero(ended & self.has_last)[0]:
            td = self.agent.update(int(self.last_s[e]), int(self.last_a[e]), float(self.G[e]), int(self.steps[e]), None)
            self.n_updates += 1
            self.td_abs += abs(td)
            self.has_last[e] = False


# --------------------------------------------------------------------------- helpers
class EpisodeSnapshot:
    """Copies per-env push/gate statistics at the moment an env's (first) episode ends."""

    def __init__(self, n: int, push, gate):
        self.push, self.gate = push, gate
        self.onset = np.full(n, -1)
        self.fired = np.zeros(n, dtype=bool)
        self.disp = np.full(n, np.nan)
        self.contact = np.full(n, np.nan)
        self.minw = np.full(n, np.nan)
        self.nsw = np.zeros(n, dtype=np.int64)
        self.nfo = np.zeros(n, dtype=np.int64)
        self.resid = np.full((n, len(push.cfg.resid_steps)), np.nan)
        self.contact_t = np.full(n, -1)
        self.shove_steps = np.full(n, -1)
        self.shove_settled = np.zeros(n, dtype=bool)

    def take(self, mask: np.ndarray) -> None:
        p, g = self.push, self.gate
        self.onset[mask] = p.onset.cpu().numpy()[mask]
        self.fired[mask] = p.fired.cpu().numpy()[mask]
        self.disp[mask] = p.max_disp_after.cpu().numpy()[mask]
        self.contact[mask] = p.contact_dist.cpu().numpy()[mask]
        self.minw[mask] = p.min_wrist_dist.cpu().numpy()[mask]
        self.nsw[mask] = g.n_switch.cpu().numpy()[mask]
        self.nfo[mask] = g.n_forced.cpu().numpy()[mask]
        self.resid[mask] = p.resid.cpu().numpy()[mask]
        self.contact_t[mask] = p.contact_step.cpu().numpy()[mask]
        self.shove_steps[mask] = p.shove_steps.cpu().numpy()[mask]
        self.shove_settled[mask] = p.shove_settled.cpu().numpy()[mask]


# Third-person scene cameras: (eye, target) in env-local coordinates (m). Box rests near (0.58, 0.18, 0.07) on the
# shelf, the robot starts at (0, 0.18), the bin is at (-0.25, -1.63).
VIEWS = {
    "cam_pick": ((-0.92, -1.32, 1.57), (0.5785, 0.18, 0.0707)),  # Arena's own viewer framing of the box
    "cam_side": ((0.20, -3.00, 2.60), (0.15, -0.60, 0.00)),
    "cam_front": ((2.40, -0.70, 2.60), (0.10, -0.70, 0.00)),
    "cam_back": ((-2.40, -0.40, 2.60), (0.20, -0.70, 0.00)),
}


def load_calib(path: str | None) -> dict:
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if path:
        print(f"[run] WARNING calib file {path} not found; using defaults")
    return {}


def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


class CsvAppender:
    def __init__(self, path: str):
        self.path = path
        self.header_written = os.path.exists(path) and os.path.getsize(path) > 0

    def write(self, rows: list[dict]):
        if not rows:
            return
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if not self.header_written:
                w.writeheader()
                self.header_written = True
            w.writerows(rows)


# --------------------------------------------------------------------------- main
def main():
    own, rest = parse_own_args(sys.argv[1:])
    sys.argv = [sys.argv[0]] + rest  # Arena parses the remainder

    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    args_parser = get_isaaclab_arena_cli_parser()
    args_cli, _ = args_parser.parse_known_args()

    with SimulationAppContext(args_cli):
        from isaaclab_arena.utils.hydra_overrides import assert_hydra_overrides
        from isaaclab_arena_environments.cli import get_arena_builder_from_cli, get_isaaclab_arena_environments_cli_parser
        from isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy import Gr00tRemoteClosedloopPolicyCfg

        from replan_gate.gate_scheduler import GateConfig
        from replan_gate.gated_policy import GatedGr00tPolicy
        from replan_gate.push import PushConfig, PushController
        from replan_gate.qlearn import Bins, QConfig, QGate
        from replan_gate.sim_utils import SceneReader, to_torch

        args_parser = get_isaaclab_arena_environments_cli_parser(args_parser)
        args_cli, hydra_overrides = args_parser.parse_known_args()
        assert_hydra_overrides(hydra_overrides, args_parser)
        arena_builder = get_arena_builder_from_cli(args_cli, hydra_overrides=hydra_overrides)
        video_cfg = None
        views = [v for v in own.third_person.split(",") if v]
        env_cfg, env_kwargs = (None, None)
        if views:
            # Headless Isaac Lab 3.0 has no Kit viewport to grab, so add real camera sensors to the scene.
            import isaaclab.sim as sim_utils
            from isaaclab.sensors import CameraCfg

            env_cfg, env_kwargs = arena_builder.compose_manager_cfg()
            for v in views:
                setattr(env_cfg.scene, v, CameraCfg(
                    prim_path="{ENV_REGEX_NS}/" + v, update_period=0.0, height=540, width=960, data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.05, 30.0)),
                ))
        if own.record_video:
            from isaaclab_arena.video.video_recording import VideoRecordingCfg

            # head-camera mp4s (what GR00T sees); the third-person views are written below
            video_cfg = VideoRecordingCfg(record_camera_video=True, video_base_dir=os.path.join(own.out, "videos"))
        env = arena_builder.make_registered(env_cfg=env_cfg, env_kwargs=env_kwargs) if views else arena_builder.make_registered()
        base = env.unwrapped
        if views:
            origins = base.scene.env_origins
            for v in views:
                eye, tgt = VIEWS[v]
                eyes = origins + torch.tensor(eye, device=origins.device, dtype=origins.dtype)
                tgts = origins + torch.tensor(tgt, device=origins.device, dtype=origins.dtype)
                base.scene[v].set_world_poses_from_view(eyes, tgts)
            print(f"[run] third-person cameras: {views}")
        # Isaac Lab's default (num_rerenders_on_reset = 0) leaves camera data STALE after a reset: the first
        # GR00T query of every episode after the first would see the previous episode's last frame (robot at
        # the bin). Our pilot showed exactly that: batch 0 fine, every later batch collapsing. Re-render on reset.
        env_cfg = getattr(base, "cfg", None)
        if env_cfg is not None and getattr(env_cfg, "num_rerenders_on_reset", 2) < 2:
            env_cfg.num_rerenders_on_reset = 2
            print("[run] set env.cfg.num_rerenders_on_reset = 2 (fresh camera images after reset)")
        if video_cfg is not None:
            from isaaclab_arena.video.video_recording import wrap_env_for_video

            env = wrap_env_for_video(env, video_cfg, num_steps=None, num_episodes=None)
            print(f"[run] recording head-camera video to {video_cfg.video_base_dir}")
        device = base.device
        N = base.num_envs
        film_envs = [int(x) for x in own.film_envs.split(",") if x.strip() and int(x) < N] or [0]
        out = ensure_dir(own.out)
        std_max_len = int(base.max_episode_length)  # the standard limit (30 s = 1500 steps), before any override
        if own.episode_s is not None:
            base.cfg.episode_length_s = float(own.episode_s)
            print(f"[run] episode length {std_max_len} -> {int(base.max_episode_length)} steps "
                  f"({own.episode_s:.1f} s); success_30s still uses {std_max_len}", flush=True)

        calib = load_calib(own.calib)
        delay = own.delay if own.delay is not None else int(calib.get("delay", own.k))
        delay = min(delay, own.k)
        method = own.method
        label = own.label or own.method
        is_sched = method in SCHED_METHODS
        gate_mode = "qgate" if (method.startswith("qgate") or is_sched) else method
        dn_edges = tuple(calib.get("dn_edges", (0.5, 1.0, 2.0)))
        dn_thr = own.dn_threshold if own.dn_threshold is not None else float(dn_edges[-1])
        gate_cfg = GateConfig(
            mode=gate_mode,
            k=own.k,
            delay=delay,
            crossfade_len=own.crossfade_len,
            dn_threshold=dn_thr,
            max_age=own.max_age,
            dn_channels=calib.get("dn_channels"),
            dn_scale=calib.get("dn_scale"),
        )

        agent = None
        bins = None
        train = own.mode == "train"
        if gate_mode == "qgate" and not is_sched:
            bins = Bins(
                dn_edges=dn_edges,
                dn_high=float(calib.get("dn_high", dn_edges[1])),
                use_dn=(method == "qgate"),
            )
            agent = QGate(bins, QConfig(alpha=own.alpha, gamma_step=own.gamma, eps_episodes=own.eps_episodes), seed=own.seed0)
            if own.qtable and os.path.exists(own.qtable):
                agent.load(own.qtable)
                print(f"[run] loaded Q-table {own.qtable} (episodes={agent.episodes})")
            elif not train:
                print("[run] WARNING qgate eval without a Q-table: greedy over an empty table = keep (shipped-like)")
        ctx = DecisionContext(N, device, agent, bins, float(calib.get("dn_high", dn_edges[1])), train) if bins else None
        sctx = None
        if is_sched:
            from replan_gate.sched import SchedBins, SchedContext, SchedQ, SchedQConfig

            sbins = SchedBins(dn_edges=dn_edges)
            if method == "qsched":
                agent = SchedQ(sbins, SchedQConfig(alpha=own.alpha, gamma_step=own.gamma, eps_start=own.sched_eps_start,
                                                   eps_end=own.sched_eps_end, eps_episodes=own.sched_eps_episodes),
                               seed=own.seed0)
                if own.qtable and os.path.exists(own.qtable):
                    agent.load(own.qtable)
                    print(f"[run] loaded scheduler Q-table {own.qtable} (episodes={agent.episodes})", flush=True)
                elif not train:
                    raise SystemExit(f"[run] qsched eval needs an existing --qtable (got {own.qtable})")
            sctx = SchedContext(N, agent if method == "qsched" else None, sbins, train, delay,
                                fixed=None if method == "qsched" else int(method[len("fixsched"):]))
            print(f"[run] scheduler {method}: periods 8/16/50 before the lift, 50 after; delay {delay}, k {own.k}, "
                  f"train={train}", flush=True)

        pcfg = Gr00tRemoteClosedloopPolicyCfg(
            policy_config_yaml_path=own.policy_yaml,
            policy_device=str(device),
            num_envs=N,
            remote_host=own.remote_host,
            remote_port=own.remote_port,
        )
        policy = GatedGr00tPolicy(pcfg, gate_cfg, decide_fn=sctx.decide if sctx else (ctx.decide if ctx else None))
        policy.set_task_description(base.get_language_instruction())
        gate = policy.gate
        groups = policy.channel_groups()
        dn_ch = torch.as_tensor(gate_cfg.dn_channels, device=gate.device)
        nav_ch = torch.as_tensor(groups["nav"], dtype=torch.long, device=gate.device)

        push_cfg = PushConfig(
            mode=own.push_mode or calib.get("push_mode", "force"),
            force_n=own.push_force if own.push_force is not None else float(calib.get("push_force", 2.0)),
            delta_v=own.push_dv if own.push_dv is not None else float(calib.get("push_dv", 0.3)),
            teleport_dist=own.teleport_dist,
            shove_dist=own.shove_dist,
            trigger=own.trigger or "proximity",
            time_step=own.push_time_step,
            pulse_steps=own.pulse_steps,
            trigger_dist=own.trigger_dist if own.trigger_dist is not None else float(calib.get("trigger_dist", 0.38)),
        )
        if own.mode == "calib_force":
            push_cfg.trigger = "time"
        for f_ in ("shove_kv", "shove_vmax", "shove_amax", "shove_max_steps", "shove_mass", "shove_push_height"):
            if getattr(own, f_) is not None:
                setattr(push_cfg, f_, getattr(own, f_))
        if own.push_direction is not None:
            push_cfg.direction = own.push_direction
        push = PushController(env, push_cfg, seed=own.seed0)
        reader = SceneReader(env)
        if own.box_mass is not None:
            from replan_gate.sim_utils import to_torch

            bx = reader.box
            m0 = to_torch(bx.data.body_mass).clone().float()
            k_ = own.box_mass / m0
            bx.set_masses_index(masses=m0 * k_)
            if hasattr(bx.data, "body_inertia") and hasattr(bx, "set_inertias_index"):
                i0 = to_torch(bx.data.body_inertia).clone().float()
                bx.set_inertias_index(inertias=i0 * k_.unsqueeze(-1))
            m1 = float(to_torch(bx.data.body_mass).reshape(-1)[0])
            print(f"[run] box mass {float(m0.reshape(-1)[0]):.3f} -> {m1:.3f} kg (inertia scaled to match)", flush=True)
        recov = None
        if own.recovery:
            from replan_gate.recovery import BoxMovedRecovery, RecoveryConfig

            rcfg = RecoveryConfig()
            for f_ in ("detect_dist", "hands_clear", "kp", "vmax_x", "vmax_y", "vmin", "pos_tol", "settle_steps",
                       "max_steps", "ref_step"):
                if getattr(own, f"rec_{f_}") is not None:
                    setattr(rcfg, f_, getattr(own, f"rec_{f_}"))
            n_joints = len(policy.robot_action_joints_config)
            extra = [c for c in range(n_joints + 3, policy.action_dim)]  # base height + torso rpy commands
            recov = BoxMovedRecovery(rcfg, reader, groups["nav"], n_joints, extra, gate.device)
            print(f"[run] box-moved recovery ON: {asdict(rcfg)}; nav channels {groups['nav']}, "
                  f"joints 0..{n_joints - 1}, held channels {extra}", flush=True)
        hand_lo = float(calib.get("hand_lo", 0.0))
        hand_hi = float(calib.get("hand_hi", 1.0))

        meta = {
            "own_args": vars(own),
            "arena_argv": rest,
            "num_envs": N,
            "device": str(device),
            "gate_cfg": asdict(gate_cfg),
            "push_cfg": asdict(push_cfg),
            "channel_groups": groups,
            "action_dim": policy.action_dim,
            "chunk_len": policy.action_chunk_length,
            "hand_state_idx": policy.hand_state_idx,
            "calib_used": calib,
            "recovery_cfg": asdict(recov.cfg) if recov else None,
            "episode_steps": int(base.max_episode_length),
            "std_episode_steps": std_max_len,
        }
        with open(os.path.join(out, "run_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)

        ep_csv = CsvAppender(os.path.join(out, "episodes.csv"))
        trace_csv = CsvAppender(os.path.join(out, "trace.csv")) if own.trace else None
        global_step = 0  # steps since the start of the run (= frame index of the viewport video)
        rel_csv = CsvAppender(os.path.join(out, "releases.csv"))
        sched_csv = CsvAppender(os.path.join(out, "sched.csv")) if sctx else None
        ms_rows: list[np.ndarray] = []
        act_sum = np.zeros(policy.action_dim)
        act_sq = np.zeros(policy.action_dim)
        act_n = 0
        hand_samples: list[float] = []
        fetch_ms_all: list[float] = []
        inv_scale = gate.dn_inv_scale

        conditions = [c.strip() for c in own.conditions.split(",") if c.strip()]
        if own.mode == "calib_force":
            conditions = [f"force{f}" for f in own.forces.split(",")]

        torch.set_grad_enabled(False)
        _inference = torch.inference_mode()
        _inference.__enter__()  # same as Arena's policy_runner: the whole rollout runs in inference mode

        # batch-major order: nominal and push batches alternate, so training sees both throughout
        for b in range(own.batches):
            for cond in conditions:
                seed = own.seed0 + b
                if cond.startswith("force"):
                    push.cfg.apply = True
                    if push.cfg.mode == "velocity":
                        push.cfg.delta_v = float(cond[len("force"):])
                    else:
                        push.cfg.force_n = float(cond[len("force"):])
                else:
                    push.cfg.apply = cond == "push"
                t_batch = time.perf_counter()
                obs, _ = env.reset(seed=seed)
                policy.reset()
                gate.reset_clock()
                push.reseed(seed)
                if ctx:
                    ctx.reset()
                if sctx:
                    sctx.reset()
                if recov:
                    recov.reset()

                alive = np.ones(N, dtype=bool)
                outcome = ["timeout"] * N
                t_end = np.full(N, -1)
                rest_z = np.full(N, np.nan)
                lift_cnt = np.zeros(N, dtype=np.int64)
                lift_t = np.full(N, -1)
                pelvis_ref = np.full(N, np.nan)
                last_box = np.full((N, 3), np.nan)
                last_pelvis = np.full((N, 3), np.nan)
                box_start = np.full((N, 3), np.nan)
                ret = np.zeros(N)
                jerk_sum = np.zeros(N)
                jerk_max = np.zeros(N)
                n_steps = np.zeros(N, dtype=np.int64)
                prev_act = None
                snap = EpisodeSnapshot(N, push, gate)
                writers = {}
                if views:
                    from moviepy.video.io.ffmpeg_writer import FFMPEG_VideoWriter

                    os.makedirs(os.path.join(out, "videos"), exist_ok=True)
                    for v in views:
                        for fe in film_envs:
                            sfx = "" if fe == 0 else f"_env{fe}"
                            fn = os.path.join(out, "videos", f"{label}_{v}_{cond}_seed{seed}{sfx}.mp4")
                            writers[(v, fe)] = FFMPEG_VideoWriter(fn, (960, 540), fps=50, codec="libx264",
                                                                  preset="medium" if len(film_envs) == 1 else "veryfast",
                                                                  bitrate="6000k")
                last_frames = {}

                for t in range(own.max_steps):
                    # Phase feature (robot-state only, cannot see the box): GR00T's commanded walking speed
                    # of the last executed action. In this task the finger joints are never actuated (the
                    # G1 lifts the box between its palms), so finger closure carries no information.
                    jp = obs["policy"]["robot_joint_pos"]
                    hand_raw = jp[:, policy.hand_state_idx].float().mean(dim=1).detach().cpu().numpy()
                    if prev_act is not None and nav_ch.numel() >= 3:
                        nav = prev_act[:, nav_ch]
                        speed = torch.sqrt(nav[:, 0] ** 2 + nav[:, 1] ** 2 + (0.5 * nav[:, 2]) ** 2).cpu().numpy()
                    else:
                        speed = np.zeros(N)
                    hand_norm = np.clip(speed / own.walk_ref, 0.0, 1.0)  # 0 = standing ... 1 = walking
                    if ctx:
                        ctx.hand = hand_norm
                        ctx.alive = alive.copy()
                    if sctx:
                        sctx.t = t
                        sctx.walk = hand_norm
                        sctx.alive = alive.copy()
                    if t % 5 == 0:
                        hand_samples.extend(hand_raw[alive].tolist())

                    push.pre_step()
                    action = policy.get_action(env, obs)
                    if recov is not None:
                        fin = recov.step(t, action, alive)
                        fin = fin[alive[fin]] if fin.size else fin
                        if fin.size:  # drop the buffered chunk: the next action comes from a fresh GR00T query
                            gate.reset(torch.as_tensor(fin, dtype=torch.long, device=gate.device))
                        if sctx:  # the scheduler neither decides nor learns while the recovery drives
                            started = recov.in_recovery() & ~sctx.frozen & alive
                            if started.any():
                                sctx.on_recovery_start(np.nonzero(started)[0])
                            if fin.size:
                                sctx.on_handoff(fin, t + 1)

                    # releases from this step
                    vol_switch = np.zeros(N)
                    step_events = {}
                    if gate.release_log:
                        onset = push.onset.detach().cpu().numpy()
                        rows = []
                        for rec in gate.release_log:
                            e = rec["env"]
                            rows.append(
                                {
                                    "method": label, "cond": cond, "batch": b, "seed": seed, "env": e,
                                    "t": rec["t"], "t_query": rec["t"] - gate_cfg.delay, "dn": rec["dn"],
                                    "age": rec["age"], "K": rec["K"], "forced": int(rec["forced"]),
                                    "switched": int(rec["switched"]), "alive": int(alive[e]),
                                    "onset": int(onset[e]), "push_applied": int(push.cfg.apply),
                                    "hand": float(hand_norm[e]),
                                }
                            )
                            if own.save_ms:
                                ms_rows.append(rec["ms"].numpy().astype(np.float32))
                            if rec["switched"] and not rec["forced"]:
                                vol_switch[e] = 1.0
                            step_events[e] = rec
                        rel_csv.write(rows)
                        gate.release_log.clear()

                    # smoothness: normalised step-to-step action change on arm+hand channels
                    a_now = action.detach().to(gate.device).float()
                    if prev_act is not None:
                        da = ((a_now - prev_act) * inv_scale)[:, dn_ch]
                        jerk = (da**2).mean(dim=1).cpu().numpy()
                    else:
                        jerk = np.zeros(N)
                    prev_act = a_now.clone()
                    if cond == "nominal" and alive.any():
                        an = a_now.cpu().numpy()[alive]
                        act_sum += an.sum(0)
                        act_sq += (an**2).sum(0)
                        act_n += an.shape[0]

                    if trace_csv is not None:
                        box_now = reader.box_pos()
                        lw, rw = reader.wrists()
                        wdist = torch.minimum((lw - box_now).norm(dim=-1), (rw - box_now).norm(dim=-1)).cpu().numpy()
                        box_np = box_now.cpu().numpy()
                        a_np = a_now.cpu().numpy()
                        idx_np = gate.idx.cpu().numpy()
                        onset_np = push.onset.cpu().numpy()
                        f_np = push.f_now.cpu().numpy()
                        pel_np = reader._body_pos()[:, reader.i_pelvis].cpu().numpy()
                        head_np = to_torch(reader.robot.data.heading_w).reshape(-1).cpu().numpy()
                        trows = []
                        for e in range(N):
                            ev = step_events.get(e)
                            trows.append({
                                "frame": global_step, "batch": b, "seed": seed, "cond": cond, "t": t, "env": e,
                                "alive": int(alive[e]), "box_x": float(box_np[e, 0]), "box_y": float(box_np[e, 1]),
                                "box_z": float(box_np[e, 2]), "wrist_dist": float(wdist[e]), "plan_idx": int(idx_np[e]),
                                "onset": int(onset_np[e]), "pulse": int(push.pulse_left[e].item() > 0 or (onset_np[e] == t and push.cfg.apply)),
                                "release": int(ev is not None), "switched": int(ev["switched"]) if ev else 0,
                                "forced": int(ev["forced"]) if ev else 0, "dn": float(ev["dn"]) if ev else float("nan"),
                                "a_lsp": float(a_np[e, 11]), "a_rsp": float(a_np[e, 12]), "a_vx": float(a_np[e, 43]),
                                "a_base_h": float(a_np[e, 46]),
                                "push_f": float(f_np[e]),
                                "pelvis_x": float(pel_np[e, 0]), "pelvis_y": float(pel_np[e, 1]),
                                "heading": float(head_np[e]),
                                "a_vy": float(a_np[e, 44]), "a_wz": float(a_np[e, 45]),
                                **(recov.trace_row(e) if recov else {}),
                            })
                        trace_csv.write(trows)
                    obs, _, term, trunc, _ = env.step(action)
                    global_step += 1
                    if views:
                        done_now = (term | trunc).detach().cpu().numpy().astype(bool)
                        for v in views:
                            rgb_all = None
                            for fe in film_envs:
                                if not alive[fe]:
                                    continue
                                if rgb_all is None:
                                    rgb_all = to_torch(base.scene[v].data.output["rgb"])[..., :3].detach().cpu().numpy()
                                frame = rgb_all[fe].astype(np.uint8)
                                if done_now[fe]:
                                    frame = last_frames.get((v, fe), frame)  # auto-reset already moved this env
                                writers[(v, fe)].write_frame(frame)
                                last_frames[(v, fe)] = frame
                                if t == own.snapshot_step and fe == film_envs[0]:
                                    from PIL import Image

                                    Image.fromarray(frame).save(os.path.join(out, "videos", f"snapshot_{v}_t{t}.png"))
                    push.post_step()

                    succ = reader.term("success")
                    drop = reader.term("object_dropped")
                    tout = reader.term("time_out")
                    done = (term | trunc).detach().cpu().numpy().astype(bool)
                    succ_np = succ.cpu().numpy().astype(bool) if succ is not None else np.zeros(N, bool)
                    drop_np = drop.cpu().numpy().astype(bool) if drop is not None else np.zeros(N, bool)
                    box_xyz = reader.box_pos().cpu().numpy()
                    box_z = box_xyz[:, 2]
                    pelvis_xyz = reader._body_pos()[:, reader.i_pelvis].cpu().numpy()
                    pelvis_z = pelvis_xyz[:, 2]
                    keep = alive & ~done  # positions after an auto-reset belong to the next episode
                    last_box[keep] = box_xyz[keep]
                    last_pelvis[keep] = pelvis_xyz[keep]
                    first = keep & np.isnan(box_start[:, 0])
                    box_start[first] = box_xyz[first]

                    # rest height (after settle) and lift detection, only for envs still in their first episode
                    settle_now = alive & (push.steps.cpu().numpy() == push.cfg.settle_steps)
                    rest_z[settle_now] = box_z[settle_now]
                    lifted_now = alive & ~done & ~np.isnan(rest_z) & (box_z - rest_z > 0.02)
                    lift_cnt = np.where(lifted_now, lift_cnt + 1, 0)
                    first_lift = alive & (lift_t < 0) & (lift_cnt >= 10)
                    lift_t[first_lift] = t
                    if sctx and first_lift.any():
                        sctx.on_lift(np.nonzero(first_lift)[0])
                    ref_now = alive & np.isnan(pelvis_ref) & (t >= 10)
                    pelvis_ref[ref_now] = pelvis_z[ref_now]
                    fall = alive & ~done & ~np.isnan(pelvis_ref) & (pelvis_z < pelvis_ref - own.fall_drop)

                    r = np.where(alive, -0.001 - own.jerk_coef * jerk - own.switch_cost * vol_switch, 0.0)
                    r += 2.0 * first_lift
                    ended = alive & (done | fall)
                    term_r = np.zeros(N)
                    for e in np.nonzero(ended)[0]:
                        if succ_np[e]:
                            outcome[e], term_r[e] = "success", 10.0
                        elif drop_np[e]:
                            outcome[e], term_r[e] = "drop", -3.0
                        elif fall[e]:
                            outcome[e], term_r[e] = "fall", -10.0
                        else:
                            outcome[e], term_r[e] = "timeout", -2.0
                        t_end[e] = t
                    r += term_r
                    ret += r
                    jerk_sum += np.where(alive, jerk, 0.0)
                    jerk_max = np.where(alive, np.maximum(jerk_max, jerk), jerk_max)
                    n_steps += alive
                    if ctx:
                        ctx.add_reward(r, own.gamma)
                        ctx.terminal(ended)
                    if sctx:
                        sctx.add_reward(r, own.gamma)
                        sctx.terminal(ended)
                    if ended.any():  # snapshot before the auto-reset hooks below wipe per-env state
                        snap.take(ended)
                    alive &= ~ended

                    reset_ids = base.reset_env_ids if hasattr(base, "reset_env_ids") else None
                    if reset_ids is not None and reset_ids.numel() > 0:
                        policy.reset(env_ids=reset_ids)
                        push.on_reset(reset_ids)
                    if not alive.any():
                        break

                if alive.any():
                    snap.take(alive)
                for v, w in writers.items():
                    for _ in range(50):  # hold the final frame for 1 s
                        if v in last_frames:
                            w.write_frame(last_frames[v])
                    w.close()
                wall = time.perf_counter() - t_batch
                fetch_ms = [1000 * x for x in gate.fetch_times]
                fetch_ms_all.extend(fetch_ms)
                onset, fired, disp = snap.onset, snap.fired, snap.disp
                contact, minw, nsw, nfo = snap.contact, snap.minw, snap.nsw, snap.nfo
                rows = []
                for e in range(N):
                    pushed = bool(fired[e] and push.cfg.apply)
                    recovered = pushed and lift_t[e] > onset[e] >= 0 and outcome[e] == "success"
                    rows.append(
                        {
                            "method": label, "cond": cond, "batch": b, "seed": seed, "env": e,
                            "outcome": outcome[e], "success": int(outcome[e] == "success"),
                            "t_end": int(t_end[e]), "lift_t": int(lift_t[e]), "lifted": int(lift_t[e] >= 0),
                            "trigger_fired": int(fired[e]), "pushed": int(pushed), "onset": int(onset[e]),
                            "push_disp_m": float(disp[e]) if fired[e] else float("nan"),
                            "recovered": int(recovered),
                            "recovery_s": float((lift_t[e] - onset[e]) / 50.0) if recovered else float("nan"),
                            "n_switch": int(nsw[e]), "n_forced": int(nfo[e]),
                            "jerk_mean": float(jerk_sum[e] / max(1, n_steps[e])), "jerk_max": float(jerk_max[e]),
                            "return": float(ret[e]), "steps": int(n_steps[e]),
                            "contact_dist_m": float(contact[e]), "min_wrist_dist_m": float(minw[e]),
                            "push_force_n": float(push.cfg.force_n) if push.cfg.apply else 0.0,
                            "box_end_x": float(last_box[e, 0]), "box_end_y": float(last_box[e, 1]), "box_end_z": float(last_box[e, 2]),
                            "box_travel_m": float(np.linalg.norm(last_box[e, :2] - box_start[e, :2])),
                            "pelvis_end_x": float(last_pelvis[e, 0]), "pelvis_end_y": float(last_pelvis[e, 1]),
                            "push_mode": push.mode_used,
                            "push_dv": float(push.cfg.delta_v) if push.cfg.apply else 0.0,
                            "teleport_dist_m": float(push.cfg.teleport_dist) if (push.cfg.apply and push.mode_used == "teleport") else 0.0,
                            "shove_dist_m": float(push.cfg.shove_dist) if (push.cfg.apply and push.mode_used == "shove") else 0.0,
                            "shove_steps": int(snap.shove_steps[e]), "shove_settled": int(snap.shove_settled[e]),
                            "push_trigger": push.cfg.trigger,
                            **{f"resid_disp_{s_}_m": float(snap.resid[e, j]) for j, s_ in enumerate(push.cfg.resid_steps)},
                            "contact_t": int(snap.contact_t[e]),
                            "fetch_ms_mean": float(np.mean(fetch_ms)) if fetch_ms else float("nan"),
                            "n_fetch": int(gate.n_fetch_calls), "batch_wall_s": float(wall),
                            "k": gate_cfg.k, "delay": gate_cfg.delay,
                            "success_30s": int(outcome[e] == "success" and 0 <= t_end[e] < std_max_len - 1),
                            "episode_steps": int(base.max_episode_length),
                            **(recov.episode_row(e) if recov else {}),
                            **({f"sched_n{p_}": int(sctx.n_dec[e, j]) for j, p_ in enumerate((8, 16, 50))} if sctx else {}),
                        }
                    )
                ep_csv.write(rows)
                if sctx:
                    sched_csv.write([{"method": label, "cond": cond, "batch": b, "seed": seed, **d} for d in sctx.log])
                    sctx.log.clear()
                n_succ = sum(r_["success"] for r_ in rows)
                n30 = sum(r_["success_30s"] for r_ in rows)
                ntrig = sum(r_.get("rec_triggered", 0) for r_ in rows)
                print(
                    f"[run] {label} {cond} batch {b} seed {seed}: success {n_succ}/{N} (within 30 s: {n30}), "
                    f"recovery triggered {ntrig}, outcomes {[r_['outcome'] for r_ in rows]}, "
                    f"pushed {sum(r_['pushed'] for r_ in rows)}, wall {wall:.0f}s, "
                    f"fetch {np.mean(fetch_ms) if fetch_ms else float('nan'):.0f}ms x{gate.n_fetch_calls}",
                    flush=True,
                )
                if sctx is not None and agent is not None and train:
                    agent.episodes += N
                    agent.save(own.qtable or os.path.join(out, "qtable.npz"))
                    print(f"[run] sched Q updates {sctx.n_updates}, mean|TD| {sctx.td_abs / max(1, sctx.n_updates):.4f}, "
                          f"eps {agent.epsilon():.3f}, episodes {agent.episodes}, decisions 8/16/50 "
                          f"{sctx.n_dec.sum(0).tolist()}", flush=True)
                elif agent is not None and train:
                    agent.episodes += N
                    agent.save(own.qtable or os.path.join(out, "qtable.npz"))
                    print(
                        f"[run] Q updates {ctx.n_updates}, mean|TD| {ctx.td_abs / max(1, ctx.n_updates):.4f}, "
                        f"eps {agent.epsilon():.3f}, episodes {agent.episodes}",
                        flush=True,
                    )

        _inference.__exit__(None, None, None)

        # run-level stats used by `analyze.py calibrate`
        np.savez(
            os.path.join(out, "run_stats.npz"),
            act_sum=act_sum, act_sq=act_sq, act_n=act_n,
            hand_samples=np.asarray(hand_samples, dtype=np.float32),
            fetch_ms=np.asarray(fetch_ms_all, dtype=np.float32),
            dn_scale_used=(1.0 / inv_scale.cpu().numpy()),
        )
        if ms_rows:
            np.save(os.path.join(out, "releases_ms.npy"), np.stack(ms_rows))
        print(f"[run] wrote {out}")
        if policy.is_remote:
            try:
                policy.shutdown_remote(kill_server=False)
            except Exception as exc:  # noqa: BLE001
                print(f"[run] shutdown_remote: {exc!r}")
        env.close()


if __name__ == "__main__":
    main()
