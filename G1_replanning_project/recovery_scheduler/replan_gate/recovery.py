"""Box-moved recovery: notice that the box moved, walk to line up with it again, then hand back to GR00T.

The user's idea (2026-12-09): "the robot moves back, then decides a new path and then executes that path."

  1. DETECT  the box has moved more than ``detect_dist`` from where it was at ``ref_step``, while both hands are
             still well away from it (so the robot's own grasp never counts). The box position is read straight
             from the simulator; a real robot would need a camera-based box tracker for this step.
  2. BACK    if the robot has already walked toward the shelf, it walks backward to its start line first.
  3. SIDE    it then walks (sideways, mostly) to its start pose shifted by the same amount as the box moved,
             so the box is again where it was relative to the robot at the start. Walking uses the robot's own
             walking controller through the velocity command channels of the action (``navigate_cmd``:
             forward speed, sideways speed, turn rate, in the robot's frame). The arms go back to the posture
             GR00T commanded at step 0.
  4. SETTLE  stand still for ``settle_steps``.
  5. HANDOFF GR00T (frozen, not retrained) takes over again with a fresh plan: the buffered chunk is dropped and a new
             one is requested from the current camera image. From GR00T's point of view the box is in the usual
             spot, as at the start of an episode.

Pure torch on the action side; reads robot/box state through SceneReader. One instance serves all envs of a batch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from replan_gate.sim_utils import to_torch

IDLE, BACK, SIDE, SETTLE, DONE = 0, 1, 2, 3, 4
PHASES = ("idle", "back", "side", "settle", "done")


@dataclass
class RecoveryConfig:
    ref_step: int = 20
    """Step at which the box and robot reference poses are recorded (the disturbance comes at step 25)."""
    detect_dist: float = 0.05
    """m, box xy displacement from its reference pose that counts as 'the box moved'."""
    hands_clear: float = 0.36
    """m; detection is switched off for the episode once a wrist comes this close to where the box was at ref_step
    (the robot's own grasp moves the box too). First hand contact in 140 earlier 1 kg runs came at wrist distances
    0.21-0.34 m; at step 25 the wrists are ~0.42 m away. (0.25 m gave one false trigger: the hands nudged the box 5 cm
    into the shelf.) Measured to the box's reference position, not its current one: a 15 cm move toward -y brings the
    box ~3 cm closer to the right hand, which switched detection off in 4/5 late-move episodes (v1 of this check)."""
    back_tol: float = 0.03
    """m; walk back first if the pelvis is more than this far ahead of its target (toward the shelf)."""
    back_done: float = 0.01
    """m; the back-up phase ends when the pelvis is within this of the target's start line."""
    pos_tol: float = 0.02
    """m; lined up when the pelvis is within this of its target ..."""
    yaw_tol: float = 0.05
    """rad (~3 deg) ... and its heading within this of the start heading ..."""
    hold_steps: int = 5
    """... for this many steps in a row."""
    kp: float = 1.5
    """1/s, walking speed per metre of remaining distance."""
    kyaw: float = 1.5
    """1/s, turn rate per radian of heading error."""
    vmax_x: float = 0.25
    vmax_y: float = 0.25
    wmax: float = 0.4
    vmin: float = 0.08
    """m/s, smallest walking command while not lined up (the walking controller ignores tiny commands)."""
    settle_steps: int = 25
    """Steps standing still (zero walking command) before GR00T takes over again (25 = 0.5 s)."""
    max_steps: int = 300
    """Steps after which the walk is cut short (then settle and hand back anyway; logged as 'aborted')."""
    arm_blend: int = 20
    """Steps over which the arm targets move from the current action to GR00T's step-0 posture."""


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class BoxMovedRecovery:
    """Per-env state machine that overrides GR00T's actions while the robot re-aligns with a moved box."""

    def __init__(self, cfg: RecoveryConfig, reader, nav_ch: list[int], n_joints: int, extra_ch: list[int], device):
        self.cfg = cfg
        self.reader = reader
        self.robot = reader.robot
        self.n = reader.base.num_envs
        self.device = torch.device(device)
        self.nav_ch = torch.as_tensor(nav_ch, dtype=torch.long, device=self.device)
        assert self.nav_ch.numel() == 3, f"expected 3 walking-command channels, got {nav_ch}"
        self.n_joints = n_joints
        self.extra_ch = torch.as_tensor(extra_ch, dtype=torch.long, device=self.device)  # base height + torso rpy
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        n, dev = self.n, self.device
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.armed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.used = torch.zeros(n, dtype=torch.bool, device=dev)
        self.home = None  # (n, A) GR00T's step-0 action per env
        self.a_start = None
        self.box_ref = torch.zeros((n, 2), device=dev)
        self.box_ref3 = torch.zeros((n, 3), device=dev)
        self.pel_ref = torch.zeros((n, 2), device=dev)
        self.yaw_ref = torch.zeros(n, device=dev)
        self.target = torch.zeros((n, 2), device=dev)
        self.ok_cnt = torch.zeros(n, dtype=torch.long, device=dev)
        self.settle_left = torch.zeros(n, dtype=torch.long, device=dev)
        self.cmd = torch.zeros((n, 3), device=dev)
        self.e_f = torch.zeros(n, device=dev)
        self.e_l = torch.zeros(n, device=dev)
        # per-episode log
        self.trig_t = np.full(n, -1)
        self.done_t = np.full(n, -1)
        self.walk_end_t = np.full(n, -1)
        self.backed = np.zeros(n, dtype=bool)
        self.aborted = np.zeros(n, dtype=bool)
        self.box_disp = np.full((n, 2), np.nan)
        self.err_before = np.full(n, np.nan)
        self.err_after = np.full(n, np.nan)
        self.yaw_after_deg = np.full(n, np.nan)
        self.rel_err_after = np.full((n, 2), np.nan)  # box position in the robot frame vs at the start: (fwd, left)
        self.rel_err_before = np.full((n, 2), np.nan)
        self.pel_fwd_at_trig = np.full(n, np.nan)

    # ------------------------------------------------------------------ sim reads
    def _pelvis_xy(self) -> torch.Tensor:
        return self.reader._body_pos()[:, self.reader.i_pelvis, :2].to(self.device).float().clone()

    def _heading(self) -> torch.Tensor:
        return to_torch(self.robot.data.heading_w).to(self.device).float().clone().reshape(-1)

    def _box_xy(self) -> torch.Tensor:
        return self.reader.box_pos()[:, :2].to(self.device).float()

    @staticmethod
    def _to_body(v_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(yaw), torch.sin(yaw)
        return torch.stack((c * v_w[:, 0] + s * v_w[:, 1], -s * v_w[:, 0] + c * v_w[:, 1]), dim=-1)

    def _rel_box(self, box, pel, yaw) -> torch.Tensor:
        """Box position in the robot's frame (forward, left)."""
        return self._to_body(box - pel, yaw)

    # ------------------------------------------------------------------ main
    def step(self, t: int, action: torch.Tensor, alive: np.ndarray) -> np.ndarray:
        """Called after GR00T's action for step t is computed, before env.step. Overrides `action` in place for
        envs in recovery. Returns the env ids that finished recovery on this step (their GR00T plan must be
        dropped so the next action comes from a fresh query)."""
        cfg = self.cfg
        dev = self.device
        act = action  # (n, A), modified in place
        alive_t = torch.as_tensor(alive, device=dev)
        if t == 0 or self.home is None:
            self.home = act.detach().to(dev).float().clone()
            self.a_start = self.home.clone()
        box = self._box_xy()
        pel = self._pelvis_xy()
        yaw = self._heading()

        if t == cfg.ref_step:
            self.box_ref = box.clone()
            self.box_ref3 = self.reader.box_pos().to(dev).float().clone()
            self.pel_ref = pel.clone()
            self.yaw_ref = yaw.clone()
            self.armed = alive_t.clone()

        finished = np.zeros(0, dtype=np.int64)
        if t > cfg.ref_step:
            # --- detect
            lw, rw = self.reader.wrists()
            lw, rw = lw.to(dev).float(), rw.to(dev).float()
            wd = torch.minimum((lw - self.box_ref3).norm(dim=-1), (rw - self.box_ref3).norm(dim=-1))
            self.armed &= wd > cfg.hands_clear
            disp = box - self.box_ref
            trig = self.armed & ~self.used & alive_t & (self.phase == IDLE) & (disp.norm(dim=-1) > cfg.detect_dist)
            if trig.any():
                ids = trig.nonzero(as_tuple=True)[0]
                self.target[ids] = self.pel_ref[ids] + disp[ids]
                f0 = torch.stack((torch.cos(self.yaw_ref), torch.sin(self.yaw_ref)), dim=-1)
                e_f = ((self.target - pel) * f0).sum(-1)
                back = trig & (e_f < -cfg.back_tol)
                self.phase[trig] = SIDE
                self.phase[back] = BACK
                self.used |= trig
                self.armed &= ~trig
                self.a_start[ids] = act[ids].detach().to(dev).float()
                self.ok_cnt[ids] = 0
                ids_np = ids.cpu().numpy()
                self.trig_t[ids_np] = t
                self.backed[back.cpu().numpy()] = True
                self.box_disp[ids_np] = disp[ids].cpu().numpy()
                self.err_before[ids_np] = (self.target[ids] - pel[ids]).norm(dim=-1).cpu().numpy()
                self.pel_fwd_at_trig[ids_np] = (-e_f[ids]).cpu().numpy()  # >0: robot ahead of its start line
                rel0 = self._rel_box(self.box_ref, self.pel_ref, self.yaw_ref)
                rel_now = self._rel_box(box, pel, yaw)
                self.rel_err_before[ids_np] = (rel_now - rel0)[ids].cpu().numpy()
                for e in ids_np:
                    print(f"[rec] t={t} env {e}: box moved ({disp[e, 0]:+.3f}, {disp[e, 1]:+.3f}) m, "
                          f"robot {self.pel_fwd_at_trig[e]:+.3f} m ahead of its start line -> "
                          f"{'back up, then ' if self.backed[e] else ''}walk to "
                          f"({self.target[e, 0]:+.3f}, {self.target[e, 1]:+.3f})", flush=True)

            # --- walking command for BACK / SIDE
            f0 = torch.stack((torch.cos(self.yaw_ref), torch.sin(self.yaw_ref)), dim=-1)
            l0 = torch.stack((-torch.sin(self.yaw_ref), torch.cos(self.yaw_ref)), dim=-1)
            e_w = self.target - pel
            self.e_f = (e_w * f0).sum(-1)
            self.e_l = (e_w * l0).sum(-1)
            yaw_err = _wrap(self.yaw_ref - yaw)
            back_ph = self.phase == BACK
            side_ph = self.phase == SIDE
            # back-up phase: only the forward/backward part of the error (keep clear of the shelf before sidestepping)
            v_w = torch.where(back_ph.unsqueeze(-1), (cfg.kp * self.e_f).unsqueeze(-1) * f0, cfg.kp * e_w)
            v_b = self._to_body(v_w, yaw)
            v_b[:, 0] = v_b[:, 0].clamp(-cfg.vmax_x, cfg.vmax_x)
            v_b[:, 1] = v_b[:, 1].clamp(-cfg.vmax_y, cfg.vmax_y)
            sp = v_b.norm(dim=-1, keepdim=True)
            far = torch.where(back_ph, self.e_f.abs() > cfg.back_done, e_w.norm(dim=-1) > cfg.pos_tol)
            boost = far.unsqueeze(-1) & (sp < cfg.vmin) & (sp > 1e-6)
            v_b = torch.where(boost, v_b * (cfg.vmin / sp.clamp_min(1e-6)), v_b)
            w = (cfg.kyaw * yaw_err).clamp(-cfg.wmax, cfg.wmax)
            self.cmd = torch.cat((v_b, w.unsqueeze(-1)), dim=-1)

            # phase transitions
            back_done = back_ph & (self.e_f > -cfg.back_done)
            self.phase[back_done] = SIDE
            ok = side_ph & (e_w.norm(dim=-1) < cfg.pos_tol) & (yaw_err.abs() < cfg.yaw_tol)
            self.ok_cnt = torch.where(ok, self.ok_cnt + 1, torch.zeros_like(self.ok_cnt))
            walking = (self.phase == BACK) | (self.phase == SIDE)
            trig_t_dev = torch.as_tensor(self.trig_t, device=dev)
            timeout = walking & (t - trig_t_dev >= cfg.max_steps)
            arrive = (side_ph & (self.ok_cnt >= cfg.hold_steps)) | timeout
            if arrive.any():
                ids_np = arrive.nonzero(as_tuple=True)[0].cpu().numpy()
                self.phase[arrive] = SETTLE
                self.settle_left[arrive] = cfg.settle_steps
                self.walk_end_t[ids_np] = t
                self.aborted[timeout.cpu().numpy()] = True
            # settle: stand still
            settle = self.phase == SETTLE
            self.cmd[settle] = 0.0
            self.settle_left[settle] -= 1
            fin = settle & (self.settle_left <= 0)
            if fin.any():
                ids = fin.nonzero(as_tuple=True)[0]
                self.phase[fin] = DONE
                ids_np = ids.cpu().numpy()
                self.done_t[ids_np] = t
                self.err_after[ids_np] = (self.target[ids] - pel[ids]).norm(dim=-1).cpu().numpy()
                self.yaw_after_deg[ids_np] = np.degrees(_wrap(yaw - self.yaw_ref)[ids].cpu().numpy())
                rel0 = self._rel_box(self.box_ref, self.pel_ref, self.yaw_ref)
                rel_now = self._rel_box(box, pel, yaw)
                self.rel_err_after[ids_np] = (rel_now - rel0)[ids].cpu().numpy()
                for e in ids_np:
                    print(f"[rec] t={t} env {e}: handing back to GR00T after {t - self.trig_t[e]} steps "
                          f"({'ABORTED walk, ' if self.aborted[e] else ''}pelvis error {self.err_after[e] * 100:.1f} cm, "
                          f"heading {self.yaw_after_deg[e]:+.1f} deg, box vs start in robot frame "
                          f"fwd {self.rel_err_after[e, 0] * 100:+.1f} cm, left {self.rel_err_after[e, 1] * 100:+.1f} cm)",
                          flush=True)
                finished = ids_np

        # --- override the action for envs in recovery
        active = alive_t & ((self.phase == BACK) | (self.phase == SIDE) | (self.phase == SETTLE))
        if active.any():
            ids = active.nonzero(as_tuple=True)[0]
            trig_t_dev = torch.as_tensor(self.trig_t, device=dev)[ids]
            wgt = ((t - trig_t_dev + 1).float() / max(1, cfg.arm_blend)).clamp(0.0, 1.0).unsqueeze(-1)
            j = slice(0, self.n_joints)
            new = act[ids].detach().to(dev).float().clone()
            new[:, j] = (1.0 - wgt) * self.a_start[ids, j] + wgt * self.home[ids, j]
            if self.extra_ch.numel():
                new[:, self.extra_ch] = self.home[ids][:, self.extra_ch]
            new[:, self.nav_ch] = self.cmd[ids]
            act[ids] = new.to(act.device, act.dtype)
        return finished

    def in_recovery(self) -> np.ndarray:
        return ((self.phase == BACK) | (self.phase == SIDE) | (self.phase == SETTLE)).cpu().numpy()

    def episode_row(self, e: int) -> dict:
        fin = self.done_t[e] >= 0
        return {
            "rec_triggered": int(self.trig_t[e] >= 0),
            "rec_trig_t": int(self.trig_t[e]),
            "rec_walk_end_t": int(self.walk_end_t[e]),
            "rec_handoff_t": int(self.done_t[e]),
            "rec_steps": int(self.done_t[e] - self.trig_t[e]) if fin else -1,
            "rec_backed_up": int(self.backed[e]),
            "rec_aborted": int(self.aborted[e]),
            "rec_box_dx_m": float(self.box_disp[e, 0]),
            "rec_box_dy_m": float(self.box_disp[e, 1]),
            "rec_robot_ahead_m": float(self.pel_fwd_at_trig[e]),
            "rec_err_before_m": float(self.err_before[e]),
            "rec_err_after_m": float(self.err_after[e]),
            "rec_heading_after_deg": float(self.yaw_after_deg[e]),
            "rec_box_rel_fwd_before_m": float(self.rel_err_before[e, 0]),
            "rec_box_rel_left_before_m": float(self.rel_err_before[e, 1]),
            "rec_box_rel_fwd_after_m": float(self.rel_err_after[e, 0]),
            "rec_box_rel_left_after_m": float(self.rel_err_after[e, 1]),
        }

    def trace_row(self, e: int) -> dict:
        return {
            "rec_phase": PHASES[int(self.phase[e])],
            "rec_cmd_vx": float(self.cmd[e, 0]), "rec_cmd_vy": float(self.cmd[e, 1]), "rec_cmd_wz": float(self.cmd[e, 2]),
            "rec_e_fwd": float(self.e_f[e]), "rec_e_left": float(self.e_l[e]),
        }
