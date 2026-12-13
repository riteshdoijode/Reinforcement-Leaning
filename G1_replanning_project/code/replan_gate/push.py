"""Pre-contact box disturbance: a short horizontal force pulse, a velocity impulse, or a teleport of the box.

Trigger ('proximity'): the first step on which either wrist comes within ``trigger_dist`` of the box
centre while the box has not yet moved (no contact yet). In the nominal condition the same trigger is
evaluated but no force is applied, which gives a phase-matched 'virtual' onset for the d_n analysis.
Trigger ('time'): fire at ``time_step`` (force calibration, and the lasting-disturbance test).

Mode 'teleport' (lasting disturbance): the box root pose is shifted by ``teleport_dist`` along the push
direction and its velocity is zeroed, in one step. Unlike a push it does not slide back or bounce, so the
scene change lasts until the hands touch the box. Residual displacement from the pre-disturbance position is
logged ``resid_steps`` after onset to check that it really lasts.

Mode 'shove' (lasting disturbance by a real force): a horizontal force acts at the box's centre of mass along
the push direction, closed-loop: an invisible "hand" pushes the box at a target speed that tapers off near
``shove_dist`` (a PI speed loop whose integral learns the unknown friction) and lets go once it is there. The box
is stick-slip in this sim, so an open-loop pulse cannot land at a set distance. The force only pushes, and is
released at the goal, on timeout, or when a wrist comes close (it never fights the robot).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from replan_gate.sim_utils import SceneReader


@dataclass
class PushConfig:
    apply: bool = False
    """False = nominal condition (trigger still evaluated and logged, no force)."""
    mode: str = "force"
    """'force' (pulse via the wrench composer), 'velocity' (instant delta-v on the box), 'teleport'
    (box pose shifted by ``teleport_dist`` and velocity zeroed: a lasting displacement) or 'shove'
    (closed-loop force at the CoM that moves the box ``shove_dist`` and stops it there)."""
    force_n: float = 2.0
    pulse_steps: int = 5
    """Pulse duration in control steps (5 x 20 ms = 0.10 s)."""
    delta_v: float = 0.4
    """m/s, used when mode == 'velocity'."""
    teleport_dist: float = 0.04
    """m, used when mode == 'teleport'."""
    shove_dist: float = 0.15
    """m, target displacement along the push direction, used when mode == 'shove'."""
    shove_kv: float = 8.0
    """1/s, target speed toward the goal = clip(kv * remaining distance, vmin, vmax)."""
    shove_vmax: float = 0.3
    shove_vmin: float = 0.05
    """m/s, target-speed limits (vmin keeps it moving until the goal)."""
    shove_c1: float = 50.0
    shove_c2: float = 200.0
    """Speed loop, per kg of box: F = m * (c1 (v* - v) + integral of c2 (v* - v) dt). The integral learns the
    friction on the fly (the box's friction is not known). Picked offline on a Coulomb model refit to the force
    pilot and the first smoke run (m = 0.1 kg, mu ~ 1): lands within 5 mm, done in <= 43 steps (0.86 s)."""
    shove_amax: float = 50.0
    """m/s^2, force limit per kg (5 N for the 0.1 kg box). The force only ever pushes (never pulls back)."""
    shove_tol: float = 0.003
    """m, the force is released once the remaining distance is below this (= 'settled')."""
    shove_mu0: float = 1.5
    """Force before the box moves starts at mu0 * m * g and ramps up at shove_ramp * m * g per second until the box
    breaks away (smoke 3: static friction ~2.6 m g, sliding friction much lower, so the box lurched)."""
    shove_ramp: float = 6.0
    shove_cap: float = 1.0
    """After break-away the force never exceeds cap * (break-away force); the speed loop's integral restarts at
    0.5 * break-away force (sliding-friction guess)."""
    shove_upright_k: float = 5.0
    shove_upright_c: float = 0.3
    """Upright torque per kg, N m/rad and N m s/rad (a flat paddle on the box's face): keeps the box from tipping or
    hopping while it is pushed. 0 = off."""
    shove_measure_base: bool = False
    """Measure progress at the box's base instead of its CoM (smoke 5: worse, it delays break-away detection)."""
    shove_aim: float = 0.01
    """m added to the target while pushing: the box leans forward while braking and rocks back ~1-2 cm after the
    force lets go (smoke 4), so it is aimed 1 cm past shove_dist."""
    shove_push_height: float = 0.01
    """m above the box's bottom where the force acts (< 0 = at the centre of mass). Smoke test 2 showed a force
    at the CoM tips this box over (mu ~ 1 and the box is about as wide as it is tall), so it is pushed at its base."""
    box_half_height: float = 0.0707
    """m, box centre height above its support when resting (scene default pose z)."""
    shove_max_steps: int = 75
    """Control steps (75 x 20 ms = 1.5 s) after which the force is released whatever the state."""
    shove_release_dist: float = 0.30
    """m, release the force at once if a wrist comes this close to the box."""
    shove_mass: float = 0.0
    """kg; 0 = read the box mass from the sim (fallback 0.5 kg)."""
    control_dt: float = 0.02
    trigger: str = "proximity"
    trigger_dist: float = 0.38
    """Wrist-to-box-centre distance (m) that fires the trigger. Calibrate in the pilot."""
    time_step: int = 50
    settle_steps: int = 25
    """Steps after reset before the box rest pose is recorded and the trigger is armed."""
    moved_tol: float = 0.005
    """Box displacement (m) treated as 'already touched'."""
    direction: str = "random_y"
    """'random_y' (+/-y world, sideways along the shelf), '+y' or '-y'."""
    disp_window: int = 25
    """Displacement caused by the push is measured over this many steps after onset (0.5 s)."""
    resid_steps: tuple = (25, 50)
    """Residual box displacement (xy, from the position at onset) is logged this many steps after onset."""


class PushController:
    def __init__(self, env, cfg: PushConfig, seed: int = 0, object_name: str = "brown_box"):
        self.cfg = cfg
        self.reader = SceneReader(env, object_name)
        self.n = env.unwrapped.num_envs
        self.device = env.unwrapped.device
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.mode_used = cfg.mode
        self.reset_all()

    def reseed(self, seed: int) -> None:
        """Re-seed the push-direction RNG (one call per batch keeps directions paired across methods)."""
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.reset_all()

    def reset_all(self) -> None:
        n, dev = self.n, self.device
        self.steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.rest = torch.zeros((n, 3), device=dev)
        self.armed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fired = torch.zeros(n, dtype=torch.bool, device=dev)
        self.onset = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.pulse_left = torch.zeros(n, dtype=torch.long, device=dev)
        sign = torch.where(torch.rand(n, generator=self.gen) < 0.5, -1.0, 1.0)
        if self.cfg.direction == "+y":
            sign = torch.ones(n)
        elif self.cfg.direction == "-y":
            sign = -torch.ones(n)
        self.dir = torch.zeros((n, 3), device=dev)
        self.dir[:, 1] = sign.to(dev)
        self.min_wrist_dist = torch.full((n,), float("inf"), device=dev)
        self.contact_dist = torch.full((n,), float("nan"), device=dev)
        self.pos_at_onset = torch.zeros((n, 3), device=dev)
        self.max_disp_after = torch.zeros(n, device=dev)
        self.resid = torch.full((n, len(self.cfg.resid_steps)), float("nan"), device=dev)
        self.contact_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.prev_box = torch.full((n, 3), float("nan"), device=dev)
        self.f_now = torch.zeros(n, device=dev)
        self.shove_fi = torch.zeros(n, device=dev)
        self.shove_fb = torch.zeros(n, device=dev)
        self.shove_still = torch.zeros(n, dtype=torch.long, device=dev)
        self.shove_capf = torch.full((n,), float(self.cfg.shove_cap), device=dev)
        self.prev_base = torch.full((n, 3), float("nan"), device=dev)
        self.base_at_onset = torch.zeros((n, 3), device=dev)
        self.shove_steps = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.shove_settled = torch.zeros(n, dtype=torch.bool, device=dev)

    # ----------------------------------------------------------------- per step
    def pre_step(self) -> None:
        """Call before env.step(): arms/fires the trigger and applies the pulse."""
        cfg = self.cfg
        box = self.reader.box_pos()
        lw, rw = self.reader.wrists()
        dist = torch.minimum((lw - box).norm(dim=-1), (rw - box).norm(dim=-1))
        self.min_wrist_dist = torch.minimum(self.min_wrist_dist, dist)

        newly_settled = (self.steps == cfg.settle_steps)
        self.rest[newly_settled] = box[newly_settled]
        self.armed |= newly_settled
        moved = (box - self.rest).norm(dim=-1)
        # first time the box moves (proxy for first contact): remember the wrist distance
        # first contact = first time the box moves while the robot is close; independent of the (virtual) trigger.
        # Only meaningful in nominal runs (in push runs the pulse itself moves the box).
        first_contact = self.armed & (moved > cfg.moved_tol) & torch.isnan(self.contact_dist) & (self.pulse_left == 0)
        self.contact_dist[first_contact] = dist[first_contact]
        self.contact_step[first_contact] = self.steps[first_contact]

        if cfg.trigger == "proximity":
            fire = self.armed & ~self.fired & (dist < cfg.trigger_dist) & (moved < cfg.moved_tol)
        else:
            fire = self.armed & ~self.fired & (self.steps >= cfg.time_step)
        if fire.any():
            self.fired |= fire
            self.onset[fire] = self.steps[fire]
            self.pos_at_onset[fire] = box[fire]
            if cfg.apply:
                self.pulse_left[fire] = {"force": cfg.pulse_steps, "shove": cfg.shove_max_steps}.get(cfg.mode, 1)
                if cfg.mode == "shove":
                    self.shove_fi[fire] = 0.0
                    self.shove_fb[fire] = 0.0
                    self.shove_still[fire] = 0
                    self.shove_capf[fire] = cfg.shove_cap
                    self.shove_steps[fire] = 0
                    self.shove_settled[fire] = False

        if cfg.apply and cfg.mode == "shove":
            self._shove_step(box, dist)
        else:
            active = self.pulse_left > 0
            if cfg.apply:
                self._apply(active)
            self.pulse_left[active] -= 1
            ended = active & (self.pulse_left == 0)
            if cfg.apply and cfg.mode == "force" and ended.any():
                self._clear(ended)
        self.prev_box = box.clone()

        pushed = self.fired & (self.steps - self.onset <= cfg.disp_window)
        if pushed.any():
            disp = (box - self.pos_at_onset).norm(dim=-1)
            self.max_disp_after[pushed] = torch.maximum(self.max_disp_after[pushed], disp[pushed])
        # residual displacement (does the disturbance last?), read before this step's physics
        for j, s in enumerate(cfg.resid_steps):
            at = self.fired & (self.steps - self.onset == s)
            if at.any():
                self.resid[at, j] = (box[at, :2] - self.pos_at_onset[at, :2]).norm(dim=-1)

    def post_step(self) -> None:
        self.steps += 1

    def on_reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        if self.cfg.apply and self.cfg.mode in ("force", "shove"):
            self._clear_ids(env_ids)
        self.steps[env_ids] = 0
        self.armed[env_ids] = False
        self.fired[env_ids] = False
        self.onset[env_ids] = -1
        self.pulse_left[env_ids] = 0
        self.min_wrist_dist[env_ids] = float("inf")
        self.contact_dist[env_ids] = float("nan")
        self.max_disp_after[env_ids] = 0.0
        self.resid[env_ids] = float("nan")
        self.contact_step[env_ids] = -1
        self.prev_box[env_ids] = float("nan")
        self.f_now[env_ids] = 0.0
        self.shove_fi[env_ids] = 0.0
        self.shove_fb[env_ids] = 0.0
        self.shove_steps[env_ids] = -1
        self.shove_settled[env_ids] = False

    # ----------------------------------------------------------------- physics
    def _apply(self, mask: torch.Tensor) -> None:
        if not mask.any():
            return
        ids = mask.nonzero(as_tuple=True)[0]
        box = self.reader.box
        if self.cfg.mode == "teleport":
            self._teleport(ids)
            return
        if self.cfg.mode == "force":
            forces = (self.dir[ids] * self.cfg.force_n).unsqueeze(1)  # (m, 1 body, 3)
            torques = torch.zeros_like(forces)
            try:
                box.set_external_force_and_torque(forces, torques, env_ids=ids, is_global=True)
                return
            except Exception as exc:  # API drift: fall back to an equivalent velocity impulse
                print(f"[push] force API failed ({exc!r}); switching to velocity impulse")
                self.mode_used = "velocity"
                self.cfg.mode = "velocity"
                self.pulse_left[ids] = 1
        from replan_gate.sim_utils import to_torch

        vel = to_torch(box.data.root_vel_w)[ids].clone() if hasattr(box.data, "root_vel_w") else torch.zeros(
            (ids.numel(), 6), device=self.device
        )
        vel[:, :3] += self.dir[ids] * self.cfg.delta_v
        if hasattr(box, "write_root_velocity_to_sim_index"):
            box.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        else:
            box.write_root_velocity_to_sim(vel, env_ids=ids)

    def box_mass(self) -> float:
        """Box mass (kg) from the sim, cached; cfg.shove_mass > 0 overrides; 0.5 kg if it cannot be read."""
        if getattr(self, "_mass", None) is None:
            m = float(self.cfg.shove_mass)
            if m <= 0:
                try:
                    from replan_gate.sim_utils import to_torch

                    m = float(to_torch(self.reader.box.data.body_mass).reshape(-1)[0])
                except Exception as exc:  # noqa: BLE001
                    print(f"[push] could not read box mass ({exc!r}); using 0.5 kg")
                    m = 0.5
            self._mass = m
            c = self.cfg
            print(f"[push] shove: box mass {m:.3f} kg, speed loop {m * c.shove_c1:.2f} N/(m/s) + "
                  f"integral {m * c.shove_c2:.2f} N/m, fmax {m * c.shove_amax:.2f} N, "
                  f"target speed <= {c.shove_vmax} m/s", flush=True)
        return self._mass

    def _shove_step(self, box: torch.Tensor, dist: torch.Tensor) -> None:
        """One control step of the closed-loop push (mode 'shove'); force acts at the CoM, along self.dir."""
        cfg = self.cfg
        act = self.pulse_left > 0
        if not act.any():
            self.f_now.zero_()
            return
        m = self.box_mass()
        base = box - cfg.box_half_height * self._up() if cfg.shove_measure_base else box
        first = act & (self.shove_steps == 0)
        self.base_at_onset = torch.where(first.unsqueeze(-1), base, self.base_at_onset)
        s = ((base - self.base_at_onset) * self.dir).sum(dim=-1)  # progress along the push direction (m)
        v = ((base - self.prev_base) * self.dir).sum(dim=-1) / cfg.control_dt
        v = torch.nan_to_num(v, nan=0.0) * (~first).float()
        self.prev_base = base.clone()
        e = cfg.shove_dist + cfg.shove_aim - s
        settled = act & (e <= cfg.shove_tol)
        done = settled | (act & (self.pulse_left <= 1)) | (act & (dist < cfg.shove_release_dist))
        v_star = (cfg.shove_kv * e).clamp(cfg.shove_vmin, cfg.shove_vmax)
        fmax = m * cfg.shove_amax
        g = 9.81
        # too slow after break-away for 3 steps: allow more force (cap +0.1); if it has stopped, ramp up again
        slow = act & (self.shove_fb > 0) & (v < 0.5 * v_star)
        self.shove_still = torch.where(slow, self.shove_still + 1, torch.zeros_like(self.shove_still))
        bump = self.shove_still >= 3
        self.shove_capf = torch.where(bump, (self.shove_capf + 0.1).clamp(max=1.0), self.shove_capf)
        self.shove_still = torch.where(bump, torch.zeros_like(self.shove_still), self.shove_still)
        self.shove_fb = torch.where(bump & (v.abs() < 0.005), torch.zeros_like(self.shove_fb), self.shove_fb)
        stuck = act & (self.shove_fb <= 0)
        moved = stuck & ((v > 0.01) | ((s > 0.002) & (self.shove_still == 0) & (self.shove_steps <= 0)))
        # break-away: remember the force that got it going; restart the integral at a sliding-friction guess
        self.shove_fb = torch.where(moved, self.f_now.clamp(min=m * g * cfg.shove_mu0), self.shove_fb)
        self.shove_fi = torch.where(moved, 0.5 * self.shove_fb, self.shove_fi)
        stuck = stuck & ~moved
        f_ramp = torch.where(self.f_now > 0, self.f_now + m * g * cfg.shove_ramp * cfg.control_dt,
                             torch.full_like(self.f_now, m * g * cfg.shove_mu0)).clamp(max=fmax)
        fi = (self.shove_fi + m * cfg.shove_c2 * (v_star - v) * cfg.control_dt).clamp(min=0.0)
        fi = torch.minimum(fi, torch.where(self.shove_fb > 0, self.shove_capf * self.shove_fb, torch.full_like(fi, fmax)))
        self.shove_fi = torch.where(act & ~stuck, fi, self.shove_fi)
        f_pi = (self.shove_fi + m * cfg.shove_c1 * (v_star - v)).clamp(min=0.0)
        f_pi = torch.minimum(f_pi, torch.where(self.shove_fb > 0, self.shove_capf * self.shove_fb, torch.full_like(f_pi, fmax)))
        f = torch.where(stuck, f_ramp, f_pi)
        go = act & ~done
        self.f_now = torch.where(go, f, torch.zeros_like(f))
        if go.any():
            ids = go.nonzero(as_tuple=True)[0]
            forces = (self.dir[ids] * self.f_now[ids].unsqueeze(-1)).unsqueeze(1)  # (m, 1 body, 3), world frame
            kw = {}
            if cfg.shove_push_height >= 0:  # act at the box's base: world point below the CoM
                com = self._com_w()[ids].clone()
                com[:, 2] += cfg.shove_push_height - cfg.box_half_height
                kw["positions"] = com.unsqueeze(1)
            torques = torch.zeros_like(forces)
            if cfg.shove_upright_k > 0:
                torques[:, 0] = self._upright_torque(m)[ids]
            self.reader.box.set_external_force_and_torque(forces, torques, env_ids=ids, is_global=True, **kw)
            self.shove_steps[ids] += 1
            self.pulse_left[ids] -= 1
        if done.any():
            ids = done.nonzero(as_tuple=True)[0]
            self._clear_ids(ids)
            self.pulse_left[ids] = 0
            self.shove_settled[ids] = settled[ids]
            # the shoved pose is the new resting pose: 'first contact' then means the hands moving the box
            self.rest[ids] = box[ids]

    def _up(self) -> torch.Tensor:
        """Box up-axis (body z) in the world frame."""
        from replan_gate.sim_utils import to_torch

        q = to_torch(self.reader.box.data.root_pose_w)[:, 3:7]  # x y z w
        x, y, z, w = q.unbind(-1)
        up = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=-1)
        if not torch.isfinite(up).all() or (q.abs().sum(-1) == 0).any():  # fake envs without a quaternion
            up = torch.zeros_like(up)
            up[:, 2] = 1.0
        return up

    def _upright_torque(self, m: float) -> torch.Tensor:
        """World torque that turns the box's up-axis back to world z (roll/pitch only) with damping."""
        from replan_gate.sim_utils import to_torch

        data = self.reader.box.data
        up = self._up()
        if hasattr(data, "root_ang_vel_w"):
            om = to_torch(data.root_ang_vel_w)[:, :3].clone()
        elif hasattr(data, "root_vel_w"):
            om = to_torch(data.root_vel_w)[:, 3:6].clone()
        else:
            om = torch.zeros_like(up)
        om[:, 2] = 0.0  # leave yaw alone
        zw = torch.zeros_like(up)
        zw[:, 2] = 1.0
        tau = m * (self.cfg.shove_upright_k * torch.cross(up, zw, dim=-1) - self.cfg.shove_upright_c * om)
        return tau.clamp(-3.0 * m, 3.0 * m)

    def _com_w(self) -> torch.Tensor:
        """Box centre-of-mass position (world); falls back to the root position."""
        from replan_gate.sim_utils import to_torch

        data = self.reader.box.data
        if hasattr(data, "root_com_pose_w"):
            return to_torch(data.root_com_pose_w)[:, :3]
        return self.reader.box_pos()

    def _teleport(self, ids: torch.Tensor) -> None:
        """Shift the box root pose by teleport_dist along the push direction and zero its velocity."""
        from replan_gate.sim_utils import to_torch

        box = self.reader.box
        pose = to_torch(box.data.root_pose_w)[ids].clone()  # (m, 7): x y z qx qy qz qw, world frame
        offset = self.dir[ids].to(pose.dtype) * self.cfg.teleport_dist
        pose[:, :3] += offset
        if hasattr(box, "write_root_pose_to_sim_index"):
            box.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        else:
            box.write_root_pose_to_sim(pose, env_ids=ids)
        zeros = torch.zeros((ids.numel(), 6), device=pose.device, dtype=pose.dtype)
        if hasattr(box, "write_root_velocity_to_sim_index"):
            box.write_root_velocity_to_sim_index(root_velocity=zeros, env_ids=ids)
        else:
            box.write_root_velocity_to_sim(zeros, env_ids=ids)
        # the teleported pose is the new resting pose: 'first contact' then means the hands moving the box
        self.rest[ids] += offset.to(self.rest.dtype)

    def _clear(self, mask: torch.Tensor) -> None:
        self._clear_ids(mask.nonzero(as_tuple=True)[0])

    def _clear_ids(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0 or self.mode_used not in ("force", "shove"):
            return
        zeros = torch.zeros((ids.numel(), 1, 3), device=self.device)
        try:
            self.reader.box.set_external_force_and_torque(zeros, zeros, env_ids=ids, is_global=True)
        except Exception as exc:
            print(f"[push] could not clear force: {exc!r}")
