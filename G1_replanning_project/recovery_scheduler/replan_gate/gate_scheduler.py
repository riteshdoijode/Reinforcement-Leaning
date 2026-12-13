"""GateScheduler: query GR00T at a fixed rate with simulated latency, then KEEP or SWITCH plans.

Drop-in replacement for Arena's ``ActionChunkScheduler`` (same ``get_action(fetch_fn, hold_action)`` call).
Pure torch, no Isaac imports, so it can be unit-tested on its own.

Timeline (global control step t, 50 Hz):
  * every ``k`` steps a new chunk N is requested for all envs from the obs at step t;
  * it is *released* ``delay`` steps later (simulating asynchronous inference latency);
  * at release, N[delay + j] and the executing plan P[idx + j] refer to the same future step,
    so their difference over a window is the plan-change signal d_n;
  * the gate decides KEEP (continue P) or SWITCH (P <- N, starting at index ``delay``).

Modes
  chunk      shipped behaviour: run all ``chunk_len`` actions, then fetch synchronously (no delay, no gate)
  always     switch at every release (the "query as often as you want" baseline)
  crossfade  switch at every release, linearly blending old->new over ``crossfade_len`` steps (RTC-lite)
  threshold  switch iff d_n > ``dn_threshold`` or plan age > ``max_age``
  qgate      ask ``decide_fn`` (e.g. a Q-table) at every release
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

MODES = ("chunk", "always", "crossfade", "threshold", "qgate")


@dataclass
class GateConfig:
    mode: str = "always"
    k: int = 4
    """Query period in control steps."""
    delay: int = 4
    """Simulated inference latency in control steps (must satisfy 0 <= delay <= k)."""
    chunk_len: int = 50
    """Usable actions per chunk (Arena's action_chunk_length)."""
    dn_window: int = 16
    """Max overlap steps compared when computing d_n."""
    crossfade_len: int = 8
    dn_threshold: float = float("inf")
    max_age: int = 24
    dn_channels: list[int] | None = None
    """Action channels used for d_n (arm + hand joints). None = all channels."""
    dn_scale: list[float] | None = None
    """Per-channel std (len = action_dim) used to normalise differences. None = ones."""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.mode in MODES, f"mode must be one of {MODES}, got {self.mode}"
        assert self.k >= 1 and 0 <= self.delay <= self.k, f"need 0 <= delay <= k, got delay={self.delay}, k={self.k}"
        assert self.chunk_len > self.k + self.delay, "chunk_len must exceed k + delay"


# decide_fn(dn, age, forced, due) -> switch mask; all tensors have shape (num_envs,)
DecideFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class GateScheduler:
    """Per-env plan buffer with fixed-rate querying, simulated delay and a keep/switch gate."""

    def __init__(
        self,
        num_envs: int,
        action_horizon: int,
        action_dim: int,
        cfg: GateConfig,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        decide_fn: DecideFn | None = None,
    ) -> None:
        self.n = num_envs
        self.H = action_horizon
        self.A = action_dim
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.decide_fn = decide_fn
        assert cfg.chunk_len <= action_horizon, "chunk_len must be <= action_horizon"

        self.cur = torch.zeros((num_envs, action_horizon, action_dim), dtype=dtype, device=self.device)
        self.idx = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.cur_valid = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

        self.pend = torch.zeros_like(self.cur)
        self.pend_release_t = torch.full((num_envs,), -1, dtype=torch.long, device=self.device)

        self.t = 0  # global step counter (advances once per get_action call)

        ch = list(range(action_dim)) if cfg.dn_channels is None else list(cfg.dn_channels)
        self.dn_channels = torch.as_tensor(ch, dtype=torch.long, device=self.device)
        scale = torch.ones(action_dim, dtype=dtype) if cfg.dn_scale is None else torch.as_tensor(cfg.dn_scale, dtype=dtype)
        self.dn_inv_scale = (1.0 / scale.clamp_min(1e-6)).to(self.device)

        # Logs drained by the runner after every step.
        self.release_log: list[dict] = []
        self.fetch_times: list[float] = []
        self.n_switch = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.n_forced = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.n_fetch_calls = 0

    # ------------------------------------------------------------------ helpers
    def _fetch(self, fetch_fn: Callable[[], torch.Tensor]) -> torch.Tensor:
        t0 = time.perf_counter()
        chunk = fetch_fn()
        self.fetch_times.append(time.perf_counter() - t0)
        self.n_fetch_calls += 1
        chunk = chunk.to(device=self.device, dtype=self.dtype)
        assert chunk.shape[0] == self.n and chunk.shape[1] >= self.H and chunk.shape[2] == self.A, (
            f"fetch returned {tuple(chunk.shape)}, expected ({self.n}, >={self.H}, {self.A})"
        )
        return chunk[:, : self.H]

    def plan_diff_ms(self, new: torch.Tensor, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-channel mean-squared normalised difference between new[d + j] and cur[idx + j].

        Returns (ms, K): ms has shape (len(env_ids), A), K is the overlap length per env (0 = no overlap).
        """
        d = self.cfg.delay
        m = env_ids.numel()
        ms = torch.zeros((m, self.A), dtype=self.dtype, device=self.device)
        K = torch.zeros(m, dtype=torch.long, device=self.device)
        for r, e in enumerate(env_ids.tolist()):
            i0 = int(self.idx[e])
            k_e = min(self.cfg.dn_window, self.cfg.chunk_len - d, self.cfg.chunk_len - i0)
            if k_e <= 0 or not bool(self.cur_valid[e]):
                continue
            diff = (new[e, d : d + k_e] - self.cur[e, i0 : i0 + k_e]) * self.dn_inv_scale
            ms[r] = (diff**2).mean(dim=0)
            K[r] = k_e
        return ms, K

    def dn_from_ms(self, ms: torch.Tensor) -> torch.Tensor:
        """Scalar d_n = RMS over the selected channels of the normalised plan difference."""
        return ms[:, self.dn_channels].mean(dim=1).sqrt()

    def _switch(self, env_ids: torch.Tensor, new: torch.Tensor) -> None:
        d = self.cfg.delay
        for e in env_ids.tolist():
            plan = new[e].clone()
            if self.cfg.mode == "crossfade" and bool(self.cur_valid[e]):
                i0 = int(self.idx[e])
                L = min(self.cfg.crossfade_len, self.cfg.chunk_len - i0, self.cfg.chunk_len - d)
                for j in range(L):
                    w = (j + 1) / (L + 1)
                    plan[d + j] = (1.0 - w) * self.cur[e, i0 + j] + w * new[e, d + j]
            self.cur[e] = plan
            self.idx[e] = d
            self.cur_valid[e] = True

    # ------------------------------------------------------------------ main API
    def get_action(
        self,
        fetch_action_tensor_fn: Callable[[], torch.Tensor],
        hold_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one action per env for the current control step."""
        del hold_action
        cfg = self.cfg
        t = self.t

        if cfg.mode == "chunk":
            need = (~self.cur_valid) | (self.idx >= cfg.chunk_len)
            if need.any():
                new = self._fetch(fetch_action_tensor_fn)
                self.cur[need] = new[need]
                self.idx[need] = 0
                self.cur_valid[need] = True
        else:
            # (1) envs without any plan (just reset): fetch synchronously, start at index 0.
            boot = ~self.cur_valid
            new_now: torch.Tensor | None = None
            if boot.any():
                new_now = self._fetch(fetch_action_tensor_fn)
                self.cur[boot] = new_now[boot]
                self.idx[boot] = 0
                self.cur_valid[boot] = True
                self.pend_release_t[boot] = -1

            # (2) release chunks whose simulated inference finished at this step
            #     (before scheduling, so a release and a new query can share a step).
            due = self.pend_release_t == t
            if due.any():
                self._release(due)
                self.pend_release_t[due] = -1

            # (3) scheduled query for everyone else, released `delay` steps later.
            if t % cfg.k == 0:
                if new_now is None:
                    new_now = self._fetch(fetch_action_tensor_fn)
                sched = ~boot
                self.pend[sched] = new_now[sched]
                self.pend_release_t[sched] = t + cfg.delay
                if cfg.delay == 0:
                    due0 = sched & (self.pend_release_t == t)
                    if due0.any():
                        self._release(due0)
                        self.pend_release_t[due0] = -1

            # Safety: never run past the end of a plan (can only happen if delay > k misconfigured).
            over = self.idx >= cfg.chunk_len
            if over.any():
                self.idx[over] = cfg.chunk_len - 1

        batch = torch.arange(self.n, device=self.device)
        action = self.cur[batch, self.idx].clone()
        self.idx += 1
        self.t += 1
        return action

    def _release(self, due: torch.Tensor) -> None:
        cfg = self.cfg
        env_ids = due.nonzero(as_tuple=True)[0]
        ms, K = self.plan_diff_ms(self.pend, env_ids)
        dn_sub = self.dn_from_ms(ms)
        age_sub = self.idx[env_ids].clone()
        # Forced switch if the current plan cannot last until the next release.
        remaining = cfg.chunk_len - self.idx[env_ids]
        forced_sub = (remaining < cfg.k + 1) | (K == 0)

        if cfg.mode in ("always", "crossfade"):
            want_sub = torch.ones_like(forced_sub)
        elif cfg.mode == "threshold":
            want_sub = (dn_sub > cfg.dn_threshold) | (age_sub > cfg.max_age)
        elif cfg.mode == "qgate":
            assert self.decide_fn is not None, "qgate mode needs decide_fn"
            dn_full = torch.zeros(self.n, dtype=self.dtype, device=self.device)
            age_full = torch.zeros(self.n, dtype=torch.long, device=self.device)
            forced_full = torch.zeros(self.n, dtype=torch.bool, device=self.device)
            dn_full[env_ids] = dn_sub
            age_full[env_ids] = age_sub
            forced_full[env_ids] = forced_sub
            want_full = self.decide_fn(dn_full, age_full, forced_full, due)
            want_sub = want_full[env_ids].to(torch.bool)
        else:  # pragma: no cover
            raise AssertionError(cfg.mode)

        switch_sub = want_sub | forced_sub
        sw_ids = env_ids[switch_sub]
        if sw_ids.numel() > 0:
            self._switch(sw_ids, self.pend)
        self.n_switch[sw_ids] += 1
        self.n_forced[env_ids[forced_sub]] += 1

        for r, e in enumerate(env_ids.tolist()):
            self.release_log.append(
                {
                    "t": self.t,
                    "env": e,
                    "dn": float(dn_sub[r]),
                    "age": int(age_sub[r]),
                    "K": int(K[r]),
                    "forced": bool(forced_sub[r]),
                    "switched": bool(switch_sub[r]),
                    "ms": ms[r].detach().cpu(),
                }
            )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Reset plan state for the given envs (all if None)."""
        if env_ids is None:
            env_ids = slice(None)
        self.cur[env_ids] = 0.0
        self.idx[env_ids] = 0
        self.cur_valid[env_ids] = False
        self.pend_release_t[env_ids] = -1
        self.n_switch[env_ids] = 0
        self.n_forced[env_ids] = 0

    def reset_clock(self) -> None:
        self.t = 0
        self.release_log.clear()
        self.fetch_times.clear()
        self.n_fetch_calls = 0
