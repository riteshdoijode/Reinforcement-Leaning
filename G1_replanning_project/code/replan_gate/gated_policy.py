"""GatedGr00tPolicy: Arena's remote GR00T policy with the stock chunk scheduler swapped for GateScheduler."""

from __future__ import annotations

from typing import Any

import torch

from isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy import (
    Gr00tRemoteClosedloopPolicy,
    Gr00tRemoteClosedloopPolicyCfg,
)
from replan_gate.gate_scheduler import DecideFn, GateConfig, GateScheduler

ARM_KEYS = ("shoulder", "elbow", "wrist")
HAND_KEYS = ("hand",)


class GatedGr00tPolicy(Gr00tRemoteClosedloopPolicy):
    """Remote GR00T policy whose action chunks are consumed by a GateScheduler."""

    def __init__(self, config: Gr00tRemoteClosedloopPolicyCfg, gate_cfg: GateConfig, decide_fn: DecideFn | None = None):
        super().__init__(config)
        n_joints = len(self.robot_action_joints_config)
        names = list(self.robot_action_joints_config.keys())
        idx = self.robot_action_joints_config
        self.arm_channels = sorted(idx[n] for n in names if any(k in n for k in ARM_KEYS))
        self.hand_channels = sorted(idx[n] for n in names if any(k in n for k in HAND_KEYS))
        # WBC command channels appended after the joints for G1 loco-manipulation.
        self.nav_channels = list(range(n_joints, min(n_joints + 3, self.action_dim)))
        self.base_height_channel = n_joints + 3 if n_joints + 3 < self.action_dim else None
        # State-side hand joints (for the hand-closure feature).
        s_idx = self.robot_state_joints_config
        self.hand_state_idx = sorted(s_idx[n] for n in s_idx if any(k in n for k in HAND_KEYS))

        if gate_cfg.dn_channels is None:
            # arm joints + walking command + base height (hand joints are never actuated in this task)
            extra = self.nav_channels + ([] if self.base_height_channel is None else [self.base_height_channel])
            gate_cfg.dn_channels = self.arm_channels + extra
        gate_cfg.chunk_len = self.action_chunk_length
        self.gate_cfg = gate_cfg
        self._chunking_state = GateScheduler(
            num_envs=self.num_envs,
            action_horizon=self.policy_config.action_horizon,
            action_dim=self.action_dim,
            cfg=gate_cfg,
            device=self.device,
            dtype=torch.float,
            decide_fn=decide_fn,
        )

    @property
    def gate(self) -> GateScheduler:
        return self._chunking_state  # type: ignore[return-value]

    def get_action(self, env: Any, observation: dict[str, Any]) -> torch.Tensor:
        def fetch_chunk() -> torch.Tensor:
            return self._get_action_chunk(observation, self.policy_config.pov_cam_name_sim)

        return self.gate.get_action(fetch_chunk)

    def channel_groups(self) -> dict[str, list[int]]:
        return {
            "arm": self.arm_channels,
            "hand": self.hand_channels,
            "nav": self.nav_channels,
            "base_height": [] if self.base_height_channel is None else [self.base_height_channel],
        }
