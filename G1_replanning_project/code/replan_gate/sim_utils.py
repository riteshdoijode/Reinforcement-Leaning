"""Small helpers for reading Isaac Lab 3.0 state (warp arrays / ProxyArray) as torch tensors."""

from __future__ import annotations

import torch


def to_torch(x) -> torch.Tensor:
    """Convert an Isaac Lab data buffer (ProxyArray, wp.array or torch.Tensor) to a torch tensor."""
    if isinstance(x, torch.Tensor):
        return x
    if hasattr(x, "torch"):
        return x.torch
    import warp as wp  # deferred: only available inside Isaac Sim

    return wp.to_torch(x)


class SceneReader:
    """Reads box pose, wrist and pelvis positions from an Arena env (world frame)."""

    def __init__(self, env, object_name: str = "brown_box"):
        self.base = env.unwrapped
        self.scene = self.base.scene
        self.robot = self.scene["robot"]
        self.box = self.scene[object_name]
        names = list(self.robot.data.body_names)
        self.i_lw = names.index("left_wrist_yaw_link")
        self.i_rw = names.index("right_wrist_yaw_link")
        self.i_pelvis = names.index("pelvis")

    def _body_pos(self) -> torch.Tensor:
        data = self.robot.data
        for attr in ("body_link_pos_w", "body_pos_w"):
            if hasattr(data, attr):
                return to_torch(getattr(data, attr))[..., :3]
        return to_torch(data.body_link_state_w)[..., :3]

    def box_pos(self) -> torch.Tensor:
        return to_torch(self.box.data.root_pose_w)[:, :3].clone()

    def wrists(self) -> tuple[torch.Tensor, torch.Tensor]:
        p = self._body_pos()
        return p[:, self.i_lw].clone(), p[:, self.i_rw].clone()

    def pelvis_z(self) -> torch.Tensor:
        return self._body_pos()[:, self.i_pelvis, 2].clone()

    def term(self, name: str) -> torch.Tensor | None:
        tm = self.base.termination_manager
        if name in tm.active_terms:
            return tm.get_term(name).clone()
        return None
