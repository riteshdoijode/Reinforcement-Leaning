"""End-to-end test of replan_gate.run against a fake Arena env and a fake GR00T policy (no Isaac Sim).

Catches wiring bugs in the runner (shapes, bookkeeping, CSV/npz outputs, Q-learning loop, analysis).
"""

import os
import subprocess
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))

N_ENVS = 3
N_JOINTS = 43
ACTION_DIM = N_JOINTS + 7
H = 50


# ----------------------------------------------------------------------------- fake env
class _Data:
    pass


class FakeTermManager:
    def __init__(self, n):
        self.active_terms = ["time_out", "success", "object_dropped"]
        self.vals = {k: torch.zeros(n, dtype=torch.bool) for k in self.active_terms}

    def get_term(self, name):
        return self.vals[name]


class FakeBox:
    def __init__(self, n):
        self.data = _Data()
        self.data.root_pose_w = torch.zeros(n, 7)
        self.data.body_mass = torch.full((n, 1), 0.5)
        self.force = torch.zeros(n, 3)

    def set_external_force_and_torque(self, forces, torques, positions=None, env_ids=None, is_global=False):
        self.force[env_ids] = forces[:, 0]
        if positions is not None:
            self.positions = getattr(self, "positions", torch.zeros(self.force.shape[0], 3))
            self.positions[env_ids] = positions[:, 0]

    def write_root_pose_to_sim_index(self, *, root_pose, env_ids=None):
        self.data.root_pose_w[env_ids] = root_pose

    def write_root_velocity_to_sim_index(self, *, root_velocity, env_ids=None):
        self.vel_writes = getattr(self, "vel_writes", 0) + 1


class FakeRobot:
    def __init__(self, n):
        self.data = _Data()
        self.data.body_names = ["pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link"]
        self.data.body_link_state_w = torch.zeros(n, 3, 13)


class FakeBase:
    def __init__(self, n):
        self.num_envs = n
        self.device = torch.device("cpu")
        self.scene = {"robot": FakeRobot(n), "brown_box": FakeBox(n)}
        self.termination_manager = FakeTermManager(n)
        self.reset_env_ids = torch.empty(0, dtype=torch.long)
        self.cfg = types.SimpleNamespace(num_rerenders_on_reset=0)
        self.t = torch.zeros(n, dtype=torch.long)

    def get_language_instruction(self):
        return "pick the box"


class FakeEnv:
    def __init__(self, n):
        self.unwrapped = FakeBase(n)

    def close(self):
        pass

    def _obs(self):
        b = self.unwrapped
        jp = torch.zeros(b.num_envs, N_JOINTS)
        jp[:, 29:] = (b.t.float() / 300).clamp(0, 1).unsqueeze(1)  # hands close over time
        return {"policy": {"robot_joint_pos": jp}}

    def _place(self, ids):
        b = self.unwrapped
        box = b.scene["brown_box"]
        box.data.root_pose_w[ids, :3] = torch.tensor([0.58, 0.18, 0.07])
        rb = b.scene["robot"].data.body_link_state_w
        rb[ids, 0, 2] = 0.75
        rb[ids, 1, :3] = torch.tensor([0.0, 0.18, 0.8])
        rb[ids, 2, :3] = torch.tensor([0.0, 0.18, 0.8])
        b.t[ids] = 0

    def reset(self, seed=None):
        self._place(torch.arange(self.unwrapped.num_envs))
        self.unwrapped.scene["brown_box"].force.zero_()
        return self._obs(), {}

    def step(self, action):
        b = self.unwrapped
        assert action.shape == (b.num_envs, ACTION_DIM)
        b.t += 1
        box = b.scene["brown_box"]
        rb = b.scene["robot"].data.body_link_state_w
        # wrists approach the box over 150 steps, then the box is lifted
        frac = (b.t.float() / 150).clamp(0, 1).unsqueeze(1)
        target = box.data.root_pose_w[:, :3]
        start = torch.tensor([0.0, 0.18, 0.8])
        rb[:, 1, :3] = start + frac * (target - start)
        rb[:, 2, :3] = rb[:, 1, :3]
        box.data.root_pose_w[:, 1] += 0.001 * box.force[:, 1]  # pushes slide the box sideways
        box.data.root_pose_w[:, 2] = torch.where(b.t > 200, 0.07 + 0.001 * (b.t - 200).float().clamp(max=100), box.data.root_pose_w[:, 2])
        tm = b.termination_manager
        for k in tm.vals:
            tm.vals[k][:] = False
        tm.vals["success"][0] = bool(b.t[0] == 320)
        tm.vals["object_dropped"][1] = bool(b.t[1] == 330)
        tm.vals["time_out"][:] = b.t >= 400
        done = tm.vals["success"] | tm.vals["object_dropped"] | tm.vals["time_out"]
        ids = done.nonzero(as_tuple=True)[0]
        b.reset_env_ids = ids
        if ids.numel():
            self._place(ids)
        return self._obs(), None, done, torch.zeros_like(done), {}


# ----------------------------------------------------------------------------- fake policy base
class FakeGr00tBase:
    def __init__(self, config):
        self.num_envs = config.num_envs
        self.device = config.policy_device
        self.robot_action_joints_config = {f"j{i}": i for i in range(N_JOINTS)}
        # name a few joints like the real G1 config
        names = {11: "left_shoulder_pitch_joint", 21: "left_elbow_joint", 23: "left_wrist_roll_joint", 29: "left_hand_index_0_joint", 42: "right_hand_thumb_2_joint"}
        self.robot_action_joints_config = {names.get(i, f"leg{i}_joint"): i for i in range(N_JOINTS)}
        self.robot_state_joints_config = dict(self.robot_action_joints_config)
        self.action_dim = ACTION_DIM
        self.action_chunk_length = H
        self.policy_config = types.SimpleNamespace(action_horizon=H, pov_cam_name_sim="cam")
        self.step = 0
        self.rng = np.random.default_rng(0)

    def _get_action_chunk(self, observation, cams):
        t = observation["policy"]["robot_joint_pos"][:, 29:30]  # time proxy
        base = torch.arange(H, dtype=torch.float32).view(1, H, 1) * 0.01 + t.view(-1, 1, 1)
        chunk = base.expand(self.num_envs, H, ACTION_DIM).clone()
        chunk += torch.as_tensor(self.rng.normal(0, 0.01, chunk.shape), dtype=torch.float32)
        return chunk

    def set_task_description(self, d):
        self.task_description = d
        return d

    def reset(self, env_ids=None):
        self._chunking_state.reset(env_ids)

    @property
    def is_remote(self):
        return False


def install_fakes(env):
    mods = {}

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        mods[name] = m

    import argparse

    def cli_parser():
        p = argparse.ArgumentParser()
        p.add_argument("--num_envs", type=int, default=N_ENVS)
        return p

    class Ctx:
        def __init__(self, a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Cfg:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    mod("isaaclab_arena")
    mod("isaaclab_arena.cli")
    mod("isaaclab_arena.cli.isaaclab_arena_cli", get_isaaclab_arena_cli_parser=cli_parser)
    mod("isaaclab_arena.utils")
    mod("isaaclab_arena.utils.isaaclab_utils")
    mod("isaaclab_arena.utils.isaaclab_utils.simulation_app", SimulationAppContext=Ctx)
    mod("isaaclab_arena.utils.hydra_overrides", assert_hydra_overrides=lambda *a, **k: None)
    mod(
        "isaaclab_arena_environments.cli",
        get_isaaclab_arena_environments_cli_parser=lambda p: p,
        get_arena_builder_from_cli=lambda a, hydra_overrides=None: types.SimpleNamespace(make_registered=lambda: env),
    )
    mod("isaaclab_arena_environments")
    mod("isaaclab_arena_gr00t")
    mod("isaaclab_arena_gr00t.policy")
    mod(
        "isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy",
        Gr00tRemoteClosedloopPolicy=FakeGr00tBase,
        Gr00tRemoteClosedloopPolicyCfg=Cfg,
    )
    sys.modules.update(mods)


def _run(argv, env):
    install_fakes(env)
    for m in [k for k in sys.modules if k.startswith("replan_gate.gated_policy") or k == "replan_gate.run"]:
        del sys.modules[m]
    from replan_gate import run as runmod

    sys.argv = ["run.py"] + argv
    runmod.main()


def test_runner_eval_train_and_analysis(tmp_path):
    import csv

    out = str(tmp_path / "eval_always")
    _run(["--mode", "eval", "--method", "always", "--conditions", "nominal,push", "--batches", "2",
          "--max_steps", "420", "--out", out, "--trigger_dist", "0.4", "--num_envs", str(N_ENVS)], FakeEnv(N_ENVS))
    eps = list(csv.DictReader(open(os.path.join(out, "episodes.csv"))))
    assert len(eps) == 2 * 2 * N_ENVS
    assert {e["outcome"] for e in eps} >= {"success", "drop", "timeout"}
    pushed = [e for e in eps if e["cond"] == "push" and int(e["pushed"])]
    assert pushed, "proximity trigger should fire in the push condition"
    assert all(float(e["push_disp_m"]) > 0 for e in pushed)
    rel = list(csv.DictReader(open(os.path.join(out, "releases.csv"))))
    ms = np.load(os.path.join(out, "releases_ms.npy"))
    assert len(rel) == len(ms) > 0

    # chunk baseline on the same seeds
    out_c = str(tmp_path / "eval_chunk")
    _run(["--mode", "eval", "--method", "chunk", "--conditions", "nominal,push", "--batches", "2",
          "--max_steps", "420", "--out", out_c, "--trigger_dist", "0.4", "--trace"], FakeEnv(N_ENVS))
    tr = list(csv.DictReader(open(os.path.join(out_c, "trace.csv"))))
    assert len(tr) > 400 and {"frame", "box_y", "switched", "dn", "a_rsp"} <= set(tr[0])

    # calibrate from the always run, then train + eval the Q-gate with it
    calib = str(tmp_path / "calib.json")
    from replan_gate.analyze import main as amain

    sys.argv = ["analyze", "calibrate", "--runs", out, "--out", calib]
    amain()
    out_t = str(tmp_path / "train_qgate")
    q = str(tmp_path / "q.npz")
    _run(["--mode", "train", "--method", "qgate", "--conditions", "nominal,push", "--batches", "2",
          "--max_steps", "420", "--calib", calib, "--qtable", q, "--out", out_t], FakeEnv(N_ENVS))
    assert os.path.exists(q)
    Nvis = np.load(q)["N"]
    assert Nvis.sum() > 0, "Q-table should have received updates"
    out_q = str(tmp_path / "eval_qgate")
    _run(["--mode", "eval", "--method", "qgate", "--label", "qgate_A", "--conditions", "nominal,push", "--batches", "2",
          "--max_steps", "420", "--calib", calib, "--qtable", q, "--out", out_q], FakeEnv(N_ENVS))
    labels = {e["method"] for e in csv.DictReader(open(os.path.join(out_q, "episodes.csv")))}
    assert labels == {"qgate_A"}, labels

    rep = str(tmp_path / "report")
    sys.argv = ["analyze", "report", "--runs", out, out_c, out_q, "--calib", calib, "--out", rep]
    amain()
    text = open(os.path.join(rep, "summary.md")).read()
    assert "AUC" in text and "qgate_A" in text and "d_n push detection per method" in text


def test_lasting_teleport_disturbance(tmp_path):
    """Teleport mode + time trigger: the box is shifted 4 cm at step 25 and stays there (residual logged)."""
    import csv

    out = str(tmp_path / "eval_lasting_keeponly")
    env = FakeEnv(N_ENVS)
    _run(["--mode", "eval", "--method", "threshold", "--dn_threshold", "1e9", "--max_age", "100000",
          "--label", "lasting_keeponly", "--conditions", "nominal,push", "--batches", "2", "--max_steps", "420",
          "--push_mode", "teleport", "--teleport_dist", "0.04", "--trigger", "time", "--push_time_step", "25",
          "--out", out], env)
    assert getattr(env.unwrapped.scene["brown_box"], "vel_writes", 0) > 0, "teleport must zero the box velocity"
    eps = list(csv.DictReader(open(os.path.join(out, "episodes.csv"))))
    assert len(eps) == 2 * 2 * N_ENVS
    assert all(int(e["onset"]) == 25 and int(e["trigger_fired"]) for e in eps), "time trigger fires at step 25"
    pushed = [e for e in eps if e["cond"] == "push"]
    nominal = [e for e in eps if e["cond"] == "nominal"]
    assert all(int(e["pushed"]) and e["push_mode"] == "teleport" for e in pushed)
    for e in pushed:  # displacement lasts: still 4 cm 0.5 s and 1 s after onset
        assert abs(float(e["resid_disp_25_m"]) - 0.04) < 1e-4 and abs(float(e["resid_disp_50_m"]) - 0.04) < 1e-4, e
        assert abs(float(e["teleport_dist_m"]) - 0.04) < 1e-9
    for e in nominal:  # virtual onset: same trigger, box not moved
        assert not int(e["pushed"]) and float(e["resid_disp_25_m"]) < 1e-6
    assert all(int(e["n_switch"]) == int(e["n_forced"]) for e in eps), "keep-only never switches voluntarily"

    # pure d_n trigger (threshold, no age rule) on the same disturbance: switches only when d_n > thr
    out_t = str(tmp_path / "eval_lasting_dntrig_T90")
    _run(["--mode", "eval", "--method", "threshold", "--dn_threshold", "0.0", "--max_age", "100000",
          "--label", "lasting_dntrig_T90", "--conditions", "nominal,push", "--batches", "2", "--max_steps", "420",
          "--push_mode", "teleport", "--trigger", "time", "--out", out_t], FakeEnv(N_ENVS))
    eps_t = list(csv.DictReader(open(os.path.join(out_t, "episodes.csv"))))
    assert any(int(e["n_switch"]) > int(e["n_forced"]) for e in eps_t), "threshold 0 must cause voluntary switches"

    from replan_gate.analyze import main as amain

    rep = str(tmp_path / "report")
    sys.argv = ["analyze", "report", "--runs", out, out_t, "--out", rep, "--baseline", "lasting_keeponly",
                "lasting_dntrig_T90", "--auc_methods", "threshold"]
    amain()
    text = open(os.path.join(rep, "summary.md")).read()
    assert "Disturbance size" in text and "teleport" in text and "4.00 [4.00, 4.00]" in text
    assert "vs `lasting_keeponly`" in text and "vs `lasting_dntrig_T90`" in text


class StickSlipBox(FakeBox):
    """Box on a shelf with Coulomb stick-slip friction (static mu_s, sliding mu_k), pushed along y."""

    def __init__(self, n, mass, mu_s, mu_k):
        super().__init__(n)
        self.data.body_mass = torch.full((n, 1), float(mass))
        self.m, self.mu_s, self.mu_k = float(mass), torch.as_tensor(mu_s), torch.as_tensor(mu_k)
        self.v = torch.zeros(n)

    def integrate(self, dt=0.02, sub=10):
        g, h = 9.81, dt / sub
        f = self.force[:, 1]
        for _ in range(sub):
            still = self.v.abs() < 1e-6
            breaks = f.abs() > self.mu_s * self.m * g
            a_start = (f - torch.sign(f) * self.mu_k * self.m * g) / self.m
            a_slide = (f - torch.sign(self.v) * self.mu_k * self.m * g) / self.m
            v_new = torch.where(still, torch.where(breaks, a_start * h, torch.zeros_like(f)), self.v + a_slide * h)
            v_new = torch.where(~still & (v_new * self.v < 0), torch.zeros_like(v_new), v_new)  # friction stops it
            self.v = v_new
            self.data.root_pose_w[:, 1] += self.v * h


def test_shove_controller_lands_at_target():
    """Closed-loop force shove: lands at 15 cm (+/- 1 cm), moves one way only, settles, then the force is off."""
    from replan_gate.push import PushConfig, PushController

    # one env per friction pair; the real box is 0.1 kg with mu ~ 1 (first smoke run + force pilot)
    # smoke 3 measured static friction ~2.6 m g with much lower sliding friction (stick-slip)
    mu = [(0.5, 0.3), (0.9, 0.9), (1.2, 1.0), (1.5, 1.3), (2.6, 1.0), (2.6, 0.6)]
    for mass in (0.1, 1.0):
        env = FakeEnv(len(mu))
        box = StickSlipBox(len(mu), mass, [m[0] for m in mu], [m[1] for m in mu])
        env.unwrapped.scene["brown_box"] = box
        box.data.root_pose_w[:, :3] = torch.tensor([0.58, 0.18, 0.07])
        push = PushController(env, PushConfig(apply=True, mode="shove", trigger="time", time_step=25, direction="-y"),
                              seed=3)
        y0 = box.data.root_pose_w[:, 1].clone()
        peak = torch.zeros(len(mu))
        back = torch.zeros(len(mu))
        for _ in range(25 + 120):
            push.pre_step()
            box.integrate()
            push.post_step()
            d = (box.data.root_pose_w[:, 1] - y0) * push.dir[:, 1]
            peak = torch.maximum(peak, d)
            back = torch.maximum(back, peak - d)
        d = (box.data.root_pose_w[:, 1] - y0) * push.dir[:, 1]
        assert torch.all((d - 0.15).abs() < 0.01), (mass, d)
        assert torch.all(back < 0.01), (mass, back)
        assert torch.all(push.shove_settled), (mass, push.shove_steps)
        assert torch.all(push.shove_steps < push.cfg.shove_max_steps), (mass, push.shove_steps)
        assert torch.all(box.force == 0) and torch.all(push.pulse_left == 0), "force must be released"
        assert torch.all(push.dir[:, 1] == -1), "fixed -y direction"
        assert torch.allclose(box.positions[:, 2], torch.full((len(mu),), 0.07 - 0.0707 + 0.01), atol=1e-4), \
            "force acts 1 cm above the box bottom"
        # the box coasts < 1 mm after release; first contact uses a 5 mm threshold
        assert torch.allclose(push.rest[:, 1], box.data.root_pose_w[:, 1], atol=0.002), "shoved pose becomes the rest pose"


def test_shove_mode_in_runner(tmp_path):
    """Runner wiring for --push_mode shove: episode columns, trace force column, nominal = no force."""
    import csv

    out = str(tmp_path / "eval_s15_keeponly")
    _run(["--mode", "eval", "--method", "threshold", "--dn_threshold", "1e9", "--max_age", "100000",
          "--label", "s15_keeponly", "--conditions", "nominal,push", "--batches", "1", "--max_steps", "420",
          "--push_mode", "shove", "--shove_dist", "0.15", "--trigger", "time", "--push_time_step", "25",
          "--push_direction=-y", "--trace", "--out", out], FakeEnv(N_ENVS))
    eps = list(csv.DictReader(open(os.path.join(out, "episodes.csv"))))
    pushed = [e for e in eps if e["cond"] == "push"]
    nominal = [e for e in eps if e["cond"] == "nominal"]
    assert pushed and all(e["push_mode"] == "shove" and int(e["pushed"]) for e in pushed)
    assert all(abs(float(e["shove_dist_m"]) - 0.15) < 1e-9 and int(e["shove_steps"]) > 0 for e in pushed)
    assert all(float(e["resid_disp_50_m"]) > float(e["resid_disp_25_m"]) > 0.02 for e in pushed)
    assert all(float(e["shove_dist_m"]) == 0.0 and float(e["resid_disp_25_m"]) < 1e-6 for e in nominal)
    tr = list(csv.DictReader(open(os.path.join(out, "trace.csv"))))
    f_push = [float(r["push_f"]) for r in tr if r["cond"] == "push"]
    f_nom = [float(r["push_f"]) for r in tr if r["cond"] == "nominal"]
    assert max(f_push) > 0.5 and max(abs(x) for x in f_nom) == 0.0
    import json

    meta = json.load(open(os.path.join(out, "run_meta.json")))
    assert meta["push_cfg"]["mode"] == "shove" and meta["push_cfg"]["shove_dist"] == 0.15
    assert meta["push_cfg"]["direction"] == "-y" and meta["push_cfg"]["shove_push_height"] == 0.01
