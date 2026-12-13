import sys, math, types
import numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from replan_gate.recovery import BoxMovedRecovery, RecoveryConfig, PHASES

N = 3
class Data: pass
class FakeReader:
    def __init__(s):
        s.base = types.SimpleNamespace(num_envs=N)
        s.robot = types.SimpleNamespace(data=Data())
        s.i_pelvis = 0
        s.pel = torch.tensor([[0.0, 0.18], [0.10, 0.18], [0.0, 0.18]])   # env1 already walked 10 cm toward the shelf
        s.yaw = torch.tensor([0.0, 0.05, 0.0])
        s.box = torch.tensor([[0.58, 0.18, 0.07]] * N)
        s.vel = torch.zeros(N, 3)
    def _body_pos(s):
        p = torch.zeros(N, 1, 3); p[:, 0, :2] = s.pel; return p
    def box_pos(s): return s.box.clone()
    def wrists(s):
        w = s.pel.clone(); w3 = torch.cat([w + torch.tensor([-0.3, 0.0]), torch.zeros(N, 1)], 1); return w3, w3
r = FakeReader()
r.robot.data.heading_w = r.yaw
rec = BoxMovedRecovery(RecoveryConfig(), r, [43, 44, 45], 43, [46, 47, 48, 49], "cpu")
A = 50
alive = np.ones(N, bool)
for t in range(400):
    act = torch.randn(N, A) * 0.01
    if 20 <= t < 80 and rec.phase[1] == 0: r.pel[1, 0] += 0.003
    if t == 80:
        r.box[0, 1] -= 0.15; r.box[1, 1] -= 0.15   # env 2 nominal: box not moved
    fin = rec.step(t, act, alive)
    if fin.size: print("finished", fin, "t", t)
    cmd = act[:, 43:46]
    # crude walking-controller model: velocity follows the command with a 0.3 s lag, plus 1 cm sway
    r.vel += (cmd - r.vel) * (0.02 / 0.3)
    c, s_ = torch.cos(r.yaw), torch.sin(r.yaw)
    vx, vy = r.vel[:, 0], r.vel[:, 1]
    r.pel = r.pel + 0.02 * torch.stack([c * vx - s_ * vy, s_ * vx + c * vy], 1)
    r.yaw = r.yaw + 0.02 * r.vel[:, 2]
    r.robot.data.heading_w = r.yaw
    if False:
        print(t, [PHASES[int(p)] for p in rec.phase], np.round(r.pel.numpy(), 3).tolist(), np.round(cmd.numpy(), 2).tolist())
for e in range(N): print(e, rec.episode_row(e))
