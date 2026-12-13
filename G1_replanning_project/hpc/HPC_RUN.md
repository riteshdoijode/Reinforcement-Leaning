# Running the G1 replanning experiments on BigPurple (L40S)

**Only the `gl40s_*` partitions can run this project.** Isaac Sim needs RT cores to render the robot camera, and the A100 and V100 GPUs don't have them.

The cluster helps by running the five evaluation methods **in parallel**, one L40S each. The Q-learner itself is tiny and needs no GPU.

**Do the local RTX 5090 run first.** Use BigPurple only once `exp.sh smoke` works locally. The container route below involves a large upload.

## Confirmed on 2026-12-07 (UltraViolet login node `ultraviolet-ln1`, job 30696681)
- `gl40s_*` nodes have **8× NVIDIA L40S (46 GB)** each, with 384 CPUs and 512 GB RAM. The driver is **580.126.20**, which works for Isaac Sim 6.x.
- glibc is **2.34**, which is too old for the pip Isaac Sim wheels, so use the container route below.
- Modules: `singularity/3.11.5` and `uv/0.13.6`.
- `gl40s_short` allows up to **3 days**. QoS `qos_gl40s_short` caps each user at 18 GPUs, 153 CPUs and 1228 GB.

## 0. Check the nodes (5 minutes)
```bash
ssh <KerberosID>@bigpurple.nyumc.org
bash probe_bigpurple.sh --gpu-check gl40s_dev 2>&1 | tee probe.txt
```
Check the following in `probe.txt`.
- **Driver on gl40s.** Isaac Sim 6.x needs a recent NVIDIA driver; 580+ is a safe target.
- **`apptainer` or `singularity` version.**

## 1. Build the container image on your PC (once)
```bash
sudo add-apt-repository -y ppa:apptainer/ppa && sudo apt install -y apptainer
apptainer build arena.sif docker-daemon://isaaclab_arena:latest     # ~20-35 GB, 20-40 min
```

## 2. Prepare the cluster (once)
```bash
scp hpc/cluster_setup.sh hpc/replan_job.slurm <you>@bigpurple.nyumc.org:~/
ssh <you>@bigpurple.nyumc.org 'bash ~/cluster_setup.sh'
# then from your PC (the .sif upload is the slow part):
rsync -avP code/replan_gate/ <you>@bigpurple.nyumc.org:/gpfs/scratch/<you>/rl/IsaacLab-Arena/replan_gate/
rsync -avP code/scripts/exp.sh <you>@bigpurple.nyumc.org:/gpfs/scratch/<you>/rl/IsaacLab-Arena/replan_gate/exp.sh
rsync -avP --partial arena.sif <you>@bigpurple.nyumc.org:/gpfs/scratch/<you>/rl/arena.sif
rsync -avP ~/eval/replan/calib.json ~/eval/replan/qtable_qgate.npz <you>@bigpurple.nyumc.org:/gpfs/scratch/<you>/rl/eval/
```

## 3. Smoke test, then the parallel evaluation
```bash
cd /gpfs/scratch/$USER/rl && cp ~/replan_job.slurm . && mkdir -p logs
sbatch -p gl40s_dev -t 00:30:00 replan_job.slurm smoke     # must finish with episodes.csv written
sbatch --array=0-4 replan_job.slurm eval                   # chunk, always, crossfade, threshold, qgate
squeue -u $USER ; tail -f logs/replan_*.out
```
Results land in `/gpfs/scratch/$USER/rl/eval/eval_<method>/`. To make the report, copy them back to `~/eval/replan/` and run `exp.sh report` locally:
```bash
rsync -avP <you>@bigpurple.nyumc.org:/gpfs/scratch/<you>/rl/eval/ ~/eval/replan/
```

## If something fails
| Symptom | Likely cause and fix |
|---|---|
| `Failed to create any GPU devices`, Vulkan or RTX errors | Missing Vulkan ICD or an old driver on the node. Check the server log and `nvidia-smi`. Fall back to the local 5090. |
| Read-only file system errors under `/isaac-sim` | Add another `-B $CACHE/...:<path>` bind for that path in `replan_job.slurm`. |
| GR00T server never comes up | Read `logs/server_*.log`. Usually `uv sync` failed (CUDA/torch wheel). Rerun `uv sync` on a `gl40s_dev` node. |
| Job pending for a long time | `squeue -u $USER --start`. Use fewer GPUs (`--array=0-4%2`) or shorter `-t`. |
