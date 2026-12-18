# 한 번에 전부 예약: 스모크 -> 학습(3 seed) -> 이어학습(시간초과 대비) -> 평가. 고정 h 평가는 스모크 통과 즉시 병렬 실행.
# 전제: paste_to_hpc_small.sh 를 먼저 붙여넣어 $SCRATCH/qlearn/qsched.py 가 있어야 함.
cd $SCRATCH/qlearn || exit 1
S=$(sbatch --parsable --array=0 --export=NEP=2,TAG=smoke -t 00:30:00 train_q.sbatch)
T1=$(sbatch --parsable --dependency=afterok:$S train_q.sbatch)
T2=$(sbatch --parsable --dependency=afterany:$T1 train_q.sbatch)
EF=$(sbatch --parsable --dependency=afterok:$S --array=3-7 eval_q.sbatch)
EQ=$(sbatch --parsable --dependency=afterany:$T2 --array=0-2 eval_q.sbatch)
echo "smoke=$S train=$T1 resume=$T2 eval_fixed=$EF eval_q=$EQ" | tee -a jobs.txt
squeue -u $USER
