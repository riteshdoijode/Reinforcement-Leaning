# Q-learning 스케줄러 (LIBERO, Setup B) — 2026-12-07

## 무엇을 하나
pi0.5가 50스텝 chunk를 낼 때마다, 스케줄러가 "이 중 앞의 h개만 실행하고 다시 물어볼지"를 고름 (h ∈ {1,4,8,16,50}).
semi-Markov tabular Q-learning (α 0.1, γ 0.9995, ε 0.3→0.05 / 150 ep, 200 ep × seed 3개).

## 상태 27개 = 3 × 3 × 3
- 계획 차이(plan divergence): 새 chunk 앞 8스텝 vs 예전 chunk의 아직 안 쓴 부분. 0=비교 불가(첫 쿼리/h=50), 1=작음, 2=큼 (기준=지금까지 본 값의 중앙값)
- 그리퍼: 0=열림, 1=닫힘+물체 잡음(손가락 간격>1cm), 2=닫힘+빈손
- 진행 시점: t<60, 60–120, >120 스텝

## 보상
성공 +10, 타임아웃 −2, 쿼리 1번당 −0.005, 스텝당 −0.001

## 교란(perturbation)
h=50도 이미 잘 되므로, 그리퍼가 열린 채 물체 8cm 안에 들어오면 물체를 수평으로 한 번 밀어둠.
none(안 밀기) / mild 1–2cm / moderate 2–4cm. 학습 때는 매 에피소드 랜덤.

## 학습/테스트 시작점 분리
학습: init state 0–24, 테스트: 25,26,27 (10 tasks × 3 × 3조건 = 90 ep / 방법)

## 실행 순서 (Burst 로그인 노드 or OOD 터미널)
1. paste_to_hpc_small.sh 통째로 붙여넣기 → $SCRATCH/qlearn 에 파일 생성
2. 스모크 테스트(2 에피소드):
   cd $SCRATCH/qlearn && sbatch --array=0 --export=NONE,NEP=2,TAG=smoke -t 00:30:00 train_q.sbatch
   끝나면: tail -20 slurm_train_*.out ; cat smoke/seed0/train_log.jsonl | head -c 1500
3. 본 학습: sbatch train_q.sbatch  (seed 0,1,2 동시, 각 ~1.5–3 h) — 시간초과로 죽으면 같은 명령 다시 → 이어서 학습
4. 테스트: sbatch eval_q.sbatch  (q0,q1,q2,h50,h16,h8,h4)
5. 결과 표: source $SCRATCH/lerobot/.venv/bin/activate && python $SCRATCH/qlearn/summarize_q.py
