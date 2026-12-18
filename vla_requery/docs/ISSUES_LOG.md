# 문제 & 해결 기록 (RTC 실험, 보고서/README용)

형식: 날짜 | 증상 | 원인 | 해결 | 상태

## 이전 실험에서 이미 겪은 것 (참고)
- 2026-12-06 | pi0.5 에피소드 1판에 721초 | torch.compile가 매번 재컴파일 | `--policy.compile_model=false` → 18.5초/판 | 해결
- 2026-12-06 | 모델 로딩 ~2.5분/프로세스 | 큰 모델 로딩 비용 | 한 프로세스 안에서 에피소드 여러 판 돌림 | 해결
- 2026-12-08 | sbatch `--export=...` 작업이 "user env retrieval failed"로 hold | Slurm 환경 전달 문제 | `--export` 대신 sbatch 위치 인자 사용 (`sbatch run.sbatch smoke`) | 해결
- 2026-12-06 | OOD A100 대화형 세션이 20~30분 만에 취소 | GPU 사용률 낮으면 자동 종료 | 대화형 대신 sbatch 사용 | 해결

## RTC 실험 (2026-12-15~)
- 2026-12-15 | 평가 방식 설계 | LeRobot 기본 `lerobot-eval`은 추론 중 시뮬 시간이 멈춤 → 추론 비용이 0이라 RTC 장점이 안 보임 (TA 지적) | 직접 루프 작성(rtc_eval.py): GPU 추론 ms 측정 → d=ceil(ms/50ms) 스텝 동안 시뮬 진행 (sync=멈춤, async/RTC=예전 chunk 계속) | 구현
- 2026-12-15 | 스모크 테스트(SmolVLA, libero_object task 0, 밀기 없음): h=50 sync와 RTC h=8 모두 성공 0/2, 280스텝 timeout. 추론 380~500ms/쿼리(SmolVLA치고 느림) | 조사 중: 카메라 이름 매핑(rename_map) 또는 모델 입력 설정 의심 | 설정 확인 명령 실행 대기 | 진행 중
  - 확인 결과(08:28 UTC): 우리 LeRobot 커밋 56d1c5b(2026-12-03)의 문서/CI(benchmarks/benchmarks.yaml)는 smolvla_libero를 `--policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d`로 고정해서 씀. 우리 run.sbatch엔 이 고정이 빠져 있었음 → HF 최신 버전 모델이 로드됨(코드 버전과 안 맞을 수 있음). rename_map(image→camera1, image2→camera2)은 CI와 동일해서 문제 아님.
  - 조치: run.sbatch에 revision 고정 추가 후 스모크 재실행.
  - 추론 속도: 예열 후에도 376 ms/쿼리 (A100). 일단 이 값을 "실측 지연"으로 그대로 사용.
- 2026-12-15 08:38 UTC | 스모크 재실행 작업이 "user env retrieval failed requeued held"로 멈춤 (첫 제출은 정상) | 두 번째 제출 때 터미널에 lerobot venv가 활성화된 상태 → sbatch가 제출 셸의 환경 전체를 넘기려다 실패한 것으로 추정 (12-08 증상과 같음) | `scancel` 후 `sbatch --export=NONE ...`로 재제출 (스크립트가 HOME, HF_HOME, venv를 직접 설정하므로 셸 환경 불필요). run.sbatch 헤더에도 `#SBATCH --export=NONE` 추가 | 해결 (--export=NONE 재제출 즉시 노드 할당됨, 08:40 UTC). 정확한 실패 메커니즘은 미확인
- 2026-12-15 08:49 UTC | revision 고정 후에도 스모크 0/2 (sync h50, RTC h8 모두 280스텝 timeout). 에피소드당 11초(sync)/21초(RTC), 추론 386 ms(sync)/510 ms(RTC) | 조사 중 | (1) LeRobot 기본 lerobot-eval로 같은 모델·과제 3판, (2) 우리 루프 지연 0(idx 10) 스모크 → 둘을 비교해 모델 문제인지 루프 버그인지 구분 | 진행 중
- 2026-12-15 09:11 UTC | (위 0/2 조사 결론) 버그 아님 | 기본 lerobot-eval(init 0,1,2) 2/3 성공, 우리 루프 지연 0·h50(init 0-9) 6/10 성공 → 두 루프 결과 일치. 스모크에서 쓴 task 0의 init 25,26이 우연히 둘 다 실패하는 시작 상태였을 뿐. 코드 비교(LeRobot 56d1c5b lerobot_eval.rollout vs rtc_eval.py)에서도 모델 호출·전후처리·성공 판정 동일 | 수정 없음. 교훈: 스모크는 2판으로 판단하지 말고 최소 10판 | 해결
  - 참고: SmolVLA libero_object task 0 성공률 ~60% (pi0.5는 ~97%) → 천장효과 없음, 밀기 조건 차이가 보이기 쉬움 (TA "SR too high" 지적 대응 근거)
- 2026-12-15 09:16 UTC | 본 실행(작업 79093) 제출 직후 idx 2가 "user env retrieval failed requeued held", 나머지는 PD(BeginTime) | Slurm 문서상 `--export=NONE`(및 `--export=VAR,...` 처럼 ALL이 없는 형태)은 계산 노드에서 사용자 로그인 환경을 다시 불러오는 `--get-user-env`를 암묵적으로 켬 → 클라우드 버스트 노드에서 이 단계가 시간 초과로 실패. 12-08, 12-15 08:38 증상도 같은 원인으로 보임(08:40 성공은 운). | `scancel` 후 run.sbatch에서 `#SBATCH --export=NONE` 삭제, venv 끈 셸에서 그냥 `sbatch run.sbatch`(기본 ALL) 재제출. 스크립트가 HOME/HF_HOME/venv를 직접 설정하므로 문제 없음 | 부분 해결: 재제출(79105) 후에도 12개 중 일부가 같은 hold에 걸림 → 버스트 노드 쪽 간헐적 문제로 보임. held 작업은 `scontrol release <jobid>_<idx>`로 풀어서 재시도
- 2026-12-15 09:39 UTC | 작업 로그 끝에 `EGLError EGL_NOT_INITIALIZED (eglDestroyContext)` traceback | 90판 다 끝난 뒤 프로세스 종료 시 robosuite가 렌더러 정리하는 단계의 오류 (결과와 무관) | 무시. eval_log.jsonl 90판 정상 기록 확인 | 무해
- 2026-12-15 10:10 UTC | (설계) 규칙 기반 적응형 RTC 추가 | 목표: RTC 최대 빈도와 비슷한 성공률을 더 적은 쿼리로 | rtc_eval.py에 `--adapt_thr/--s_fast/--s_slow` 추가: 쿼리 직후 계획 차이(div) > 임계값이면 다음 쿼리 바로(s=d), 아니면 16스텝 뒤. run.sbatch idx 12(실측 지연), 13(고정 d=4). 주의: div는 직전 계획이 오래될수록 커지는 경향이 있어 s_slow 뒤의 div가 과대평가될 수 있음(빠른 모드로 더 자주 돌아가는 쪽으로 치우침 = 보수적) | 구현, 임계값은 본 실험 div 분포로 결정 예정
- 2026-12-15 10:20 UTC | (설계) RTC 위 Q-learning 스케줄러 추가 (사용자 요청: A, B 둘 다) | 상태 18개 = div 3구간 × 그리퍼(열림/닫힘) × 시간 3구간, 행동 = 다음 쿼리 간격 {d, 8, 16}, 보상 = 쿼리당 -0.1, 성공 +10, semi-MDP γ=0.999/step, α=0.1, ε 0.3→0.05. 학습 init 0-24, 200판 × 3 시드(실측 지연), 평가 init 25-27 90판 (실측/고정 d=4). Q 표는 매 판 저장(끊겨도 이어감) | q.sbatch | 구현
- 2026-12-15 10:12 UTC | (설계) Q 스케줄러 div 구간 경계 결정 | 본 실험 div 분위수(p25/50/75/90): rtc_h0_measured 0.057/0.098/0.222/0.355, rtc_h0_fixed4 0.035/0.048/0.093/0.166, async_h8_measured 0.198/0.398/0.911/1.835 (RTC guidance가 새 계획을 이전 계획에 맞추므로 async보다 div가 훨씬 작음). Q는 8·16스텝 간격도 고르므로 div가 RTC s=d보다 커질 것 → rtc_h0_measured의 ~p33/p66(0.07/0.17)보다 약간 올려 **0.08, 0.2** 사용 | `sbatch --array=0-2 q.sbatch train 0.08,0.2` | 결정
- 2026-12-15 10:21 UTC | Q 학습이 두 번 제출됨(79126, 79135, 둘 다 array 0-2) → 같은 qtrain/seedN/q.json·eval_log.jsonl에 동시 기록 위험 | 명령을 두 번 붙여넣음 | `scancel` 둘 다 + qtrain 폴더 삭제 후 한 번만 재제출(79141). 교훈: 제출 전 `squeue`로 같은 작업이 이미 있는지 확인 | 해결
- 2026-12-15 10:40 UTC | Q 학습 첫 실행 로그(79126_1, 16판) 확인: 정상 동작, 판당 9~22초(200판 ≈ 50분), RTC 실측 d≈10.8스텝(≈500 ms) | 문제 발견: 다음 쿼리 간격 = max(행동, d)라서 실측 지연 d≈11에서는 행동 "바로(d)"와 "8스텝"이 똑같이 11스텝이 됨 → 사실상 행동 2개, 고정 d=4 평가에선 두 행동이 구분되는데 학습에선 구분 안 됨 | 행동 집합을 {d, 8, 16} → {d, 16, 24}로 변경(--q_actions 기본값 0,16,24). 실측: 11/16/24, 고정 d=4: 4/16/24 스텝. 학습 작업 취소 후 qtrain 삭제·재제출 | 해결

## Q 스케줄러 λ 스윕: GPU 노드 확보 지연 + held (Dec 15 11:20 UTC)
- 증상: λ 5개 × 시드 3 = 15개 학습 job 중 3-4개만 실행. 나머지는 CF(노드 부팅) → PD(BeginTime) 반복, 일부는 "user env retrieval failed requeued held".
- 원인: 클라우드 버스트 A100 노드 확보/부팅 실패 (job 문제 아님). held는 사용자가 release 불가.
- 고려했지만 안 쓴 방법: GPU 하나에 시드 3개 동시 실행 → GPU 경합으로 추론 지연(측정 delay d)이 늘어 baseline과 비교 불가.
- 해결: qwatch.sh/qwatch.sbatch (CPU 노드 감시 job) 가 5분마다 held 취소·미완료 시드 재제출(재개 가능), 학습 완료된 λ의 평가를 자동 제출.

## SmolVLA 낮은 성공률 원인 조사 (Dec 15 21:10 UTC, 문헌 조사만, 실행 안 함)
- 2026-12-15 | SmolVLA libero_object 성공률이 논문(96%)보다 낮음 (지연0 sync h50 48.9%, h8 82.2%) | (1) LeRobot 56d1c5b의 LiberoEnvConfig 기본 observation_height/width=360인데 smolvla_libero 체크포인트 입력은 3x256x256 (LeRobot issue #5185: 360px 0/20 vs 256px 6/20). run.sbatch에 해상도 지정이 없어 지금까지 모든 SmolVLA 실험이 360px로 돌았음. (2) 체크포인트 기본 n_action_steps=10, 논문 시뮬 평가는 매 스텝 재질의(1) → h=50 open-loop는 설계 밖. (3) 커뮤니티 재현도 논문보다 낮음(issue #2354, Object 91~96%) | 제안: `--env.observation_height=256 --env.observation_width=256` 추가 후 지연0 h=1/10/50 none 조건 재측정 | 미실행 (사용자 결정 대기)

## SmolVLA 256px 재측정 (Dec 15 21:10 UTC~)
- 2026-12-15 21:02 UTC | `--env.observation_height=256 --env.observation_width=256`을 bash에 단독 입력 → `command not found` | 이것은 명령이 아니라 lerobot 명령 뒤에 붙이는 옵션(인자). 게다가 우리 실험은 lerobot-eval이 아니라 자체 루프(rtc_eval.py)라 sbatch 스크립트 안에서 넘겨야 함 | rtc_eval.py에 `--res` 옵션 추가(기본 256): lerobot 설정에 `--env.observation_height/width=<res>`를 자동으로 붙임 | 해결
- 2026-12-15 | 360px 결과와 256px 결과가 같은 eval_log.jsonl에 섞일 위험(이어하기 기능 때문) | 기존 로그엔 해상도 기록이 없음 | (1) 각 에피소드 기록과 meta.json에 `res` 저장, (2) 기존 로그의 해상도(없으면 360)와 `--res`가 다르면 즉시 종료, (3) 진행 중/기존 실험(run.sbatch, q.sbatch)은 `--res 360`을 명시해 예전과 동일하게 유지, (4) 256px 확인 실험은 새 폴더 `res256/<suite>/sync_h<H>_zero` | 해결
- 2026-12-15 | 빠른 확인 실험 설계 | 지연 0, sync, 밀기 없음, h=1/10/50, libero_object 10 tasks × init 25-27 = 30판씩 (res256.sbatch, 재제출 res256_resubmit.sh) | 결과 대기
- 2026-12-15 22:03 UTC | 256px 확인 결과(지연0 sync, 밀기 없음, 30판): h=10 100% (14.3 q/ep), h=1 86.7% (158 q/ep), h=50 진행 중. 360px 때 h=8 82.2%, h=50 48.9% → 해상도 불일치가 낮은 성공률의 주원인으로 확인 | 전체 256px 재실행 준비(제출 안 함): run.sbatch는 MODE가 `*256`이면 --res 256 (`sbatch run.sbatch full256` → full256/), resubmit.sh 2번째 인자 MODE, q.sbatch 5번째 인자 RES (qtrain256/, full256/), qwatch.sh `bash qwatch.sh 256 "<lams>"`. 업로드용 paste_full256_upload.sh | 사용자 결정 대기
- 2026-12-15 22:10 UTC | 256px B 재실행에서 `sbatch qwatch.sbatch`로 띄운 감시 job이 360px 모드로 동작 | qwatch.sbatch가 `bash qwatch.sh`를 인자 없이 호출 → RES 기본값 360, 256px 학습/평가(qtrain256/, full256/)를 감시하지 않음 | qwatch.sbatch가 받은 인자를 그대로 넘기도록 수정(`bash qwatch.sh "$@"`), 256px 감시는 `sbatch -J wQ256 qwatch.sbatch 256 "0 0.1"`로 별도 제출. 360px 감시 job은 λ0/0.01 360px 평가용으로 유지 | 해결

## 256px 전체 재실행 – Baseline (Dec 15 22:10 UTC~)
- 2026-12-15 | Baseline 감시 job(watchdog.sbatch)이 `resubmit.sh libero_object`로 고정돼 360px(full/)만 감시 → 256px(full256/) 작업이 hold에 걸려도 재제출 안 됨 (B의 qwatch.sbatch와 같은 유형) | watchdog.sbatch가 1번째 인자 MODE를 resubmit.sh에 넘기도록 수정: `sbatch -J wB256 watchdog.sbatch full256` | 해결
- 주의: `sbatch run.sbatch full256`은 업로드된 run.sbatch에 `RES=360; [[ $MODE == *256 ]] && RES=256` 줄이 있어야 256px로 돎 (없으면 폴더만 full256이고 360px). 확인: `grep -n 'RES=' run.sbatch`
- 2026-12-15 23:16 UTC | full256 Baseline: 7/12 완료, idx 0·1·2·4(실측 지연)는 결과도 큐도 없음. 감시 job 79801이 22:51 UTC에 "CANCELLED DUE to SIGNAL Terminated"(시스템 종료, 11:31의 79168과 같은 증상) | 원인 추정: CPU 감시 job이 대부분 sleep이라 저사용률 자동 종료 대상으로 보임(미확인). 빠진 4개는 hold 취소 후 재제출 전에 감시가 죽었거나 작업 실패 | `bash resubmit.sh libero_object full256` 재실행 + 감시 재제출, slurm_79800_{0,1,2,4}.out 확인 | 진행 중
- 2026-12-15 23:16 UTC | full256/rtcadapt0.1_fixed4(A) 결과가 360px 실행과 소수점까지 동일(전체 60.0%/19.9 q, 조건별 66.7/66.7/46.7, steps 195) | 고정 지연+같은 seed라 입력이 바뀌었으면 동일할 수 없음 → A 작업이 업로드 전 run.sbatch(--res 360)로 제출됐을 가능성 | 로그별 "res" 필드 확인 명령 전달, A 스레드에 알림 | 확인 대기

## A(적응형 RTC) 256px 재실행이 실제로는 360px로 돌아감 (12-15 22:10–23:17 UTC)
- 증상: full256/libero_object/rtcadapt0.1_fixed4 결과가 360px 결과와 소수점까지 동일 (60.0%, 19.9 q/ep).
- 원인: A 작업(79786, 79787)을 paste_full256_upload.sh 적용 전에 제출 → 옛 run.sbatch(`--res 360` 고정)가 full256/ 폴더에 360px로 기록.
- 해결: `grep -o '"res": [0-9]*'`로 로그의 res 확인 → A 작업 취소, rtcadapt* 폴더 삭제(rtc_eval.py는 다른 res 로그에 이어쓰기 거부), `grep -q RES=256 run.sbatch` 확인 후 a_resubmit.sh로 재제출.
- 교훈: 스크립트 업로드 후 제출, 제출 직후 첫 로그의 res 필드 확인.
- 2026-12-15 22:12 UTC | `bash qwatch.sh 256 "0 0.1"`가 360px 표를 출력하고 256 학습을 제출하지 않음 | HPC에 256px용 스크립트 업로드(paste_full256_upload.sh)가 안 된 상태라 옛 qwatch.sh가 인자를 무시 | 업로드 후 재실행 → qT256_0, qT256_0.1 시드 3개씩 제출 | 해결
- 2026-12-15 23:22 UTC | (결과) 360px Q λ=0: 24.8% / 16.5 q/ep, λ=0.01: 27.0% / 13.8 q/ep (실측 지연, 90판×3시드) → 벌점 0이어도 RTC s=d(42.2%)보다 낮음. 256px 학습 중 성공률 ~40%로 지연0 256px h10(100%)보다 크게 낮음 → 이제 주된 제한 요인은 해상도가 아니라 RTC 실측 지연(~0.5 s, d≈11). 256px div 분위수 p25/50/75 ≈ 0.08/0.15/0.29 (360px과 거의 같음) → 구간 경계 0.08, 0.2 유지 | 기록
- 2026-12-16 00:40 UTC | (분석) 256px에서도 RTC가 async보다 낮음 (d=4: async h8 80.0% vs RTC s=8 61.1%), RTC 논문과 반대 | 가설: guidance 최대 가중치 기본값 10(LeRobot)이 너무 세서 새 계획이 이전 계획에 붙음(div 0.07 vs async 0.29) → 반응성 저하 | rtcw.sbatch로 가중치 확인(밀기 없음, 30판): w=10 70.0%(jump .077), w=3 86.7%(jump .092), async 93.3%(jump .121) → 가중치↑ = 부드러움↑, 성공률↓. w=0 결과 대기 | 진행 중
  - w=0 실행 실패: LeRobot RTCConfig가 max_guidance_weight > 0만 허용(ValueError) → w=0.01(사실상 0)과 w=1로 재제출

## 가변 h 스케줄러가 고정 h를 못 이기는 이유 분석 (Dec 16 02:10 UTC)
- 관찰: A(규칙)·B(Q-learning) 모두 async h=8에 짐. 기존 표로 확인: 조건(none/mild/moderate)별 최고 방법이 d=4·실측 모두 async h=8 → 조건을 완벽히 알아도 에피소드 단위 이득 G_cond = 0.
- 가설(정리): 가변 h 이득 G ≤ sqrt(I(Z;O)/2) (한 결정 모델, Pinsker+Jensen), 상태를 |O|개로 쪼개면 추정 오차 ~sqrt(|O|)배 → 정보량 작으면 학습 잡음이 이득보다 큼.
- 검증 도구: analyze_info.py (paste_analyze_info.sh). 쿼리 시점은 d=4는 정확, 실측 지연은 d_mean 근사.

## 리포트용 실험 데이터 (Dec 16 02:40 UTC~)
- 2026-12-16 | analyze_info.py(미실행)의 쿼리 시점 복원이 RTC s=d에서 틀림: 주기를 max(h,d)=4로 가정 | rtc_eval.py 루프는 이전 chunk가 대기(pending) 중이면 새 쿼리를 막고, 활성화가 쿼리 검사 뒤에 일어나서 h≤d면 실제 주기는 d+1=5 (190 step / 5 = 38 ≈ 로그 37.6 q/ep로 확인) | 주기 = h (h>d) 또는 d+1 (h≤d)로 수정. fit_sr.py는 루프 규칙을 그대로 재현하고, 복원한 쿼리 수가 로그 n_queries와 맞는지 방법별로 출력 | 해결
- 2026-12-16 03:14 UTC | oracle 작업 80199 중 idx 1(oracle_t0)만 큐에도 없고 slurm 출력 파일(oracle_80199_1.out)도 없음, 나머지 4개는 정상 실행 | 시작 전에 사라짐 (이전의 env-retrieval hold 후 제거와 같은 유형으로 추정, 미확인) | oracle_check.sh 작성(진행·트리거 발동·res 확인), `bash oracle_check.sh fix`로 idx 1만 재제출 → 80213 | 해결
- 2026-12-16 03:55 UTC | h 스윕 끝점으로 async h=50을 넣으려 했으나 rtc_eval.py가 async/rtc에서 h < chunk_size(50)를 assert하고, h+d > 50이면 chunk가 끝나 starve(정지) 발생 | async는 d step 동안 이전 chunk를 계속 쓰므로 h+d ≤ chunk 길이여야 함 | 끝점을 h=45로 변경 (45+4=49) | 해결(실행 전)
- 2026-12-16 03:52 UTC | (1) 재제출한 oracle_t0(80213_1)도 "user env retrieval failed requeued held" | burst 노드의 간헐적 env-retrieval hold (이전과 동일) | `bash oracle_check.sh fix`로 취소 후 재제출 | 진행 중. (2) oracle_80199_3/4.out에 EGLError EGL_NOT_INITIALIZED (eglDestroyContext) | 90/90 완료 후 프로세스 종료 시 렌더러 정리 단계의 오류, 결과에는 영향 없음 | 무시 | 해결
  - 결과(Dec 16): w=0.01 96.7%(밀기 없음, async 93.3%와 같음 → 구현 정상). w=3 전체 90판: d=4 73.3% (w=10 61.1, async 80.0), 실측 43.3% (w=10 37.8, async 62.2). 결론: 기본 세기 10이 과함, 조정해도 async보다 낮음 | 해결(분석 완료)
- 2026-12-16 05:30 UTC | (결과) 256px B 완료: λ0.1 실측 31.1%/15.2q (시드 40.0/37.8/15.6), λ0 실측 26.7%/15.8q, λ0.1 고정4 53.0%/15.9q. 360px과 같은 결론: Q는 async h16/h24, sync h50에 지배당함, λ=0도 성공률 못 올림. 표: B_results_256.md | 기록
- 2026-12-16 05:51 UTC | paste_pilot.sh 붙여넣기 후 셸이 `>` 프롬프트에서 멈춤, pilot 미제출 | 대화형 bash의 history expansion: `echo "!! ..."`의 `!!`가 직전 명령으로 치환되며 따옴표 짝이 깨짐 | Ctrl+C 후 `grep -c '"strong"' rtc_eval.py && sbatch pilot.sbatch` 직접 실행. paste_pilot.sh·paste_hsweep.sh의 `!!` 문구 제거, 이후 붙여넣기 스크립트에 `!` 사용 금지 | 해결
- 2026-12-16 05:55 UTC | (분석 방향) S(r)이 평평한 이유 가설: 280 step 안에 재파지(평균 4~5회)로 회복 가능 → 늦은 반응의 대가가 실패가 아니라 시간 손실 | fit_sr.py --tmax로 시간 제한을 사후적으로 줄여 기울기 재추정 (정책은 남은 시간을 모르므로 max_steps=T 실행과 동일) | paste_tmax.sh | 진행 중
- 2026-12-16 07:50 UTC | verify d0_td4: oracle τ=0과 h24 기준이 180판 모두 거의 같은 결과(40.0% vs 40.0%, 재파지 4.04 vs 4.04, 짝 차이 0±2.6pp) | **버그**: displace()는 venv.step() 뒤에 실행되므로, push 시점 t의 루프 맨 위 쿼리가 쓰는 obs는 push 이전 화면. oracle τ=0은 push를 못 본 채 재계획하고 쿼리 격자를 t+h로 리셋 → push를 보는 첫 쿼리가 오히려 약 h step 뒤(가장 느린 반응). 8cm·강한 push의 oracle τ=0 결과(−5.0, −2.2pp)도 같은 버그 영향. τ=8/16·random은 영향 없음. 분석(tc_rho/fit_sr)도 q=p 쿼리를 반응으로 셈 | fix_oracle.py: trig_t = t + max(τ,1), r 정의를 첫 쿼리 q > p로 변경. paste_fix_oracle.sh로 실행 중이던 oracle 작업 취소, 기존 oracle_t0 폴더를 oracle_t0_stalebug로 옮기고 4개 설정 oracle만 재실행(기준 h24는 재사용: push 추첨은 trigger와 무관) | 진행 중
- 2026-12-16 13:05 UTC | (결과) 버그 수정 oracle로 짝지은 검증 4개 (180판, async h24 기준 대비, push 조건 판만): d0_td4 예측 +0.0 [0,4.2] / 실측 +1.1±2.9; d0_td3 +1.7 [0,7.8] / −1.1±2.9; d0_td5 +0.0 [0,3.9] / +1.1±3.4; d4_td5 +3.5 [0,8.5] / **+3.9±3.3** (90%, 유일하게 0 밖). 4개 모두 예측 CI 안. 파일럿(50판)의 ρ 추정은 불안정(d0_td4 0.29→1.0, d4_td5 1.0→0.59). tmax 분석: 8cm는 T를 줄여도 기울기 ≈0 (회복 가설 기각), 강한 push는 T=220/180에서 −0.44로 가팔라짐(CI 0 근처). 후속: paste_rerun_oracle.sh (8cm·강한 push oracle τ=0 재실행, d4_td5 새 init 43-60 반복) | 기록

## 2026-12-16 (thread "필요 데이터 확보 (7)")
- **libero_goal: push not applied in 20% of episodes.** Log `err: RuntimeError('no movable object of interest')` (36/180 eps). Cause: the push code looks up the task's object of interest as a free-joint body; some LIBERO-Goal tasks (e.g. task 0) target fixtures/articulated objects. Fix: none (deadline 12-17); reported as a caveat, goal row interpreted with care.
- **Prediction rule mixed runs.** tc_rho.py fit the deadline model on ALL async_h* runs in a root, so when h5/h8 controls (or h8/h45 in full256_strong) existed, S_ok/rho were pooled across horizons (strong: S_ok .45 -> .71). Fix: `--fit_base` (model from the h24 base run only) used for every setting in the final table (paste_final2.sh).
- **Divergence scheduler gain was a query-count effect.** div_thr010/022 gave +11..19 pp over h24 but used 35-48 q/ep vs 11.5. Fix: query-matched fixed-h controls (async h5/h8, paste_hctl.sh) -> scheduler = fixed-h at the same budget.
- **status_all.sh shows "Traceback" for finished jobs.** These are the EGL/OpenGL cleanup at interpreter exit (all such jobs reached the target episode count); harmless.
- **New OOD session -> `No module named numpy`.** The venv is not active in a fresh session; every paste now starts with `source $SCRATCH/lerobot/.venv/bin/activate`.

## 2026-12-16 설정 점검 (thread "실험 설정 오류 점검")
- 코드 검토 결과 (데이터 확인 전):
  - **init 번호 순환 (확인 필요)**: LeRobot 56d1c5b LiberoEnv.reset은 `init_states[init_state_id % len(init_states)]`를 씀. LIBERO는 과제당 init 50개 → d4_td5b의 init 43-60 중 50-60은 실제로 0-10. d4_td5c(0-24)와 11개 init(과제당)이 겹침 → "새 init 43-60"이 아니라 43-49 + 0-10. 시드(밀기 크기·방향, 정책 노이즈)는 ep 번호로 정해져 다르므로 같은 에피소드 복제는 아님. 영향: 합친 610판의 독립성이 약간 과대평가, 결론 방향은 그대로. 개수는 audit.txt로 확인.
  - **fa02 오경보 시각 미기록**: `--fa_rate` 오경보는 n_fa/n_extra로만 세고 fd_fire 목록에 안 들어감 → sensor_eval.py 표의 P(hit)/false alarms/ep 열이 oracle_t0_fa02에서 0으로 나옴 (성공률·짝 차이·q/ep는 정상). 보고서에 fa02 오경보 수는 n_fa/n_extra로 써야 함.
  - **random 대조군 설계**: randtrig은 밀기 조건 판이면 밀기가 실제로 안 일어나도 U[10,150]에 한 번 쿼리 → oracle(밀기 난 판만)보다 추가 쿼리가 약간 많음. 버그 아님, 보고서에 명시.
  - 확인 OK: 짝짓기(ep 번호로 seed = 777·100003+ep → 같은 task/init/밀기 크기·방향, oracle/random/센서는 별도 rng), init override가 실제 적용됨(reset이 init_state_id를 set_init_state 직전에 읽음), push 후 첫 관측은 p+1(oracle·추적기·LiDAR 모두 p+1에 처음 발동 가능 → 공정), 고정 지연 d, async 주기 규칙과 tc_rho/sensor_eval 쿼리 재현 일치, stalebug 폴더 분석 제외, 모든 GPU sbatch에 revision 고정, max steps object/spatial 280, goal 300.
- 데이터 점검 결과 (audit.txt, 18:03 UTC): **설정 오류 0건.** verify 13개 tag + full256 + full256_strong 모든 폴더에서 기록된 설정(method, h, delay, trigger_dist, conditions, init 범위, suite, seed 777, 센서/oracle 옵션)이 폴더 이름과 일치, res 256, 중복 ep 0, 에피소드 수 완전(stalebug 폴더만 불완전, 분석 제외), 짝 비교 run끼리 task/init/cond와 밀기 크기 100% 일치. 고정 지연 run은 d_mean = 4/8 정확, 실측 지연 sync/async d=8, RTC d≈10-12.
  - oracle 발동 시점: τ=0은 push 후 1 step(최대 5 = 이전 쿼리 대기 d+1, d8은 9), τ=4/8/16도 정확히 τ step 후 → **τ=16 +7.2pp는 설정 문제 아님**(통계적 이상치로 해석, 비교 17개 중 하나).
  - LIBERO init 개수 50 확인 → d4_td5b(43-60) = 실제 43-49 + 0-10, d4_td5c(0-24)와 과제당 11개 init 겹침 (확정). 보고서에서 "new inits" 표현 수정, 합친 610판 CI는 약간 낙관적.
  - HF 캐시에 smolvla_libero 스냅샷 2개: a24f1f(고정값) + 1611e7(main, 12-15 08:20 고정 전 360px 스모크가 받은 것). 현재 모든 GPU sbatch에 고정 있음 → 보고서 결과는 모두 a24f1f.
  - HPC tc_rho.py md5가 로컬과 다름: HPC는 paste_final2.sh의 파이썬 패치로 --fit_base를 넣은 버전, 로컬은 같은 기능을 직접 작성한 버전(FITUSE 3곳, q > p 수정 동일). git에는 HPC 파일을 올리는 게 정확.
  - goal: 36/180 판 'no movable object'(이미 기록), push 발생 66/180뿐. spatial push 55/180. 두 suite 행은 표본이 작음.
