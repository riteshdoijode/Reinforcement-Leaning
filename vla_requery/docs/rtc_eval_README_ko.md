# RTC vs 고정 h 비교 (LIBERO + SmolVLA, 현실 지연 평가) — 2026-12-15

## 무엇이 예전과 다른가
- 예전: 추론하는 동안 시뮬이 멈춤 → 추론 시간이 공짜.
- 지금: 쿼리마다 GPU 추론 시간(ms)을 재서 d = ceil(ms/50ms) 스텝만큼 시뮬이 계속 흘러감.
  - sync : 그동안 로봇이 멈춰 기다림 → 새 chunk를 처음부터 h개 실행
  - async: 그동안 예전 chunk를 계속 실행 → 새 chunk의 d번째부터 이어서 실행 (RTC 없음)
  - rtc  : async와 같지만, 새 chunk를 만들 때 예전 chunk의 남은 부분에 맞춰 이어지도록 유도 (LeRobot RTCProcessor)
- 모델: lerobot/smolvla_libero. 밀기 조건 none / mild 1-2cm / moderate 2-4cm, 테스트 init 25,26,27 × 10 tasks × 3 = 90 ep/방법.

## 방법 (run.sbatch 배열 번호)
| idx | 방법 | h | 지연 |
|---|---|---|---|
| 0 | sync (h=50 베이스라인) | 50 | 실측 |
| 1 | sync 짧은 h | 8 | 실측 |
| 2 | async (RTC 없음) | 8 | 실측 |
| 3 | RTC | 8 | 실측 |
| 4 | RTC 최대 빈도 (s=d) | 0 | 실측 |
| 5-9 | 위와 동일 | | 4스텝(200ms) 고정 = 느린 온보드 GPU 가정 |
| 10, 11 | sync h50 / h8 | | 0 (예전 방식, 참고용) |

## 기록하는 값
성공률, 쿼리 수/ep, GPU-s/ep, ms/쿼리, d, hold(멈춰 기다린 스텝), starve(실행할 행동이 없던 스텝),
jump(chunk 갈아탈 때 행동 변화 크기), |da|(평균 행동 변화), div(계획 차이: 나중 스케줄러용)

## 실행
1. paste_to_hpc.sh 통째로 붙여넣기 → $SCRATCH/rtc_eval 생성
2. 스모크: cd $SCRATCH/rtc_eval && sbatch --array=0,3 run.sbatch smoke
   확인: bash check.sh smoke   (또는 tail -30 logs/slurm_*.out)
3. 본 실행: sbatch run.sbatch
4. 결과: bash check.sh
