# 사용한 코드 정리 (간단 설명판) — 2026-12-16

GitHub(github.com/riteshdoijode/Reinforcement-Leaning)에 올릴 코드 목록과 각 파일이 한 일.
자세한 변경 이력은 `code_for_git.md`, 문제·해결 기록은 `sim_env/rtc_eval/ISSUES_LOG.md` 참고.

**상태 표시**
- ⭐ 최종: 최종 보고서 결과를 만든 코드 (꼭 올리기)
- ○ 보조: 상태 확인, 재제출 등 실행을 도운 코드 (올려도 되고 빼도 됨)
- △ 이전 단계: 중간 발표/예비 보고서 단계 결과 (보고서에서 언급하면 올리기)
- ✕ 구버전/대체됨: 360px 시절 또는 버그가 있던 결과용. 기록용으로만 올리기
- 📋 paste_*.sh: 휴대폰에서 HPC로 코드를 옮기려고 만든 "붙여넣기용" 묶음 (대부분 base64로 파일을 써 넣고 sbatch 제출). **git에는 안 올려도 됨** (안에 든 실제 파일만 올리면 됨)

---

## 0. 재현 환경 (README에 적을 것)
- LeRobot 커밋 `56d1c5b1829bb3f06e719f1bd80441bb117de77d` (2026-12-03), uv + Python 3.12, `lerobot[libero,pi,smolvla]`, `MUJOCO_GL=egl`
- 모델 `lerobot/smolvla_libero`, revision `a24f1f380461b665158d52acd140152c79e8b36d` 고정, 항상 `--policy.compile_model=false`
- 카메라 256×256 (학습 해상도). 12-15 21시 UTC 이전 SmolVLA 결과는 360px라 최종 결과에서 제외
- GPU: NYU HPC Burst A100-SXM4-40GB, Slurm 계정 rob_gy_6323-2026fa
- HPC 위치: `/scratch/tl5060/rtc_eval/` (프로젝트 파일 `sim_env/rtc_eval/`과 같은 내용)

---

## 1. 최종 실험 (LIBERO + SmolVLA, 현실 지연 평가) — `sim_env/rtc_eval/`

### 1-1. 평가 핵심 코드
| 파일 | 상태 | 하는 일 |
|---|---|---|
| `rtc_eval.py` | ⭐ | **모든 GPU 실험의 본체.** SmolVLA를 LIBERO에서 돌리면서 추론 지연 d 스텝 동안 시뮬레이션이 계속 흐르게 함. 실행 방식 sync / async / RTC, 고정 h, 밀기(push) 교란(none/mild/moderate/strong, `--trigger_dist`), 규칙 기반 계획차이 스케줄러(`--adapt_thr`), Q-learning 스케줄러(`--q_mode`), oracle 재쿼리(`--oracle_tau`), 무작위 재쿼리 대조군(`--rand_trigger`), 놓침/오경보 신호(`--oracle_miss`, `--fa_rate`), 노이즈 위치 추적기(`--pt_*`), 평면 LiDAR(`--lidar_*`). 매 판 결과를 `eval_log.jsonl`에 기록 |
| `fix_oracle.py` | ⭐ | oracle τ=0 버그(밀기 직후 프레임이 밀기 이전 화면) 수정 패치. rtc_eval.py/tc_rho.py/fit_sr.py에 적용. **이미 적용된 상태로 올리면 됨** |

### 1-2. Slurm 작업 스크립트 (무엇을 돌렸나)
| 파일 | 상태 | 하는 일 |
|---|---|---|
| `run.sbatch` | ⭐ | 기본 비교 12개 방법 (sync h50/h8, async h8, RTC h8, RTC s=d × 지연 실측/200ms 고정/0) + 적응형 RTC(idx 12,13). `full256` 모드가 최종 |
| `res256.sbatch` | ⭐ | 256px 확인 실험 (지연 0, 밀기 없음, h=1/10/50) → 해상도 문제 해결 확인 |
| `hsweep.sbatch` | ⭐ | async 고정 h 스윕 h=5/12/16/32/45 (d=4) → 성공률-쿼리수 곡선 |
| `rtcw.sbatch` | ⭐ | RTC 가이던스 세기 W 실험 |
| `q.sbatch`, `qwatch.sh`, `qwatch.sbatch` | ⭐ | (B) RTC 위 Q-learning 스케줄러 학습·평가, λ(쿼리 벌점) 스윕 자동 감시 |
| `oracle.sbatch` | ✕ | 8cm push에서 oracle τ=0/8/16, random. **τ=0 결과는 버그판** (이후 fix_oracle 후 재실행) |
| `strong.sbatch` | ⭐ | 강한 push(4–8cm)에서 h8/h24/h45 + oracle/random |
| `pilot.sbatch` | ⭐ | 이득이 날 만한 설정 찾기 (trigger 거리 × 지연 d 6개 조합) |
| `verify.sbatch` | ⭐ | 고른 설정에서 h24 기준 vs oracle τ=0 짝지은 비교 (180판). 인자: TAG TD DELAY INITS SUITE |
| `sensor.sbatch` | ⭐ | 정보 품질 스윕: oracle τ=4/8/16, 놓침 50%, 오경보, random, 위치 추적기 σ, LiDAR |
| `divsched.sbatch` | ⭐ | 계획차이(div) 스케줄러를 양성 설정(d4_td5, d4_td5b)에 적용 |
| `hctl.sbatch` (`paste_hctl.sh` 안에 있음) | ⭐ | div 스케줄러와 쿼리 수를 맞춘 고정 h5/h8 대조군. **로컬 파일 없음 → paste_hctl.sh에서 꺼내서 올리기** |
| `check_baseline.sbatch`, `check_init.sbatch` (`paste_check_init.sh` 안) | ○ | 성공률 0% 진단용 (기본 lerobot-eval / 우리 루프 init 0-9) |

### 1-3. 분석 코드 (CPU, 로그 → 숫자)
| 파일 | 상태 | 하는 일 |
|---|---|---|
| `summarize.py` | ⭐ | 방법별 성공률·쿼리수·GPU-s 표 + summary.csv |
| `tc_rho.py` | ⭐ | **마감 시간 모델**: 고정 h 기준 로그만으로 push→그리퍼 닫힘 시간 T_c 분포(Kaplan-Meier)를 재고 oracle 이득·상한을 미리 예측, 이후 짝지은 관측값과 비교. `--fit_base`(h24 기준만으로 적합) 판이 최종. ⚠ HPC에서 돌린 판(md5 dae5a15e…)과 로컬 사본(md5 325853e8…)이 조금 다름 → **HPC 판을 올리기** |
| `sensor_eval.py` | ⭐ | 센서/신호별 짝지은 이득, 예측 이득, hit·오경보·추가 쿼리 수 |
| `fit_sr.py` | △ | 반응시간 모델 S(r) 로지스틱 적합 + oracle 이득 예측 (8cm 설정에서 S(r)이 평평 → 이득 ~0 결론). `--tmax` 옵션 |
| `analyze_info.py` | △ | 정보량 I(Z;O), AUC, 상한 √(I/2) 계산 (이론 절의 숫자) |
| `audit_cfg.py` | ⭐ | 모든 결과 폴더의 설정 점검 (해상도 256, 짝짓기, 중복, oracle 발동 지연 등) → 오류 0건 확인 |
| `div_quantiles.py` | ○ | 계획차이 분위수 → 스케줄러 임계값 정하기 |
| `qdump.py` | ○ | 학습된 Q 테이블의 greedy 정책 출력 |

### 1-4. 그림 코드
| 파일 | 상태 | 하는 일 |
|---|---|---|
| `reports/final/figs/make_fig_final.py` | ⭐ | 최종 그림 2장: 예측 vs 관측 oracle 이득, 쿼리 수 대 이득(고정 h 곡선 vs 스케줄러/센서). 숫자 하드코딩 |
| `reports/final/figs/make_fig_sr.py` | △ | S(r) 예측 그림 (숫자 하드코딩) |
| `make_plots_rtc.py` | ⭐ | 기본 비교 그림 2장 + 표 (summary.csv 입력) |
| `plot_a256.py` | ⭐ | A(적응형 RTC) vs Baseline 256px 그림 |
| `plot_q_lam.py` | ⭐ | Q 스케줄러 λ 스윕 그림 |

### 1-5. 실행 보조 (상태 확인·재제출)
| 파일 | 상태 | 하는 일 |
|---|---|---|
| `check.sh`, `status_all.sh` | ○ | 큐·진행 판 수·표·최근 오류 확인 |
| `oracle_check.sh`, `strong_check.sh`, `pilot_check.sh`, `hsweep_check.sh`, `sensor_check.sh` | ○ | 각 실험별 진행 확인 (`fix` 인자 = 멈춘 작업 재제출) |
| `resubmit.sh`, `res256_resubmit.sh`, `a_resubmit.sh` | ○ | "user env retrieval failed" 로 멈춘(held) 작업 취소 후 재제출 |
| `watchdog.sbatch` | ○ | CPU 노드에서 5분마다 resubmit.sh 자동 실행 |

### 1-6. 붙여넣기용 묶음 📋 (git 불필요)
`paste_to_hpc.sh`, `paste_update_q.sh`, `paste_res256.sh`, `paste_full256_upload.sh`, `paste_q_lam.sh`, `paste_q_w3.sh`, `paste_qwatch.sh`, `paste_qdump.sh`, `paste_a_w_upload.sh`, `paste_rtcw.sh`, `paste_rtcw_full.sh`, `paste_resubmit.sh`, `paste_resubmit_watchdog.sh`, `paste_watchdog.sh`, `paste_check_baseline.sh`, `paste_check_init.sh`, `paste_analyze_info.sh`, `paste_report_data.sh`, `paste_oracle.sh`, `paste_oracle_check.sh`, `paste_hsweep.sh`, `paste_strong.sh`, `paste_all_results.sh`, `paste_pilot.sh`, `paste_fix_oracle.sh`, `paste_rerun_oracle.sh`, `paste_more_cases.sh`, `paste_sensor.sh`, `paste_sensor_b.sh`, `paste_tmax.sh`, `paste_status.sh`, `paste_divsched.sh`, `paste_hctl.sh`, `paste_d4_td5c.sh`, `paste_fitbase.sh`, `paste_final_results.sh`, `paste_final2.sh`, `paste_audit.sh`

예외: `paste_final2.sh`는 최종 숫자를 뽑은 분석 순서(어떤 폴더에 어떤 분석을 돌렸는지)가 적혀 있어서 `scripts/run_final_analysis.sh` 같은 이름으로 하나만 올리면 재현에 도움됨.

### 1-7. 결과 정리 문서 (코드 아님, 요약만 올리기)
`B_results_256.md`, `results/*.md`(a_256, baseline_256_vs_360, final_results_notes, final_results2_notes), `README_ko.md`, `ISSUES_LOG.md`

---

## 2. 이전 단계 실험 △

### 2-1. pi0.5 동기 h 스윕 (Dec 6–7) — `sim_env/libero_sweep/`
| 파일 | 하는 일 |
|---|---|
| `timed_eval.py` | lerobot-eval에 쿼리 시간 측정 래퍼 추가 |
| `sweep_h.sbatch` | h=50/16/8/4/1 배열 작업 (pi05_libero_finetuned, libero_object 30판) |
| `summarize.py` | 성공률·쿼리수·GPU-s 표 |
| `diagnose.sh` | 작업 상태 진단 |

### 2-2. Q-learning h 스케줄러 (pi0.5, Dec 7–9, 중간 발표) — `sim_env/qlearn/`
| 파일 | 하는 일 |
|---|---|
| `qsched.py` | 27상태(계획차이×그리퍼×시간) 표 Q-learning으로 h∈{1,4,8,16,50} 선택, 물체 밀기 교란 |
| `train_q.sbatch`, `eval_q.sbatch` | 학습(3시드×200판) / 평가(90판) |
| `summarize_q.py` | 결과 표 |
| `run_all.sh`, `check.sh` | 한 번에 제출 / 상태 확인 |

### 2-3. 기타 그림
- `reports/team_share/make_plots.py`: 중간 발표용 Q 스케줄러 그림
- `reports/team_share/make_docx_en.js`: 팀 공유 영어 docx 생성 (코드 아님에 가까움, 생략 가능)

---

## 3. 구버전·대체된 것 ✕ (올린다면 `legacy/`에)
- 360px 시절 결과를 만든 실행: `run.sbatch full`(기본), 첫 A·B 실행 → 같은 코드, 결과만 무효 (256px로 전부 재실행)
- `oracle.sbatch`의 oracle_t0 결과, `*stalebug*` 폴더 → 버그판
- `sensor.sbatch`의 fa02 P(hit)/오경보 열 → 보고서에 쓰지 않기
- `rtc_eval.py`의 `--fd_*`(프레임 차이 센서) 옵션 → 만들었지만 사용 안 함

---

## 4. git 폴더 구성 제안 (간단)
```
final/            rtc_eval.py, fix_oracle.py(적용 기록), *.sbatch(1-2), 분석(1-3), 그림(1-4), run_final_analysis.sh
final/tools/      check/status/resubmit/watchdog (1-5)
earlier/libero_sweep/, earlier/qlearn/
docs/             README(재현 환경 = 0절), ISSUES_LOG.md, 결과 요약 md
```
