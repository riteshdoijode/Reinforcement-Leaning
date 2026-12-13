#!/usr/bin/env bash
# Box-moved recovery experiments (+ Q-scheduler: ssmoke/strain/seval/svideo at the bottom). Run INSIDE the Arena container from /workspaces/isaaclab_arena, GR00T server up.
# This folder (a copy of replan_gate + recovery.py + run_rec.py) is bind-mounted over replan_gate by rec_inner.sh,
# so the original replan_gate on disk is never touched.
#
#   bash replan_gate/rec_exp.sh smoke                 # recovery, shipped chunk mode, 1 batch of 5 moved-box episodes, trace
#   bash replan_gate/rec_exp.sh eval <gate> <tag>     # recovery, nominal + moved box, EVAL_BATCHES batches -> $OUT/eval_<tag>
#   bash replan_gate/rec_exp.sh base <gate> <tag>     # same, recovery OFF (baseline with the same longer time limit)
#   bash replan_gate/rec_exp.sh video <tag>           # recovery, 1 env, moved box, VIDEO_BATCHES episodes, mp4 + trace
#   bash replan_gate/rec_exp.sh videobase <tag>       # same, recovery OFF (for a side-by-side)
#     VIDEO_ENVS=5: run the video in the same 5-env batch as the evals (only env 0 is filmed); 1-env runs behave
#     differently with the 1 kg box (3/3 single-env recovery episodes picked the box up but never let go at the bin)
#     <gate> = chunk (shipped) | keeponly
#
# Disturbance = the baseline table's: 1 kg box, teleported 15 cm toward -y at control step 25 (0.5 s).
# Time limit: EPISODE_S (default 36 s; the env's own is 30 s). episodes.csv has both `success` (within EPISODE_S)
# and `success_30s` (within the standard 30 s).
set -euo pipefail
cd /workspaces/isaaclab_arena
PY="${PY:-/isaac-sim/python.sh}"
export ARENA_ASSETS_PRODUCTION="${ARENA_ASSETS_PRODUCTION:-1}"
NUM_ENVS="${NUM_ENVS:-5}"
OUT="${OUT:-/eval/replan}"
K="${K:-8}"
PORT="${PORT:?PORT must be set}"
SIM_DEVICE="${SIM_DEVICE:-cpu}"
EPISODE_S="${EPISODE_S:-36}"
MAX_STEPS=$(awk "BEGIN{print int($EPISODE_S*50+0.5)+10}")
mkdir -p "$OUT"

arena_args() {
  echo --num_envs "$1" --enable_cameras --device "$SIM_DEVICE" \
    galileo_g1_locomanip_pick_and_place --object brown_box --embodiment g1_wbc_joint
}
calib_arg() { [ -f "$OUT/calib.json" ] && echo --calib "$OUT/calib.json" || true; }
run() { "$PY" -m replan_gate.run_rec --remote_port "$PORT" --k "$K" --episode_s "$EPISODE_S" --max_steps "$MAX_STEPS" "$@"; }
# PUSH_T: when the box moves. Default 25 = control step 25 (0.5 s), as in the baseline table.
#   PUSH_T=prox0.38 = the first step a wrist comes within 0.38 m of the box (robot already approaching; tests the back-up)
move_args() {
  local tr=(--trigger time --push_time_step "${PUSH_T:-25}")
  [[ "${PUSH_T:-25}" == prox* ]] && tr=(--trigger proximity --trigger_dist "${PUSH_T#prox}")
  echo --push_mode teleport --teleport_dist 0.15 --push_direction=-y "${tr[@]}" --box_mass 1.0
}
gate_args() {
  case "$1" in
    keeponly) echo --method threshold --dn_threshold 1e9 --max_age 100000 ;;
    *)        echo --method "$1" ;;
  esac
}

cmd="${1:-}"; shift || true
case "$cmd" in
  smoke)
    run --mode eval --method chunk --recovery --label rec_smoke --conditions push --batches 1 --seed0 1000 --trace \
        $(calib_arg) $(move_args) ${REC_EXTRA:-} --out "$OUT/eval_rec_smoke${SMOKE_SUFFIX:-}" $(arena_args "$NUM_ENVS")
    ;;
  eval|base)
    g="$1"; tag="$2"; recflag=(--recovery); [ "$cmd" = base ] && recflag=()
    run --mode eval $(gate_args "$g") "${recflag[@]}" --label "$tag" --conditions "${CONDS:-nominal,push}" \
        --batches "${EVAL_BATCHES:-4}" --seed0 "${SEED0:-1000}" $(calib_arg) $(move_args) ${REC_EXTRA:-} \
        --out "$OUT/eval_${tag}" $(arena_args "$NUM_ENVS")
    ;;
  video|videobase)
    tag="${1:-rec_video}"; recflag=(--recovery); [ "$cmd" = videobase ] && recflag=()
    run --mode eval --method chunk "${recflag[@]}" --label "$tag" --conditions push --batches "${VIDEO_BATCHES:-3}" \
        --seed0 "${SEED0:-1000}" $(calib_arg) $(move_args) ${REC_EXTRA:-} --record_video --trace \
        --third_person "${VIEWS:-cam_pick,cam_side}" --film_envs "${FILM_ENVS:-0}" --out "$OUT/video_${tag}" $(arena_args "${VIDEO_ENVS:-1}")
    ;;
  # ---- Q-scheduler on top of the recovery (sched.py), 2026-12-10. Moved-box training only.
  #   ssmoke                       1 training batch (5 moved-box episodes) with trace -> $OUT/train_smoke
  #   strain <tag> <seed0>         TRAIN_BATCHES batches of moved-box episodes -> $OUT/train_<tag>/qtable.npz
  #   seval <method> <tag> [qtab]  eval with recovery: method qsched (needs qtab, path under $OUT) or fixsched8/16/50
  #   svideo <tag> <qtab>          qsched + recovery video, 5-env batch, every env filmed
  ssmoke)
    run --mode train --method qsched --recovery --label sched_smoke --conditions push --batches 1 --seed0 4242 --trace \
        --switch_cost "${SWITCH_COST:-0.05}" $(calib_arg) $(move_args) ${REC_EXTRA:-} \
        --qtable "$OUT/train_smoke/qtable.npz" --out "$OUT/train_smoke" $(arena_args "$NUM_ENVS")
    ;;
  strain)
    tag="$1"; s0="$2"
    run --mode train --method qsched --recovery --label "train_$tag" --conditions push --batches "${TRAIN_BATCHES:-30}" \
        --seed0 "$s0" --switch_cost "${SWITCH_COST:-0.05}" $(calib_arg) $(move_args) ${REC_EXTRA:-} \
        --qtable "$OUT/train_$tag/qtable.npz" --out "$OUT/train_$tag" $(arena_args "$NUM_ENVS")
    ;;
  seval)
    m="$1"; tag="$2"; qt=(); [ -n "${3:-}" ] && qt=(--qtable "$OUT/$3")
    run --mode eval --method "$m" "${qt[@]}" --recovery --label "$tag" --conditions "${CONDS:-nominal,push}" \
        --batches "${EVAL_BATCHES:-4}" --seed0 "${SEED0:-1000}" --switch_cost "${SWITCH_COST:-0.05}" $(calib_arg) \
        $(move_args) ${REC_EXTRA:-} --out "$OUT/eval_${tag}" $(arena_args "$NUM_ENVS")
    ;;
  svideo)
    tag="$1"; qt="$2"
    run --mode eval --method qsched --qtable "$OUT/$qt" --recovery --label "$tag" --conditions push \
        --batches "${VIDEO_BATCHES:-1}" --seed0 "${SEED0:-1000}" --switch_cost "${SWITCH_COST:-0.05}" $(calib_arg) \
        $(move_args) ${REC_EXTRA:-} --record_video --trace --third_person "${VIEWS:-cam_pick,cam_side}" \
        --film_envs "${FILM_ENVS:-0}" --out "$OUT/video_${tag}" $(arena_args "${VIDEO_ENVS:-1}")
    ;;
  *)
    sed -n 2,15p "$0"; exit 1 ;;
esac
