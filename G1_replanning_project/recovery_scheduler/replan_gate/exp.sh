#!/usr/bin/env bash
# Experiment driver. Run INSIDE the Arena container from /workspaces/isaaclab_arena, with the GR00T server up.
#
#   bash replan_gate/exp.sh smoke        # 1 env, shipped policy, 1 episode   (VIZ=kit to watch it)
#   bash replan_gate/exp.sh pilot        # force sweep + always-switch nominal/push runs
#   bash replan_gate/exp.sh calibrate    # -> $OUT/calib.json (d_n scale/bins, hand range, trigger, delay, force)
#   bash replan_gate/exp.sh train [tag method seed0]   # Q-gate training; no args = P1, P2, P3 in sequence
#   bash replan_gate/exp.sh eval [methods...]          # baselines; default: chunk always crossfade threshold
#   bash replan_gate/exp.sh evalq [tag method]         # trained policies; no args = P1, P2, P3
#   bash replan_gate/exp.sh report       # -> $OUT/report/summary.md + plots
#   bash replan_gate/exp.sh lasting <chunk|keeponly|always> [tag]   # lasting disturbance: box teleported 4 cm at 0.5 s
#   bash replan_gate/exp.sh dntrig <thr> <tag> [lasting]            # keep-only + switch mid-plan only if d_n > thr
#   bash replan_gate/exp.sh lastprox <chunk|keeponly|dntrig:THR> [tag]  # same teleport, at wrist distance 0.40 m
#   bash replan_gate/exp.sh lastsmoke    # short teleport smoke test (keep-only, 1 batch, 160 steps, trace)
#   bash replan_gate/exp.sh shovesmoke <dist>                        # force-shove smoke test (keep-only, 160 steps, trace)
#   bash replan_gate/exp.sh shove <dist> <gate> <tag>                # eval under a closed-loop force shove of <dist> m
#   bash replan_gate/exp.sh trainshove <dist> <tag> <method> <seed0> # Q-gate training under the same shove
#     <gate> = chunk | always | keeponly | dntrig:THR | qgate:TAG | qgate_nodn:TAG   (TAG -> $OUT/qtable_TAG.npz)
#
# Knobs (env vars): NUM_ENVS=5  OUT=/eval/replan  K=8  SIM_DEVICE=cpu  VIZ=  PORT=5555
#   PILOT_BATCHES=2  TRAIN_BATCHES=10  EVAL_BATCHES=4   (episodes = batches x NUM_ENVS per condition)
set -euo pipefail
cd /workspaces/isaaclab_arena 2>/dev/null || cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PY:-/isaac-sim/python.sh}"
export ARENA_ASSETS_PRODUCTION="${ARENA_ASSETS_PRODUCTION:-1}"   # see code/patches/patch_arena_nucleus.py
NUM_ENVS="${NUM_ENVS:-5}"
OUT="${OUT:-/eval/replan}"
K="${K:-8}"
PORT="${PORT:-5555}"
SIM_DEVICE="${SIM_DEVICE:-cpu}"
VIZ_ARGS=()
[ -n "${VIZ:-}" ] && VIZ_ARGS=(--viz "$VIZ")
mkdir -p "$OUT"

arena_args() {  # $1 = num_envs ; Arena top-level flags must precede the environment name
  echo --num_envs "$1" --enable_cameras --device "$SIM_DEVICE" "${VIZ_ARGS[@]}" \
    galileo_g1_locomanip_pick_and_place --object brown_box --embodiment g1_wbc_joint
}
calib_arg() { [ -f "$OUT/calib.json" ] && echo --calib "$OUT/calib.json" || true; }
run() { "$PY" -m replan_gate.run --remote_port "$PORT" --k "$K" "$@"; }
# closed-loop force at the box's base (1 cm above its bottom; a force at the CoM tips this box), always toward -y
# (+y hits the shelf about 15 cm away), fired at step 25 (0.5 s, hands ~0.45 m away) as in the lasting-teleport test
# The box is set to 1 kg in every shove run, nominal and shoved alike (user, 2026-12-09; G1 EDU payload is 3 kg).
# <dist> "tp0.15" = fallback: teleport 0.15 m instead of the force shove (same direction, timing and mass).
shove_args() {
  local mv=(--push_mode shove --shove_dist "$1")
  [[ "$1" == tp* ]] && mv=(--push_mode teleport --teleport_dist "${1#tp}")
  echo "${mv[@]}" --push_direction=-y --trigger time --push_time_step 25 --box_mass 1.0
}
gate_args() {  # gate spec -> run.py gate flags
  case "$1" in
    keeponly)      echo --method threshold --dn_threshold 1e9 --max_age 100000 ;;
    dntrig:*)      echo --method threshold --dn_threshold "${1#dntrig:}" --max_age 100000 ;;
    qgate:*)       echo --method qgate --qtable "$OUT/qtable_${1#qgate:}.npz" ;;
    qgate_nodn:*)  echo --method qgate_nodn --qtable "$OUT/qtable_${1#qgate_nodn:}.npz" ;;
    *)             echo --method "$1" ;;
  esac
}

cmd="${1:-}"; shift || true
case "$cmd" in
  smoke)
    run --mode eval --method chunk --conditions nominal --batches 1 --out "$OUT/smoke_chunk" $(arena_args 1)
    run --mode eval --method always --conditions push --batches 1 --out "$OUT/smoke_always" $(arena_args 1)
    echo "Check $OUT/smoke_*/episodes.csv (outcome, push_disp_m, fetch_ms_mean)."
    ;;
  pilot)
    # pilot [force|always|chunk]  (no argument = all three, one after another)
    parts=("$@"); [ ${#parts[@]} -eq 0 ] && parts=(force always chunk)
    for part in "${parts[@]}"; do case "$part" in
      force)  # time-triggered push away from the robot -> box displacement per force (N)
        run --mode calib_force --method chunk --forces "${FORCES:-0.5,1,2,4}" --batches 1 --seed0 100 \
            --out "$OUT/pilot_force" $(arena_args "$NUM_ENVS") ;;
      always) # d_n noise floor, contact distance, first look at d_n after a push
        run --mode eval --method always --conditions nominal,push --batches "${PILOT_BATCHES:-2}" --seed0 100 \
            --out "$OUT/pilot_always" $(arena_args "$NUM_ENVS") ;;
      dv*)    # velocity-push sweep value, e.g. dv0.25 (time-triggered at step 25, shipped policy)
        run --mode calib_force --method chunk --push_mode velocity --forces "${part#dv}" --batches 1 --seed0 100 \
            --out "$OUT/pilot_${part}" $(arena_args "$NUM_ENVS") ;;
      chunk)  # shipped policy on the same seeds (go/no-go: can anything recover?)
        run --mode eval --method chunk --conditions nominal,push --batches "${PILOT_BATCHES:-2}" --seed0 100 \
            --out "$OUT/pilot_chunk" $(arena_args "$NUM_ENVS") ;;
    esac; done
    ;;
  calibrate)
    "$PY" -m replan_gate.analyze calibrate --runs "$OUT/pilot_always" --force_runs "$OUT/pilot_force" \
        --out "$OUT/calib.json" --k "$K"
    ;;
  train)
    # train <tag> <method> <seed0>   e.g.  train qgate_A qgate 5000
    # no arguments = the three project policies, one after another:
    #   P1 qgate_A (d_n, seed 5000)   P2 qgate_B (d_n, seed 6000)   P3 qgate_nodn (no d_n, seed 7000)
    if [ $# -ge 3 ]; then specs=("$1:$2:$3"); else specs=(qgate_A:qgate:5000 qgate_B:qgate:6000 qgate_nodn:qgate_nodn:7000); fi
    for spec in "${specs[@]}"; do
      IFS=: read -r tag m s0 <<< "$spec"
      run --mode train --method "$m" --label "$tag" --conditions nominal,push --batches "${TRAIN_BATCHES:-10}" \
          --seed0 "$s0" --qtable "$OUT/qtable_${tag}.npz" $(calib_arg) --out "$OUT/train_${tag}" $(arena_args "$NUM_ENVS")
    done
    ;;
  eval)
    # baselines (no training needed). Default: chunk always crossfade threshold
    methods=("$@"); [ ${#methods[@]} -eq 0 ] && methods=(chunk always crossfade threshold)
    # EVAL_LABEL / EVAL_EXTRA: optional label (also the output dir) and extra run.py args, e.g.
    #   EVAL_LABEL=keeponly EVAL_EXTRA="--dn_threshold 1e9 --max_age 1000" exp.sh eval threshold
    for m in "${methods[@]}"; do
      lab="${EVAL_LABEL:-$m}"
      run --mode eval --method "$m" --label "$lab" --conditions nominal,push --batches "${EVAL_BATCHES:-4}" --seed0 1000 \
          $(calib_arg) ${EVAL_EXTRA:-} --out "$OUT/eval_${lab}" $(arena_args "$NUM_ENVS")
    done
    ;;
  video)
    # video <method> [tag]: 1 env, push condition, seeds 1000.. (VIDEO_BATCHES episodes back to back),
    # third-person + head-camera mp4s and a per-step trace.csv.   e.g.  video chunk | video keeponly | video qgate qgate_A
    m="${1:-chunk}"; tag="${2:-$m}"; extra=()
    [[ "$m" == qgate* ]] && extra=(--qtable "$OUT/qtable_${tag}.npz")
    [[ "$m" == keeponly ]] && { m=threshold; extra=(--dn_threshold 1e9 --max_age 100000); }
    run --mode eval --method "$m" --label "video_${tag}" "${extra[@]}" --conditions push --batches "${VIDEO_BATCHES:-3}" \
        --seed0 1000 $(calib_arg) --record_video --trace --third_person "${VIEWS:-cam_pick,cam_side}" \
        --out "$OUT/video_${tag}" $(arena_args 1)
    ;;
  viewtest)
    # short run that saves a PNG from each candidate third-person camera (to choose camera angles)
    run --mode eval --method chunk --label viewtest --conditions nominal --batches 1 --max_steps 160 --seed0 1000 \
        $(calib_arg) --third_person cam_pick,cam_side,cam_front,cam_back --snapshot_step 150 \
        --out "$OUT/viewtest" $(arena_args 1)
    ;;
  keeponly)
    # sanity check: the gate that never volunteers a switch (only forced switches at plan end)
    # should behave like the shipped policy
    run --mode eval --method threshold --label keeponly --dn_threshold 1e9 --max_age 100000 --conditions nominal,push \
        --batches "${EVAL_BATCHES:-4}" --seed0 1000 $(calib_arg) --out "$OUT/eval_keeponly" $(arena_args "$NUM_ENVS")
    ;;
  evalq)
    # evalq <tag> <method>   e.g.  evalq qgate_A qgate     (uses $OUT/qtable_<tag>.npz, greedy, no learning)
    if [ $# -ge 2 ]; then specs=("$1:$2"); else specs=(qgate_A:qgate qgate_B:qgate qgate_nodn:qgate_nodn); fi
    for spec in "${specs[@]}"; do
      IFS=: read -r tag m <<< "$spec"
      run --mode eval --method "$m" --label "$tag" --qtable "$OUT/qtable_${tag}.npz" --conditions nominal,push \
          --batches "${EVAL_BATCHES:-4}" --seed0 1000 $(calib_arg) --out "$OUT/eval_${tag}" $(arena_args "$NUM_ENVS")
    done
    ;;
  lasting|lastsmoke)
    # Test 1, lasting disturbance: at step 25 (0.5 s, hands still ~0.35 m away) the box is teleported 4 cm
    # sideways (+/-y, paired across methods) and its velocity zeroed, so it stays displaced until the hands
    # touch it. Nominal runs fire the same time trigger without moving the box (phase-matched virtual onset).
    #   lasting <chunk|keeponly|always|threshold> [tag]      -> $OUT/eval_lasting_<tag>, label lasting_<tag>
    if [ "$cmd" = lastsmoke ]; then m=keeponly; tag=smoke; xtra=(--batches 1 --max_steps 160 --trace)
    else m="${1:-chunk}"; tag="${2:-$m}"; xtra=(--batches "${EVAL_BATCHES:-4}"); fi
    gate=(--method "$m")
    [[ "$m" == keeponly ]] && gate=(--method threshold --dn_threshold 1e9 --max_age 100000)
    run --mode eval "${gate[@]}" --label "lasting_${tag}" --conditions nominal,push "${xtra[@]}" --seed0 1000 \
        $(calib_arg) --push_mode teleport --teleport_dist 0.04 --trigger time --push_time_step 25 \
        --out "$OUT/eval_lasting_${tag}" $(arena_args "$NUM_ENVS")
    ;;
  lastprox)
    # Test 1 variant: the same 4 cm teleport, but triggered when a wrist first comes within 0.40 m of the
    # (untouched) box, about 0.4-0.5 s before first contact, instead of at a fixed time.
    #   lastprox <chunk|keeponly|dntrig:THR> [tag]        -> $OUT/eval_lastprox_<tag>, label lastprox_<tag>
    m="${1:-keeponly}"; tag="${2:-$m}"
    gate=(--method "$m")
    [[ "$m" == keeponly ]] && gate=(--method threshold --dn_threshold 1e9 --max_age 100000)
    [[ "$m" == dntrig:* ]] && gate=(--method threshold --dn_threshold "${m#dntrig:}" --max_age 100000)
    run --mode eval "${gate[@]}" --label "lastprox_${tag}" --conditions nominal,push --batches "${EVAL_BATCHES:-4}" \
        --seed0 1000 $(calib_arg) --push_mode teleport --teleport_dist 0.04 --trigger proximity --trigger_dist 0.40 \
        --out "$OUT/eval_lastprox_${tag}" $(arena_args "$NUM_ENVS")
    ;;
  dntrig)
    # Test 2, pure d_n trigger: keep-only, plus a mid-plan switch only when d_n > <thr> (plan age never
    # triggers: --max_age 100000; forced switches at plan end still happen, as in keep-only).
    #   dntrig <thr> <tag>           original push (proximity 0.34 m, 1.0 m/s, from calib) -> $OUT/eval_dntrig_<tag>
    #   dntrig <thr> <tag> lasting   lasting teleport disturbance               -> $OUT/eval_lasting_dntrig_<tag>
    thr="$1"; tag="$2"; variant="${3:-push}"
    dist=(); pre=""
    if [ "$variant" = lasting ]; then
      dist=(--push_mode teleport --teleport_dist 0.04 --trigger time --push_time_step 25); pre="lasting_"
    fi
    run --mode eval --method threshold --dn_threshold "$thr" --max_age 100000 --label "${pre}dntrig_${tag}" \
        --conditions nominal,push --batches "${EVAL_BATCHES:-4}" --seed0 1000 $(calib_arg) "${dist[@]}" \
        --out "$OUT/eval_${pre}dntrig_${tag}" $(arena_args "$NUM_ENVS")
    ;;
  shove|shovesmoke)
    # Force shove: a closed-loop force at the box's base moves it <dist> m toward -y starting at step 25 and lets go
    # there; nominal runs fire the same trigger without force.
    #   shove <dist> <gate> <tag>   -> $OUT/eval_<tag>, label <tag>
    #   shovesmoke <dist>           -> $OUT/eval_shovesmoke (keep-only, 1 batch, 160 steps, trace)
    dist="$1"
    if [ "$cmd" = shovesmoke ]; then g=keeponly; tag=shovesmoke; xtra=(--batches 1 --max_steps 160 --trace)
    else g="$2"; tag="$3"; xtra=(--batches "${EVAL_BATCHES:-4}"); fi
    if [[ "$g" == qgate* ]] && [ ! -f "$OUT/qtable_${g#*:}.npz" ]; then echo "missing $OUT/qtable_${g#*:}.npz"; exit 1; fi
    run --mode eval $(gate_args "$g") --label "$tag" --conditions nominal,push "${xtra[@]}" --seed0 1000 \
        $(calib_arg) $(shove_args "$dist") --out "$OUT/eval_${tag}" $(arena_args "$NUM_ENVS")
    ;;
  trainshove)
    # trainshove <dist> <tag> <method> <seed0>: Q-gate training (nominal + shove batches interleaved) under the
    # force shove; same schedule as `train` otherwise.   -> $OUT/train_<tag>, $OUT/qtable_<tag>.npz
    dist="$1"; tag="$2"; m="$3"; s0="$4"
    run --mode train --method "$m" --label "$tag" --conditions nominal,push --batches "${TRAIN_BATCHES:-10}" \
        --seed0 "$s0" --qtable "$OUT/qtable_${tag}.npz" $(calib_arg) $(shove_args "$dist") \
        --out "$OUT/train_${tag}" $(arena_args "$NUM_ENVS")
    ;;
  report)
    "$PY" -m replan_gate.analyze report --runs "$OUT"/eval_* $(calib_arg) --out "$OUT/report" --baseline always
    ;;
  *)
    sed -n 2,21p "$0"; exit 1 ;;
esac
