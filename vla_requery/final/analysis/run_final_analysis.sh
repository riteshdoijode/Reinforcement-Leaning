#!/bin/bash
# Final analysis order used for the report numbers (was paste_final2.sh). Run in $SCRATCH/rtc_eval with the lerobot venv active.
cd $SCRATCH/rtc_eval && source $SCRATCH/lerobot/.venv/bin/activate
python - <<'PYEOF'
p = "tc_rho.py"; s = open(p).read()
if "FITUSE" not in s:
    s = s.replace('BASE = [n for n in FIT if HS[n] == H][0]\n', 'BASE = [n for n in FIT if HS[n] == H][0]\nFITUSE = [BASE] if "--fit_base" in sys.argv else FIT\n', 1)
    s = s.replace('fit runs={FIT}")', 'fit runs={FITUSE}")', 1)
    s = s.replace('fit = [x for n in FIT for x in R[n]]', 'fit = [x for n in FITUSE for x in R[n]]', 1)
    open(p, "w").write(s)
print("FITUSE lines:", s.count("FITUSE"))
PYEOF
{
for T in d0_td3 d0_td4 d0_td5 d4_td4 d4_td5 d4_td5b d4_td5c d4_td6 spatial_d4_td5 goal_d4_td5 d8_td5 d8_td6; do
  case $T in d0_*) D=0;; d8_*) D=8;; *) D=4;; esac
  echo; echo "######## TC_RHO verify/$T  (d=$D)"; python tc_rho.py verify/$T --d $D --fit_base 2>&1 | tail -25
done
for R in full256_strong/libero_object full256/libero_object; do echo; echo "######## TC_RHO $R"; python tc_rho.py $R --d 4 --fit_base 2>&1 | tail -25; done
for T in d4_td5 d4_td5b d4_td5c; do echo; echo "######## SENSOR verify/$T"; python sensor_eval.py verify/$T --d 4 2>&1 | tail -25; done
} > final_results2.txt 2>&1
echo "== COMPACT SUMMARY (full text in final_results2.txt)"
grep -E "^######## |S_ok = |G_pred = |upper bound|paired \(same|^- oracle_t0:|^- randtrig:" final_results2.txt | grep -v "^- randtrig: no data"
echo; for T in d4_td5 d4_td5b d4_td5c; do echo "## sensor $T"; sed -n "/######## SENSOR verify\/$T\$/,/^######## /p" final_results2.txt | grep "^| [a-z]" ; done
