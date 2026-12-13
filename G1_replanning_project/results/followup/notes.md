## In plain words

**What we tested.** The professor's second point says the scheduler needs a signal that can "see" the scene, and suggests d_n: how much a fresh GR00T plan differs from the plan the robot is executing. Our first test found that d_n could not tell a pushed box from an unpushed one (AUC ≈ 0.5). That test had two weaknesses:
- the push was mostly short-lived, because the approaching hand pushed the box back;
- the threshold rule M4 also switched on plan age, so "switch only when d_n is high" was never tested on its own.

These follow-ups fix both.

1. **The new disturbance really lasts.** 0.5 s into the episode, while the hands are still about 0.45 m away, the box is moved ("teleported") 4 cm sideways. It stayed exactly 4.0 cm off in all 100 teleported episodes until the hands first touched it, 1.5–1.9 s later (median).
2. **It is a real problem for the robot.** The three controllers that normally work deliver the box less often after the teleport: shipped M1 goes from 19/20 to 15/20, keep-only K from 17/20 to 12/20, and T99 from 19/20 to 13/20. T90 and M2 fail almost always either way. The extra failures are mostly drops and boxes never placed.
3. **d_n still does not notice it.** Until the hands touch the box, fresh plans differ from the executing plan no more than they do in undisturbed episodes at the same moment.
   - Pooled AUC over the 0.5 s after the teleport: **0.51 (95% CI 0.47–0.56)**. 0.5 means chance.
   - It stays near 0.5 up to 1.5 s, the same as in a "placebo" window *before* the teleport.
   - d_n becomes somewhat larger only after the hands have reached the moved box (AUC 0.63 at 2–3 s). That is too late to warn the robot before contact, and part of it may simply reflect the episodes diverging after contact.
   - **Variant:** the same 4 cm move done later, when a wrist first comes within 0.40 m of the box (0.4–0.7 s before contact). The picture is the same: AUC 0.54 [0.47, 0.61] in the 0.5 s after the move, rising only after contact (0.65 at 1.0–1.5 s). In this variant M1, K and T99 deliver equally often (15–17/20).
   - **So the earlier null result was not only because the push was short-lived.**
4. **"Switch only when d_n is unusually high" does not help** (thresholds from keep-only's own nominal d_n):
   - **T99 (p99):** the trigger fires less than once per episode and never in the 0.5 s after a disturbance (0/20 episodes in both tests). It behaves like keep-only, and its success is not significantly different (lasting teleport: +0.05 [−0.20, +0.30] vs K; original push: −0.20 [−0.45, 0.00]).
   - **T90 (p90):** the trigger fires 20–30 times per episode, at moments unrelated to the disturbance. It fails like every other mid-plan switcher (0–20% success).
5. **A caveat on noise.** On the same test seeds and identical nominal settings, keep-only delivered 20/20 in the original run, 17/20 here and 16/20 in the proximity-variant run. GR00T samples its plans randomly, so differences of about 0.15 between separate runs are within noise. Under the lasting teleport, K and M1 are level: 12/20 vs 15/20, paired difference −0.15 [−0.40, +0.10].

**What this means for the professor's second point.** He is right that the old scheduler's inputs cannot see a pre-contact disturbance, and that a scene signal is needed. But plan disagreement d_n, as implemented here, does not carry that information for this GR00T checkpoint. While the hands are still approaching, a 4 cm box shift does not change GR00T's next ~0.3 s of planned actions measurably more than its normal plan-to-plan sampling noise does. A scene signal for this task probably has to be more direct. Two options to try:
- compare plans over a longer horizon, or compare their predicted hand targets;
- use the box position seen by the camera.
