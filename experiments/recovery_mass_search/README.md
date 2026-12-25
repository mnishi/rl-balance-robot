# 1-DOF recovery and mass search

These scripts screen mass distributions for recovery from an initial tilt of the free-joint `ball` about the roll axis. The model and every controller trial use the project's 1-DOF layout. This experiment is separate from the PPO policy evaluation.

The roll motor geom is fixed at 21 g. The four adjustable masses are the ball, leg, upper support, and upper weight. Every provided search case keeps each adjustable component at or above 5 g. The controller is an LQR designed from a finite-difference linearization of the MuJoCo model near its settled upright state. Controller inputs use a delayed state history, with a default observation delay of 20 ms.

## Run

Run these commands from the repository root with the project dependencies installed.

```bash
export PYTHONPATH="$PWD"
python experiments/recovery_mass_search/scripts/search.py
python experiments/recovery_mass_search/scripts/refine.py
python experiments/recovery_mass_search/scripts/validate.py
python experiments/recovery_mass_search/scripts/full_circle.py
python experiments/recovery_mass_search/scripts/confirm.py
python experiments/recovery_mass_search/scripts/search_vibration.py
```

All scripts accept `--observation-delay SECONDS`. The default is `0.02`, and values must be nonnegative multiples of the 10 ms control period. For example, use `--observation-delay 0` for zero delay.

The scripts generate XML variants and result files under `experiments/recovery_mass_search/work_kp0p655_kv0p012/` by default. Set `RECOVERY_MASS_SEARCH_OUTPUT` to use another output directory.

`search.py` and `refine.py` compare recovery at positive and negative initial ball tilt angles. `validate.py` runs full 2,000-step trials for leading layouts. `full_circle.py` provides a compact two-sign sweep, and `confirm.py` checks the selected layout over a wider angle range. A trial is counted as recovered when the environment reaches its time limit without termination.

These results indicate simulated recovery under the LQR controller and current environment termination conditions. They do not establish recovery with a trained PPO policy or with physical hardware.

An earlier full-grid `search_vibration.py` run kept the actuator's `kp=0.655` and `kv=0.012` fixed while screening 1,120 mass layouts at 20 ms delay. In that run, 19 layouts passed the 500-step screen, and all 19 completed both 2,000-step trials at ±4°. The baseline layout terminated in both directions after 55 steps on the COM offset condition. The quietest candidate still had 1.25° ball-roll standard deviation and 4.62° joint-angle standard deviation over the final 250 steps. The focused comparison interface and reproduction commands are documented below.

## Delay-augmented LQR diagnostics

The focused comparison now accepts `--delay-mode legacy|augmented|both`, `--observation-delay`, `--tilt-deg`, `--steps`, and `--window-steps`. The selected mass layout `(50, 30, 5, 5)` completes ±0.5°, ±1°, and ±2° in augmented mode with a 20 ms delay. At ±4° it saturates on most steps and terminates on the upper-tip height condition at step 111. Reproduce the four angle pairs and save a separate JSON/CSV per angle with:

```bash
for tilt in 0.5 1 2 4; do
  python experiments/recovery_mass_search/scripts/search_vibration.py \
    --delay-mode augmented --observation-delay 0.02 --tilt-deg "$tilt" \
    --steps 2000 --window-steps 1000 \
    --output "/tmp/augmented_${tilt}deg.json"
done
```

`verify_delay_lqr.py` checks that the d=0 augmented gain, converted back to physical target-angle units, matches the legacy 5-state gain and that ±1° rollouts match. Run it with:

```bash
PYTHONPATH="$PWD/experiments/recovery_mass_search/scripts" \
python experiments/recovery_mass_search/scripts/verify_delay_lqr.py
```

## PPO action history comparison

PPO training can append the latest two applied normalized actions `[u_(k-2), u_(k-1)]` to the observation with `--action-history`. This flag is off by default; H=2 runs use an `_ah2` model suffix and store the setting in model metadata. The sensor observation still uses `--observation-delay` independently. For an initial roll range of ±2° (0.034906585 rad), start a 20 ms H=2 run with:

```bash
python train.py 50000000 --net-arch 128 128 --observation cp cv rp \
  --observation-delay 0.02 --action-history \
  --initial-roll-range 0.034906585 --seed 42 --com-progress-scale 0.051
```

`evaluate.py` writes per-step data to its usual CSV and episode tail-window vibration summaries to a sibling `*_summary.csv`. The default summary window is the final 1,000 steps and includes ball-roll standard deviation, joint-roll standard deviation, upper-tip speed RMS, and the fraction of actions with absolute value above 0.95.

The COM-dependent fade is controlled by `--tip-velocity-com-fade-strength` (default `0.1`). Set it to `0` to keep the configured tip-speed penalty constant across COM offsets; values between 0 and 1 interpolate between no fade and the full quadratic fade. The value is saved with the model and restored for evaluation.

Two H=2 runs with fade strengths 0.1 and 0.2 yielded 200 checkpoints. After screening all checkpoints on seeds 196–199, the top 40 were evaluated on seeds 200–289. The best displayed candidate came from the 0.1 run at 28,958,720 training steps, with 1,963.1 mean steps, 88/90 episodes over 1,600 steps, 88/90 completions, and mean reward 1,737.36. This ranking measures survival rather than vibration and does not establish a general advantage of strength 0.1 over 0.2.

## H=2 PPO velocity-penalty ranking

The two H=2 runs with `cp cv rp` and COM progress scale 0.051 m, using upper-tip velocity penalty weights 0 and 0.1, produced 200 checkpoints in total. The ranking screened all 200 on seeds 196–199 and evaluated the top 40 on seeds 200–289. All 10 displayed finalists came from the 0.1-weight run. Its leading checkpoint (47,235,072 training steps) averaged 1,615.5 steps, exceeded 1,600 steps in 70/90 episodes, completed 70/90 episodes, and had mean reward 1,544.34. This favors the penalty run for survival in this ranking, but the table does not measure tip vibration. Mean rewards are not directly comparable because the reward functions differ. These runs used the prior constant-weight penalty, before the COM-offset fade described in the project README. This candidate also remains below the earlier recorded best of 1,933.8 mean steps and 75/90 completions.

## 20 ms delayed-observation screening

Using the actuator settings from the project `balance.xml` (`kp=0.655`, `kv=0.012`), we screened 1,120 mass layouts with a 20 ms observation delay and the `BalanceEnv` upper-geom tip termination condition. A leading lightweight layout was ball 5 g, leg 20 g, upper support 5 g, upper weight 5 g, with the 21 g motor fixed, for 56 g total. Both positive and negative initial ball roll tilts through 4.0° completed 2,000 steps. Both directions at 4.5° terminated after 75 steps. The project mass layout (40, 10, 5, 20 g, plus the 21 g motor) completed at ±1° but terminated at ±2°.

This was a coarse mass grid and LQR search. It establishes that at least one tested mass layout completed the environment horizon under the 20 ms delay. It does not establish the maximum recoverable angle between 4.0° and 4.5° or performance with a trained policy or hardware.
