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
```

All scripts accept `--observation-delay SECONDS`. The default is `0.02`, and values must be nonnegative multiples of the 10 ms control period. For example, use `--observation-delay 0` for zero delay.

The scripts generate XML variants and result files under `experiments/recovery_mass_search/work/`. Set `RECOVERY_MASS_SEARCH_OUTPUT` to use another output directory.

`search.py` and `refine.py` compare recovery at positive and negative initial ball tilt angles. `validate.py` runs full 2,000-step trials for leading layouts. `full_circle.py` provides a compact two-sign sweep, and `confirm.py` checks the selected layout over a wider angle range. A trial is counted as recovered when the environment reaches its time limit without termination.

These results indicate simulated recovery under the LQR controller and current environment termination conditions. They do not establish recovery with a trained PPO policy or with physical hardware.

## 20 ms delayed-observation screening

Using the actuator settings from the project `balance.xml` (`kp=0.655`, `kv=0.012`), we screened 1,120 mass layouts with a 20 ms observation delay and the `BalanceEnv` upper-geom tip termination condition. A leading lightweight layout was ball 5 g, leg 20 g, upper support 5 g, upper weight 5 g, with the 21 g motor fixed, for 56 g total. Both positive and negative initial ball roll tilts through 4.0° completed 2,000 steps. Both directions at 4.5° terminated after 75 steps. The project mass layout (40, 10, 5, 20 g, plus the 21 g motor) completed at ±1° but terminated at ±2°.

This was a coarse mass grid and LQR search. It establishes that at least one tested mass layout completed the environment horizon under the 20 ms delay. It does not establish the maximum recoverable angle between 4.0° and 4.5° or performance with a trained policy or hardware.
