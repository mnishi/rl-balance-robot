# Reinforcement Learning for a 2-DOF Balance Robot

This project studies dynamic balance control in MuJoCo using PPO. The robot has a spherical ground-contact element and two actuated joints: pitch and roll. The free joint at the sphere allows the robot to translate and rotate in the simulation.

## Robot and simulation

`balance.xml` defines the 2-DOF robot. Pitch rotates about world/local Y and roll about X; each actuator controls a joint position target. The environment uses a 2-component normalized action: pitch first, roll second. Each component is scaled to a target within ±80°.

The physics timestep is 0.002 s. Each policy action advances five physics steps, for a 0.010 s control interval. Episodes end when the COM offset exceeds 0.05 m, the supporting structure tilts beyond 80°, the upper-body origin falls to 0.05 m or lower, or the sphere moves more than 0.03 m horizontally from its reset position. Episodes are truncated after 2,000 policy steps.

## Observations

The default observation has six scalar values, in this order: COM X/Y offset (`cp`), COM X/Y offset velocity (`cv`), pitch angle (`pp`), and roll angle (`rp`). The grouped `cp`, `cv`, and `ca` fields each contribute two values (X then Y). Pitch and roll position, velocity, and acceleration fields contribute one value each.

Selectable fields are `cp`, `cv`, `ca`, `pp`, `pv`, `pa`, `rp`, `rv`, and `ra`. For example, `--observation cp cv pp rp` is the default six-dimensional input. The order on the command line determines the policy input order.

## Reward

The reward combines gravitational balance, angular momentum, and change in horizontal COM distance from the estimated sphere contact point. Torque and angular momentum use both controlled horizontal axes:

```text
tau = (COM - contact_point) × (total_mass * gravity)
R_torque = 1 / (1 + norm(tau_xy) / 0.01)
R_momentum = 1 / (1 + (norm(H_xy) / 0.001)^2)
R_com_progress = R_torque^2 * 100 * clip((distance_prev - distance_now) / scale, -1, 1)
R = max(0, R_torque * R_momentum + R_com_progress)
```

The contact point is approximated as the sphere center minus its 0.02 m radius. The sphere's world-frame yaw angular velocity is logged for analysis but does not affect the reward. The COM progress scale defaults to 0.05 m and can be changed with `--com-progress-scale`.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install mujoco gymnasium stable-baselines3 numpy pandas matplotlib tensorboard
```

Run commands from the project directory.

## Training

```bash
python train.py 5000000 --net-arch 128 128 --observation cp cv pp rp --initial-roll-range 0.05 0.08 --initial-pitch-range 0.05 0.08 --com-progress-scale 0.05 --seed 42
```

The timestep argument is the additional number of policy steps. `--net-arch` takes one or more positive hidden-layer widths. Both `--initial-roll-range` and `--initial-pitch-range` accept either a maximum absolute angle or minimum and maximum magnitudes in radians; the sign is randomized. Each defaults to ±0.08 rad in evaluation, while training defaults to ±0.01 rad for roll and ±0.08 rad for pitch. Use `--ent-coef` to set the PPO entropy coefficient.

Training resumes a matching model if present; otherwise it creates a model. If only the legacy `balance_ppo.zip` is present with the default observation, training can resume from it. PPO rollout boundaries can make the actual added step count slightly larger than requested.

After each PPO update, the updated policy is evaluated deterministically on four fixed seeds, 196–199 by default. The script keeps the top 100 evaluated checkpoints per run. Use `--top-checkpoints`, `--checkpoint-eval-episodes`, and `--checkpoint-eval-seed` to change retention and screening settings. `--resume-from PATH` starts a branch from a specific model or checkpoint and saves it under a separate run name.

## Evaluation

Evaluate a model on ten episodes and save per-step results to a CSV:

```bash
python evaluate.py balance_ppo.zip --episodes 10 --seed 200
```

For zero-action evaluation, specify the observation fields instead of a model:

```bash
python evaluate.py --zero cp cv pp rp --episodes 10 --seed 200
```

Add `--stochastic` to sample policy actions. `rank_checkpoints.py` searches saved checkpoints and screens large collections before final evaluation. For example:

```bash
python rank_checkpoints.py --pattern '*_steps.zip' --shortlist 40
```

View the policy in the interactive MuJoCo viewer:

```bash
python evaluate_viewer.py balance_ppo.zip --seed 42
```

The viewer repeats episodes with a three-second pause between them and stops when its window is closed. `--stochastic` samples actions; `--initial-roll-range` and `--initial-pitch-range` set the reset ranges for both joints. Each accepts `MAX` or `MIN MAX` in radians. The interactive viewer requires a working graphics/OpenGL environment.

Generate plots from an evaluation CSV:

```bash
python plot_evaluation.py --csv evaluation_balance_ppo.csv --episode 1
```

## Files

- `balance.xml`: the MuJoCo 2-DOF robot model
- `balance_env.py`: Gymnasium environment, reward, and termination conditions
- `train.py`: PPO training, run naming, and top-checkpoint retention
- `evaluate.py`: deterministic or stochastic numerical evaluation and CSV output
- `evaluate_viewer.py`: interactive policy visualization
- `rank_checkpoints.py`: checkpoint screening and ranking
- `plot_evaluation.py`: plots from evaluation CSV files

Results are simulation results. Physical hardware validation has not been performed.
