# Reinforcement Learning for a 1-DOF Balance Robot

This project investigates reinforcement learning for balancing an intentionally unstable robot in MuJoCo. The current experiment uses a **cylindrical ground-contact element** and **one actuated roll joint**. The aim is to learn dynamic balance by reducing both the gravitational moment about an estimated contact point and the system's angular momentum.

> **Latest comparison:** The H=2 run `balance_ppo_128x128_cp_cv_rp_cps0p051_tvw0p115_tvs0p1_tvfadecom0p05_tvcomfs0p1_ah2_1` screened 100 checkpoints on seeds 196–199; the top 40 were evaluated on seeds 200–289. Its top candidate, at 41,334,784 training steps, scored **2,000.0 mean steps**, **90/90 episodes over 1,600 steps**, **90/90 completed**, and mean reward **1,954.14**. This is a survival-ranking result among the 40 final-evaluation candidates, not a measurement of vibration reduction. The evaluation is deterministic simulation, not evidence of physical-robot performance.

## Robot and Simulation

The MuJoCo model is defined in `balance.xml` and includes:

- A cylindrical ground-contact element (`ball`) with a free joint, allowing translation and rotation in the simulated world
- A rigid supporting structure (`foot`)
- One actuated hinge joint (`roll`) about the X axis
- An upper structure (`upper_body`) with an intentionally asymmetric mass distribution

**1-DOF refers to the number of controlled joints, not the number of physical degrees of freedom.** Because the contact body has a free joint, the robot can still translate, rotate, or lose contact with the ground.

The physics timestep is **0.002 s (2 ms)**. The environment advances **five physics steps per policy action**, giving a **0.010 s (10 ms) control interval**. An episode is truncated at **2,000 policy steps (20 seconds)** unless it terminates earlier.

Observations use a default **0.020 s (20 ms)** delay. The policy receives the state from two control steps earlier. `--observation-delay SECONDS` changes the delay for training, evaluation, checkpoint ranking, and viewer runs. Values must be nonnegative multiples of the 0.010 s control interval. Use `--observation-delay 0` for zero delay.

## Reinforcement Learning

The environment is implemented with Gymnasium and MuJoCo. The policy is trained with **Proximal Policy Optimization (PPO)** from Stable-Baselines3.

### Observation Space

The policy receives a **5-dimensional** observation vector by default:

| Quantity | Dimensions | Description |
| --- | ---: | --- |
| COM Y offset | 1 | Combined robot center of mass minus estimated contact point, along world Y |
| COM Y offset velocity | 1 | Finite-difference rate of change of that offset |
| Roll joint angle | 1 | Relative angle of the actuated roll joint, in radians |
| Action history (H=2) | 2 | Last two applied normalized actions (enabled by default) |
| **Total with default settings** | **5** | |

The three sensor-observation fields are configurable with `--observation`; the default is `cp cv rp`. Global robot displacement and the base's absolute orientation are not available observation fields. The selectable fields are listed in the usage section below. By default, the observation appends the last two applied normalized actions (H=2). Use `--no-action-history` for the three sensor-observation fields alone.

### Action Space

The policy outputs **one normalized action** in `[-1, 1]`. The environment converts it to a roll-joint **position target**:

```text
roll_target = action[0] * radians(80)
```

The actuator is position-controlled. The MuJoCo model should have compatible joint limits and actuator control limits; consult `balance.xml` for the exact actuator gains and torque limits.

### Reward Function

The reward combines a measure of static gravitational balance with a measure of dynamic motion.

Let `c` be the combined center of mass, `p` the estimated contact point, `m` the combined mass, and `g` the gravity vector. The gravity-induced moment is:

```text
tau = (c - p) × (m * g)
```

Only the **X component**, corresponding to the controlled roll direction, is evaluated:

```text
R_torque = 1 / (1 + abs(tau_x) / 0.01)
```

The total angular momentum `H` about the estimated contact point includes both each body's rotational angular momentum and its orbital contribution. Again, only the X component is evaluated:

```text
R_momentum = 1 / (1 + (abs(H_x) / 0.001)^2)
```

The change in the absolute COM Y offset adds a reward for movement toward the
contact point and a penalty for movement away from it. The first control step
uses the reset offset as its reference. The current COM progress weight is 100,
and its normalization scale defaults to 0.051 m. The scale can be set with
`--com-progress-scale`. The combined per-step reward is:

```text
R_com_progress = R_torque^2 * 100 * clip((abs(cp_prev) - abs(cp_now)) / com_progress_scale, -1, 1)
R = max(0, R_torque * R_momentum + R_com_progress - R_tip_velocity)
```

The reward also subtracts a penalty for horizontal speed of the top endpoint
of `upper_geom`. The penalty fades quadratically as the absolute COM offset
from the estimated contact point grows toward the 0.05 m termination threshold:

```text
com_fade = max(0, 1 - abs(com_offset) / 0.05)^2
penalty_factor = 1 - tip_velocity_com_fade_strength * (1 - com_fade)
R_tip_velocity = tip_velocity_weight * penalty_factor * (horizontal_tip_speed / tip_velocity_scale)^2
```

The default weight is `0.115` and the default speed scale is `0.1 m/s`. Set
`--tip-velocity-weight` and `--tip-velocity-scale` during training to tune the
penalty. Both values are stored with the policy, and evaluation restores them.
The default fade strength is `0.1`. Set `--tip-velocity-com-fade-strength`
between 0 and 1 to
control the fade. At strength `1`, the penalty factor is 1 at zero COM offset,
0.25 at 0.025 m, and 0 at 0.05 m. Evaluation CSVs include the factor and
resulting penalty. New training run names encode the fade strength so they do
not resume models trained with a different penalty rule. The reward is floored
at zero after subtracting the penalty.

The contact point is currently **approximated** as a point one cylinder radius (0.02 m) below the `ball` body origin. This is not a measured MuJoCo contact location; it may become inaccurate when the cylinder tilts, moves, or leaves the ground.

> Minimizing gravitational moment and angular momentum does not guarantee dynamic stability. Contact dynamics, actuator saturation, partial observability, and recovery from perturbations still matter.

### Episode Termination

The current environment terminates an episode when **any** of the following conditions is met:

| Condition | Threshold |
| --- | --- |
| Absolute COM Y offset from the estimated contact point | Greater than **0.05 m** (5 cm) |
| Supporting structure (`foot`) tilt from world vertical | Greater than **80°** |
| Height of the top endpoint of `upper_geom` above the world ground plane | **0.05 m** (5 cm) or lower |
| Horizontal displacement of the `ball` body origin from its position at reset | Greater than **0.03 m** (3 cm), measured in world XY |

The horizontal movement condition compares the ball body's current world XY position with its position at reset.

The height condition uses the **body origin**, not necessarily the upper mass's center or its lowest surface. The movement condition terminates an episode; it does not physically constrain the robot to remain stationary.

An episode is **truncated** when it reaches **2,000 policy steps**.

## Requirements

- Python 3 and a virtual environment
- MuJoCo (`mujoco`)
- Gymnasium (`gymnasium`)
- Stable-Baselines3 (`stable-baselines3`)
- NumPy (`numpy`)
- pandas and Matplotlib (evaluation and plotting)

Example setup on Linux:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install mujoco gymnasium stable-baselines3 numpy pandas matplotlib tensorboard
```

The interactive MuJoCo viewer requires a working graphics/OpenGL environment.

## Usage

Run commands from the project directory so `balance.xml` can be found.

### Check the environment

```bash
python test_env.py
```

### Train the PPO agent

Train for an additional one million policy steps (the default):

```bash
python train.py
```

Or specify the additional training steps:

```bash
python train.py 500000
```

`train.py` resumes the matching model if it exists or creates a new PPO model. The defaults are a 128×128 network, `cp cv rp` state fields with H=2 action history, COM progress scale `0.051`, tip-velocity weight `0.115`, speed scale `0.1 m/s`, and COM fade strength `0.1`. The model is saved as `balance_ppo_128x128_cp_cv_rp_cps0p051_tvw0p115_tvs0p1_tvfadecom0p05_tvcomfs0p1_ah2.zip`; checkpoint and log folders use the same name as their prefix. Resuming preserves the cumulative training-step counter. PPO's rollout size may cause the actual number of steps to exceed the requested increment slightly.

This command reproduces the default training configuration for a 50-million-step run:

```bash
python train.py 50000000 --seed 42
```

Supply `--net-arch WIDTH ...` to override the default 128 128 widths. Use `--no-action-history` to disable H=2; that creates a model name without the `_ah2` suffix.

**Do not reuse an old policy without considering environment changes.** Changing the action scale from ±45° to ±80°, or changing the termination conditions, changes the learning problem even if observation and action dimensions remain the same. Keep earlier model files for comparison when starting a fresh experiment.

When evaluating an older model such as one named with `tvw0p1`, pass its model path explicitly; evaluation restores its saved settings when available. When resuming training from it, pass `--resume-from` and explicitly match its tip-velocity weight, scale, fade strength, observation delay, and action-history setting. For example, use `--tip-velocity-weight 0.1`; use the default H=2 setting for an `_ah2` model or `--no-action-history` for a model without action history. Do not let the new `0.115` default silently change an older model's reward.

Use `--initial-roll-range RAD` to sample the initial roll angle uniformly
from `-RAD` to `+RAD` on each training reset. The training default is
`0.034906585` radians (about `2°`).
Use `0` to fix the initial roll angle at zero. With two values, such as
`--initial-roll-range 0.08 0.15`, the magnitude is uniform between the two
bounds and the sign is chosen with equal probability on each reset. Equal
bounds set a fixed magnitude with a random sign.

Use `--initial-yaw-range RAD` to sample the ball free-joint yaw uniformly from
`-RAD` to `+RAD`. The default is `0`, which fixes initial yaw at zero. Training saves both initial angle ranges
in the model. `evaluate.py` and `evaluate_viewer.py` use those saved ranges by
default, and accept matching options to override them for a run.

Use `--ent-coef COEF` to set the PPO entropy coefficient. New models default
to `0`. Resuming uses the saved coefficient unless this option is supplied.
The coefficient stays fixed during a training invocation; changing it on resume
overrides the saved value for the continued run. It controls policy entropy
pressure and does not directly set the policy's action standard deviation.

Use `--com-progress-scale METERS` to set the COM distance change that saturates
the progress reward. It must be positive and finite; the default is `0.051` m.
The scale is encoded in model, log, and checkpoint names. The default `0.051`
uses the `cps0p051` suffix; `--com-progress-scale 0.025` uses `cps0p025`.
Different scale values therefore use separate model files and can be trained
at the same time. Evaluation and checkpoint ranking restore the saved scale.

```bash
python train.py 5000000 --net-arch 128 128 --observation cp cv rp --com-progress-scale 0.025 --seed 42
```

After each PPO policy update, training evaluates the updated policy
deterministically on four fixed seeds (196–199 by default). Checkpoints are
ranked by mean episode length, number of completed episodes, and mean reward;
only the top 100 are retained for each run. Set `--top-checkpoints` to change
the limit, or `--checkpoint-eval-episodes` and `--checkpoint-eval-seed` to
change the evaluation seed range. This lightweight selection is for retaining
candidates; use `rank_checkpoints.py` for the larger final comparison.

`--resume-from MODEL.zip` branches from the specified PPO model or checkpoint
and preserves its cumulative timestep count. Observation fields, action
history, COM scale, delay, and stored tip-velocity penalty settings must match;
training stops with a setting mismatch instead of silently changing the reward.
The branch writes selected
checkpoints and TensorBoard events to a branch-specific run folder, and saves
its final model to a separate branch-named ZIP in the project directory. It
leaves the normal model ZIP unchanged. Pass matching `--observation`,
`--com-progress-scale`, and training environment settings for the source
checkpoint.

For example, branch from a selected checkpoint and continue training:

```bash
python train.py 200000 --resume-from /path/to/checkpoint.zip --net-arch 128 128 --observation cp cv rp --com-progress-scale 0.025 --initial-roll-range 0.05 0.08 --seed 42
```

### Choose the hidden layers

`--net-arch WIDTH [WIDTH ...]` takes one positive width per hidden layer,
in order from input to output. The policy and value networks use the same widths.
The default is `128 128`; supplying the option overrides it. The default model
stem with standard observations is
`balance_ppo_128x128_cp_cv_rp_cps0p051_tvw0p115_tvs0p1_tvfadecom0p05_tvcomfs0p1_ah2`.

```bash
python train.py 26706080 --net-arch 128 128 128 --seed 42
```

This trains a 128×128×128 policy and value network. With the other defaults,
the final model is
`balance_ppo_128x128x128_cp_cv_rp_cps0p051_tvw0p115_tvs0p1_tvfadecom0p05_tvcomfs0p1_ah2.zip`;
checkpoint and TensorBoard names use the same prefix.

To train the tapered 129×86×62 architecture with the same 34,307 parameters
as 128×128:

```bash
python train.py 26706080 --net-arch 129 86 62 --seed 42
```

With the other defaults, model, checkpoint, and TensorBoard names use the
prefix `balance_ppo_129x86x62_cp_cv_rp_cps0p051_tvw0p115_tvs0p1_tvfadecom0p05_tvcomfs0p1_ah2`.

### Choose the observations

Use `--observation FIELD [FIELD ...]` to select the policy inputs in order.
The default is `cp cv rp`. Available fields are COM Y offset (`cp`), its
velocity (`cv`) and acceleration (`ca`), and roll joint angle (`rp`),
angular velocity (`rv`) and angular acceleration (`ra`).

```bash
python train.py 1000000 --net-arch 91 91 91 --observation cp ca rp --seed 42
python evaluate.py balance_ppo_91x91x91_cp_ca_rp_cps0p05.zip
python evaluate.py --zero cp ca rp
```

Model evaluation uses the saved observation order. Use `--zero` followed
by observation fields to evaluate with zero actions and no model.

The current `train.py` writes its top-ranked update snapshots under
`checkpoints/<TensorBoard run name>/`. Each run retains at most 100 selected
snapshots by default. Its `training.jsonl` records each invocation's starting
step, entropy coefficient, COM progress scale, retention and evaluation
settings, source model when branching, and initial roll and yaw bounds. The final
model ZIP is saved separately from these snapshots.

### Evaluate a trained model

```bash
python evaluate.py
```

Evaluate 100 episodes:

```bash
python evaluate.py --episodes 100
```

Or explicitly name the model:

```bash
python evaluate.py balance_ppo_cp_cv_rp_cps0p05.zip --episodes 100
```

Evaluation uses deterministic policy actions and saves per-step results to
`evaluation_<model name>.csv` unless overridden with `--csv`. Every CSV
includes COM Y offset and roll angle, along with their velocities and
accelerations. Use `--seed 200 --episodes 90` to match the default final
evaluation seeds in the checkpoint ranking. Summary statistics include average,
maximum, and minimum survival duration and the number of completed episodes.
Evaluation also writes a sibling `*_summary.csv` with per-episode tail-window
ball-roll standard deviation, joint-roll standard deviation, upper-tip speed
RMS, and action saturation ratio. Set `--summary-window-steps` to change the
default 1,000-step window.
Add `--stochastic` to sample actions from the trained policy. With `--seed`,
the initial state and action samples can be reproduced. The default CSV for
this mode is `evaluation_<model name>_stochastic.csv`.

### Rank saved checkpoints

`rank_checkpoints.py` compares PPO checkpoints in `checkpoints/` using
deterministic actions and shared evaluation seeds. To compare checkpoints for
the 91×91×91 architecture:

```bash
python rank_checkpoints.py --pattern 'balance_ppo_91x91x91_*_cps0p05_*_steps.zip'
```

To compare two specific TensorBoard runs:

```bash
python rank_checkpoints.py --run RUN_NAME_1 RUN_NAME_2
```

Replace `RUN_NAME_1` and `RUN_NAME_2` with directories under `checkpoints/`.

Without `--run`, patterns search the checkpoint directory recursively. With
`--run`, only the named `checkpoints/<run>/` directories are searched. Patterns
can contain path components, so historical fixed-observation checkpoints can
be selected without listing each run:

```bash
python rank_checkpoints.py --pattern '*_cp_cv_rp_1/*_steps.zip'
```

By default, when more than 40 checkpoints match, the script screens them on
four seeds and reevaluates the top 40 on seeds 200–289. It ranks models by mean
episode length and reports the number of episodes that reached 2,000 steps.
Use `--shortlist 0` to evaluate every matching checkpoint on the final seeds.

#### H=2 velocity-penalty comparison

Historical comparison, before the COM-linked fade run below: 200 H=2 checkpoints trained with velocity-penalty weights 0
and 0.1 screened on seeds 196–199 and evaluated the top 40 on seeds 200–289.
All 10 displayed candidates used weight 0.1. The best displayed checkpoint
averaged 1,615.5 steps, reached more than 1,600 steps in 70/90 episodes, and
completed 70/90 episodes. This suggests the penalty may help survival in this
comparison. Checkpoint ranking does not measure upper-tip vibration, and mean
reward is not directly comparable across the two reward definitions. These
runs used the constant-weight penalty with fade strength 0; they do not
evaluate positive fade strengths.

#### Latest H=2 COM-faded velocity-penalty result

The run `balance_ppo_128x128_cp_cv_rp_cps0p051_tvw0p115_tvs0p1_tvfadecom0p05_tvcomfs0p1_ah2_1` has COM progress scale 0.051 m, tip-velocity penalty weight 0.115, speed scale 0.1 m/s, COM-linked fade distance 0.05 m and fade strength 0.1. It screened 100 checkpoints on seeds 196–199 and evaluated the top 40 on seeds 200–289. Rank 1 was `checkpoints/balance_ppo_128x128_cp_cv_rp_cps0p051_tvw0p115_tvs0p1_tvfadecom0p05_tvcomfs0p1_ah2_1/balance_ppo_128x128_cp_cv_rp_cps0p051_tvw0p115_tvs0p1_tvfadecom0p05_tvcomfs0p1_ah2_41334784_steps.zip`: **2,000.0 mean steps**, **90/90 over 1,600 steps**, **90/90 completed**, and **1,954.14 mean reward**. This is a survival ranking among the 40 final-evaluation candidates, not a vibration measurement or evidence of physical-robot performance.

### View the robot in MuJoCo

```bash
python evaluate_viewer.py
```

Use `--stochastic --seed 200` to watch the sampled policy actions from the
same seed as the first episode of a matching numerical evaluation.
Set the viewer's initial roll range in radians with the same one-bound or
two-bound syntax as training. New training runs default to ±0.034906585 rad roll
and 0 rad yaw. A model's saved initial ranges remain the viewer default
when that model contains them; pass these options to override them:

```bash
python evaluate_viewer.py model.zip --initial-roll-range 0.034906585 --initial-yaw-range 0 --seed 42
```

The viewer restores the model's observation order and displays the trained policy controlling the robot. Inspect whether the cylinder actually contacts the ground and whether the robot translates or tips over; the free joint does not enforce continuous ground contact.
After each episode ends, the viewer waits three seconds, then resets the environment and starts another episode. Close the MuJoCo window to stop the loop. When `--seed` is set, each episode uses the next seed in sequence.

### Generate evaluation plots

```bash
python plot_evaluation.py
```

Plot a particular episode:

```bash
python plot_evaluation.py --csv evaluation_balance_ppo_91x91x91_cp_ca_rp.csv --episode 3
```

The plotting script uses the 1-DOF CSV columns. It plots available measurements
such as roll target versus actual angle, COM Y offset and its derivatives,
roll actuator torque, gravity torque, angular momentum, and reward components.

## Project Structure

```text
.
├── balance.xml             # MuJoCo 1-DOF robot model
├── balance_env.py          # Gymnasium environment, reward, termination
├── train.py                # PPO training and continuation
├── evaluate.py             # Numerical evaluation and CSV export
├── rank_checkpoints.py     # Checkpoint ranking on shared evaluation seeds
├── evaluate_viewer.py      # Interactive MuJoCo visualization
├── plot_evaluation.py      # Evaluation plots
├── test_env.py             # Basic environment test
├── experiments/
│   └── recovery_mass_search/
│       ├── baseline.xml     # 1-DOF baseline for mass-distribution trials
│       ├── README.md        # Search method and current findings
│       └── scripts/         # Search, validation, confirmation, and viewer tools
├── balance_ppo_*_cps*.zip  # Saved policies, when available
├── evaluation.csv          # Generated evaluation data
├── checkpoints/            # Top-ranked PPO update snapshots
└── logs/                   # TensorBoard logs, when generated
```

Generated models, CSV files, logs, and plots are created as needed and may not exist in a fresh checkout.
Mass-search outputs under `experiments/recovery_mass_search/work*/` are generated artifacts and are excluded from version control.

## Current Limitations and Future Work

- The available observation fields can be combined in different orders, but each checkpoint stores its observation order and evaluation restores it automatically. Policies trained with different observation sets are separate experiments and should be compared using matching evaluation conditions.
- The contact point is an approximation and can become inaccurate as the cylinder tilts, moves, or loses contact.
- Validate the simulation's actuator response, control interval, and sensor assumptions before deploying to hardware.

## Notes

This repository is intended for experimentation and learning. The model, reward, observations, termination criteria, and training scripts may change between experiments. Interpret results using the exact versions of the environment and checkpoint that produced them.
