import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from balance_env import BalanceEnv


def calculate_reward_components(env):
    """Calculate roll-axis gravity torque and angular momentum rewards."""

    # Calculate system center of mass
    com_position = env.data.subtree_com[env.ball]
    ball_position = env.data.xpos[env.ball]

    # Approximate the ground contact point for the cylindrical base
    contact_point = ball_position + np.array([0.0, 0.0, -0.02])

    # Calculate gravity torque around the roll axis
    gravity_torque = np.cross(
        com_position - contact_point,
        env.gravity_force
    )

    roll_gravity_torque = abs(float(gravity_torque[0]))

    torque_reward = 1.0 / (
        1.0 + roll_gravity_torque / 0.01
    )

    # Calculate total angular momentum around the roll axis
    angular_momentum = env.get_total_angular_momentum(
        contact_point
    )

    roll_momentum = abs(float(angular_momentum[0]))

    momentum_reward = 1.0 / (
        1.0 + (roll_momentum / 0.001) ** 2
    )

    # Calculate COM tilt angle
    com_vector = com_position - contact_point

    horizontal_distance = np.linalg.norm(
        com_vector[:2]
    )

    com_tilt_deg = float(
        np.degrees(
            np.arctan2(
                horizontal_distance,
                com_vector[2]
            )
        )
    )

    return (
        roll_gravity_torque,
        torque_reward,
        roll_momentum,
        momentum_reward,
        com_tilt_deg
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        nargs="?",
        help="PPO model file (defaults to the standard-observation model)"
    )

    parser.add_argument(
        "--zero",
        nargs="+",
        choices=tuple(BalanceEnv.OBSERVATION_FIELDS),
        help="Run zero-action evaluation with the given observation fields in input order",
    )

    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the trained policy instead of using its mean action",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes"
    )

    parser.add_argument(
        "--seed",
        type=int,
        help="First episode seed for reset and stochastic actions. Subsequent seeds are consecutive.",
    )
    parser.add_argument("--initial-roll-range", nargs="+", type=float, metavar="RAD",
                        help="Override saved roll initialization with MAX or MIN MAX")
    parser.add_argument("--initial-yaw-range", type=float, metavar="RAD",
                        help="Override the saved symmetric yaw initialization range")
    parser.add_argument("--observation-delay", type=float, metavar="SECONDS",
                        help="Override the saved observation delay (default: 0.02)")
    parser.add_argument("--tip-velocity-weight", type=float, metavar="WEIGHT",
                        help="Override the saved upper-tip speed penalty weight")
    parser.add_argument("--tip-velocity-scale", type=float, metavar="M_PER_S",
                        help="Override the saved upper-tip speed penalty scale")
    parser.add_argument("--tip-velocity-com-fade-strength", type=float, metavar="STRENGTH",
                        help="Override the saved COM-dependent fade strength (0 to 1)")
    parser.add_argument("--summary-window-steps", type=int, default=1000,
                        help="Tail window for vibration summaries (default: 1000 steps)")

    parser.add_argument(
        "--csv",
        help="CSV output path (defaults to a name based on the model or zero-action observations)"
    )

    args = parser.parse_args()
    if args.zero is not None and args.model is not None:
        parser.error("--zero cannot be combined with a model file")
    if args.zero is not None and args.stochastic:
        parser.error("--stochastic requires model evaluation")
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.summary_window_steps < 1:
        parser.error("--summary-window-steps must be positive")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.initial_roll_range is not None and len(args.initial_roll_range) not in (1, 2):
        parser.error("--initial-roll-range takes MAX or MIN MAX")

    if args.zero is not None:
        model = None
        observation = args.zero
        print("Evaluation mode: zero action")
    else:
        model_path = args.model or BalanceEnv.default_model_path(BalanceEnv.DEFAULT_OBSERVATION)
        model = PPO.load(model_path)
        observation = getattr(model, "observation_fields", BalanceEnv.DEFAULT_OBSERVATION)
        com_progress_scale = getattr(
            model, "com_progress_scale", BalanceEnv.DEFAULT_COM_PROGRESS_SCALE
        )
        saved_roll_range = getattr(
            model, "initial_roll_range",
            (0.0, BalanceEnv.DEFAULT_INITIAL_ROLL_RANGE),
        )
        saved_yaw_range = getattr(
            model, "initial_yaw_range", BalanceEnv.DEFAULT_INITIAL_YAW_RANGE
        )
        saved_delay = getattr(model, "observation_delay", BalanceEnv.DEFAULT_OBSERVATION_DELAY)
        saved_tip_weight = getattr(
            model, "tip_velocity_weight", BalanceEnv.DEFAULT_TIP_VELOCITY_WEIGHT
        )
        saved_tip_scale = getattr(
            model, "tip_velocity_scale", BalanceEnv.DEFAULT_TIP_VELOCITY_SCALE
        )
        saved_tip_fade_strength = getattr(
            model, "tip_velocity_com_fade_strength",
            BalanceEnv.LEGACY_TIP_VELOCITY_COM_FADE_STRENGTH,
        )
        action_history_steps = getattr(model, "action_history_steps", 0)
        print(f"Loading model: {model_path}")
        print(f"Evaluation mode: {'stochastic' if args.stochastic else 'deterministic'}")

    if model is None:
        com_progress_scale = BalanceEnv.DEFAULT_COM_PROGRESS_SCALE
        saved_roll_range = (0.0, BalanceEnv.DEFAULT_INITIAL_ROLL_RANGE)
        saved_yaw_range = BalanceEnv.DEFAULT_INITIAL_YAW_RANGE
        saved_delay = BalanceEnv.DEFAULT_OBSERVATION_DELAY
        saved_tip_weight = BalanceEnv.DEFAULT_TIP_VELOCITY_WEIGHT
        saved_tip_scale = BalanceEnv.DEFAULT_TIP_VELOCITY_SCALE
        saved_tip_fade_strength = BalanceEnv.DEFAULT_TIP_VELOCITY_COM_FADE_STRENGTH
        action_history_steps = 0
    if args.observation_delay is not None:
        saved_delay = args.observation_delay
    if args.tip_velocity_weight is not None:
        saved_tip_weight = args.tip_velocity_weight
    if args.tip_velocity_scale is not None:
        saved_tip_scale = args.tip_velocity_scale
    if args.tip_velocity_com_fade_strength is not None:
        saved_tip_fade_strength = args.tip_velocity_com_fade_strength
    if (not np.isfinite(saved_tip_fade_strength)
            or not 0.0 <= saved_tip_fade_strength <= 1.0):
        parser.error("--tip-velocity-com-fade-strength must be in [0, 1]")
    if args.initial_roll_range is not None:
        saved_roll_range = (args.initial_roll_range[0], args.initial_roll_range[-1])
        if (not all(map(np.isfinite, saved_roll_range))
                or saved_roll_range[0] < 0 or saved_roll_range[1] < saved_roll_range[0]):
            parser.error("--initial-roll-range requires finite bounds with 0 <= MIN <= MAX")
    if args.initial_yaw_range is not None:
        saved_yaw_range = args.initial_yaw_range
    if not np.isfinite(saved_yaw_range) or saved_yaw_range < 0:
        parser.error("--initial-yaw-range must be finite and nonnegative")
    env = BalanceEnv(
        observation,
        initial_roll_range=saved_roll_range[1],
        initial_roll_min=saved_roll_range[0],
        initial_yaw_range=saved_yaw_range,
        observation_delay=saved_delay,
        tip_velocity_weight=saved_tip_weight,
        tip_velocity_scale=saved_tip_scale,
        tip_velocity_com_fade_strength=saved_tip_fade_strength,
        com_progress_scale=com_progress_scale,
        action_history_steps=action_history_steps,
    )
    if args.csv is None:
        run_name = f"zero_{'_'.join(env.observation)}" if model is None else Path(model_path).stem
        if args.stochastic:
            run_name += "_stochastic"
        args.csv = f"evaluation_{run_name}.csv"

    try:

        if model is not None:
            # Check observation compatibility
            if model.observation_space.shape != env.observation_space.shape:
                raise ValueError(
                    f"Observation shape mismatch: "
                    f"model={model.observation_space.shape}, "
                    f"environment={env.observation_space.shape}"
                )

            # Check action compatibility
            if model.action_space.shape != env.action_space.shape:
                raise ValueError(
                    f"Action shape mismatch: "
                    f"model={model.action_space.shape}, "
                    f"environment={env.action_space.shape}"
                )

        results = []

        # Open CSV file once for all episodes
        summary_csv = Path(args.csv).with_name(
            f"{Path(args.csv).stem}_summary.csv"
        )
        with open(args.csv, "w", newline="") as csv_file, \
                summary_csv.open("w", newline="") as summary_file:

            writer = csv.writer(csv_file)
            summary_writer = csv.writer(summary_file)
            summary_writer.writerow([
                "episode", "steps", "completed", "window_samples",
                "ball_roll_std_deg", "joint_roll_std_deg",
                "tip_speed_rms_m_s", "action_abs_gt_0p95_ratio",
            ])

            writer.writerow([
                "episode",
                "step",
                "com_y",
                "com_vy",
                "roll",
                "roll_target",
                "roll_torque",
                "gravity_torque",
                "torque_reward",
                "angular_momentum",
                "momentum_reward",
                "com_tilt_deg",
                "reward",
                "com_ay",
                "roll_velocity",
                "roll_acceleration",
                "com_progress_reward",
                "upper_tip_speed",
                "upper_tip_velocity_penalty_factor",
                "upper_tip_velocity_penalty",
            ])

            for episode in range(1, args.episodes + 1):

                seed = None if args.seed is None else args.seed + episode - 1
                obs, _ = env.reset(seed=seed)
                if args.stochastic and seed is not None:
                    torch.manual_seed(seed % (1 << 64))
                total_reward = 0.0
                steps = 0
                vibration_samples = []
                episode_terminated = False
                episode_truncated = False

                for step in range(env.max_steps):

                    # Predict action or use zero action
                    if model is None:
                        action = np.zeros(
                            env.action_space.shape,
                            dtype=np.float32
                        )
                    else:
                        action, _ = model.predict(
                            obs,
                            deterministic=not args.stochastic
                        )

                    # Match the action clipping performed by the environment
                    clipped_action = np.clip(
                        action,
                        -1.0,
                        1.0
                    )

                    # Execute simulation
                    obs, reward, terminated, truncated, info = env.step(
                        action
                    )

                    steps = step + 1
                    total_reward += float(reward)

                    measurements = info["measurements"]
                    com_y, com_vy, roll = (measurements[name] for name in env.DEFAULT_OBSERVATION)
                    vibration_samples.append((
                        measurements["ball_roll"], roll,
                        info["upper_tip_speed"], float(clipped_action[0]),
                    ))

                    # Get target angle
                    roll_target = float(
                        clipped_action[0] * env.max_angle
                    )

                    # Get actuator torque
                    roll_torque = float(
                        env.data.actuator_force[env.roll_motor]
                    )

                    # Calculate reward components
                    (
                        torque,
                        torque_reward,
                        momentum,
                        momentum_reward,
                        com_tilt_deg
                    ) = calculate_reward_components(env)

                    # Record evaluation data
                    writer.writerow([
                        episode,
                        step,
                        com_y,
                        com_vy,
                        roll,
                        roll_target,
                        roll_torque,
                        torque,
                        torque_reward,
                        momentum,
                        momentum_reward,
                        com_tilt_deg,
                        reward,
                        measurements["ca"],
                        measurements["rv"],
                        measurements["ra"],
                        info["com_progress_reward"],
                        info["upper_tip_speed"],
                        info["upper_tip_velocity_penalty_factor"],
                        info["upper_tip_velocity_penalty"],
                    ])

                    # Print reward components every 10 steps
                    if env.steps <= 200 and env.steps % 10 == 0:
                        print(
                            f"Episode={episode}, "
                            f"Step={env.steps:4d}, "
                            f"Torque={torque:.6f} N*m, "
                            f"Momentum={momentum:.8f} kg*m^2/s, "
                            f"TorqueReward={torque_reward:.4f}, "
                            f"MomentumReward={momentum_reward:.4f}, "
                            f"Reward={reward:.4f}"
                        )

                    if terminated or truncated:
                        episode_terminated = bool(terminated)
                        episode_truncated = bool(truncated)
                        break

                results.append(steps)

                tail = np.asarray(vibration_samples[-args.summary_window_steps:], dtype=float)
                ball_roll_std_deg = float(np.degrees(np.std(tail[:, 0])))
                joint_roll_std_deg = float(np.degrees(np.std(tail[:, 1])))
                tip_speed_rms = float(np.sqrt(np.mean(tail[:, 2] ** 2)))
                action_saturation_ratio = float(np.mean(np.abs(tail[:, 3]) > 0.95))
                completed = episode_truncated and not episode_terminated
                summary_writer.writerow([
                    episode, steps, completed, len(tail), ball_roll_std_deg,
                    joint_roll_std_deg, tip_speed_rms, action_saturation_ratio,
                ])
                summary_file.flush()

                print(
                    f"Episode {episode} ended: "
                    f"steps={steps}, reward={total_reward:.2f}; "
                    f"tail[{len(tail)}] ball_std={ball_roll_std_deg:.4f} deg, "
                    f"joint_std={joint_roll_std_deg:.4f} deg, "
                    f"tip_speed_rms={tip_speed_rms:.5f} m/s, "
                    f"action_sat={action_saturation_ratio:.3%}"
                )

        # Print evaluation summary
        print("\n===== Evaluation Results =====")

        print(
            f"Average survival: "
            f"{np.mean(results):.1f} steps"
        )

        print(
            f"Maximum survival: "
            f"{np.max(results)} steps"
        )

        print(
            f"Minimum survival: "
            f"{np.min(results)} steps"
        )

        print(
            f"{env.max_steps}-step completion: "
            f"{sum(s >= env.max_steps for s in results)}/{len(results)}"
        )

        print("Survival per episode:", results)
        print(f"Evaluation data saved to {args.csv}")
        print(f"Vibration summaries saved to {summary_csv}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
