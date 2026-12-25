import argparse
import math
import time

import mujoco.viewer
import torch
from stable_baselines3 import PPO

from balance_env import BalanceEnv


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        nargs="?",
        help="PPO model file"
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the trained policy instead of using its mean action",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for the initial state and stochastic actions",
    )
    parser.add_argument(
        "--initial-roll-range",
        nargs="+",
        type=float,
        metavar="RAD",
        help="Override saved roll range with MAX or MIN MAX absolute bounds",
    )
    parser.add_argument("--initial-yaw-range", type=float, metavar="RAD",
                        help="Override the saved symmetric yaw range")
    parser.add_argument("--observation-delay", type=float, metavar="SECONDS",
                        help="Override the saved observation delay (default: 0.02)")
    parser.add_argument("--tip-velocity-weight", type=float, metavar="WEIGHT",
                        help="Override the saved upper-tip speed penalty weight")
    parser.add_argument("--tip-velocity-scale", type=float, metavar="M_PER_S",
                        help="Override the saved upper-tip speed penalty scale")
    parser.add_argument("--tip-velocity-com-fade-strength", type=float, metavar="STRENGTH",
                        help="Override the saved COM-dependent fade strength (0 to 1)")

    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.initial_roll_range is not None and len(args.initial_roll_range) not in (1, 2):
        parser.error("--initial-roll-range takes MAX or MIN MAX")
    if args.model is None:
        args.model = BalanceEnv.default_model_path(BalanceEnv.DEFAULT_OBSERVATION)

    model = PPO.load(args.model)
    saved_roll = getattr(model, "initial_roll_range",
                         (0.0, BalanceEnv.DEFAULT_INITIAL_ROLL_RANGE))
    saved_yaw = getattr(model, "initial_yaw_range", BalanceEnv.DEFAULT_INITIAL_YAW_RANGE)
    initial_roll_min, initial_roll_max = saved_roll
    if args.initial_roll_range is not None:
        initial_roll_min = args.initial_roll_range[0] if len(args.initial_roll_range) == 2 else 0.0
        initial_roll_max = args.initial_roll_range[-1]
    initial_yaw_range = saved_yaw if args.initial_yaw_range is None else args.initial_yaw_range
    observation_delay = getattr(model, "observation_delay", BalanceEnv.DEFAULT_OBSERVATION_DELAY)
    if args.observation_delay is not None:
        observation_delay = args.observation_delay
    tip_velocity_weight = getattr(
        model, "tip_velocity_weight", BalanceEnv.DEFAULT_TIP_VELOCITY_WEIGHT
    )
    if args.tip_velocity_weight is not None:
        tip_velocity_weight = args.tip_velocity_weight
    tip_velocity_scale = getattr(
        model, "tip_velocity_scale", BalanceEnv.DEFAULT_TIP_VELOCITY_SCALE
    )
    if args.tip_velocity_scale is not None:
        tip_velocity_scale = args.tip_velocity_scale
    tip_velocity_com_fade_strength = getattr(
        model, "tip_velocity_com_fade_strength",
        BalanceEnv.LEGACY_TIP_VELOCITY_COM_FADE_STRENGTH,
    )
    if args.tip_velocity_com_fade_strength is not None:
        tip_velocity_com_fade_strength = args.tip_velocity_com_fade_strength
    if (not math.isfinite(tip_velocity_com_fade_strength)
            or not 0.0 <= tip_velocity_com_fade_strength <= 1.0):
        parser.error("--tip-velocity-com-fade-strength must be in [0, 1]")
    if (not math.isfinite(initial_roll_min) or not math.isfinite(initial_roll_max)
            or not 0 <= initial_roll_min <= initial_roll_max):
        parser.error("--initial-roll-range requires finite bounds with 0 <= MIN <= MAX")
    if not math.isfinite(initial_yaw_range) or initial_yaw_range < 0:
        parser.error("--initial-yaw-range must be finite and nonnegative")
    env = BalanceEnv(
        getattr(model, "observation_fields", BalanceEnv.DEFAULT_OBSERVATION),
        initial_roll_range=initial_roll_max,
        initial_roll_min=initial_roll_min,
        initial_yaw_range=initial_yaw_range,
        observation_delay=observation_delay,
        tip_velocity_weight=tip_velocity_weight,
        tip_velocity_scale=tip_velocity_scale,
        tip_velocity_com_fade_strength=tip_velocity_com_fade_strength,
        com_progress_scale=getattr(
            model, "com_progress_scale", BalanceEnv.DEFAULT_COM_PROGRESS_SCALE
        ),
        action_history_steps=getattr(model, "action_history_steps", 0),
    )

    try:
        # Check observation compatibility
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(
                f"Observation shape mismatch: "
                f"model={model.observation_space.shape}, "
                f"environment={env.observation_space.shape}"
            )

        if args.stochastic and args.seed is not None:
            torch.manual_seed(args.seed % (1 << 64))

        print(f"Loading model: {args.model}")
        print(f"Evaluation mode: {'stochastic' if args.stochastic else 'deterministic'}")
        if initial_roll_min == 0:
            print(f"Initial roll range: {-initial_roll_max:g} to {initial_roll_max:g} rad")
        else:
            print(
                f"Initial roll magnitude: {initial_roll_min:g} to "
                f"{initial_roll_max:g} rad (random sign)"
            )
        print(f"Initial yaw range: {-initial_yaw_range:g} to {initial_yaw_range:g} rad")
        print("Starting viewer...")

        # Simulation time per control step
        sim_time = env.frame_skip * env.model.opt.timestep

        with mujoco.viewer.launch_passive(
            env.model,
            env.data
        ) as viewer:
            episode = 0
            obs, _ = env.reset(seed=args.seed)
            # View nearly along the Roll axis (world X axis).
            # A slight offset makes the cylinder and joint depth visible.
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = env.data.xpos[env.upper_body]
                viewer.cam.distance = 0.60
                viewer.cam.azimuth = 75.0
                viewer.cam.elevation = -15.0   
            step = 0

            while viewer.is_running():

                start = time.perf_counter()

                # Predict the next action
                action, _ = model.predict(
                    obs,
                    deterministic=not args.stochastic
                )

                # Advance simulation
                obs, reward, terminated, truncated, info = env.step(
                    action
                )

                measurements = info["measurements"]
                step += 1

                # Print evaluation log every 10 steps
                if step % 10 == 0:
                  print(
                      f"step={step:4d}, "
                      f"com_y={measurements['cp']:+.4f}, "
                      f"com_vy={measurements['cv']:+.4f}, "
                      f"roll={measurements['rp']:+.3f}, "
                      f"action={action}, "
                      f"reward={reward:.4f}"
                      )

                # Update viewer
                viewer.sync()

                # Start another episode when this one ends.
                if terminated or truncated:
                    print(
                        f"Episode {episode + 1} ended: "
                        f"steps={step}, "
                        f"terminated={terminated}, "
                        f"truncated={truncated}"
                    )
                    # Leave time to inspect the final state before resetting.
                    for _ in range(30):
                        if not viewer.is_running():
                            break
                        time.sleep(0.1)
                    if not viewer.is_running():
                        break

                    episode += 1
                    next_seed = None if args.seed is None else args.seed + episode
                    obs, _ = env.reset(seed=next_seed)
                    step = 0
                    viewer.sync()
                    continue

                # Match simulation time
                elapsed = time.perf_counter() - start

                time.sleep(
                    max(0.0, sim_time - elapsed)
                )

    finally:
        env.close()


if __name__ == "__main__":
    main()
