import argparse
import math
import time
from pathlib import Path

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
        default=[BalanceEnv.DEFAULT_INITIAL_ROLL_RANGE],
        metavar="RAD",
        help="Initial roll angle in radians: MAX or MIN MAX absolute bounds (default: 0.08)",
    )
    parser.add_argument(
        "--initial-pitch-range",
        nargs="+",
        type=float,
        default=[BalanceEnv.DEFAULT_INITIAL_PITCH_RANGE],
        metavar="RAD",
        help="Initial pitch angle in radians: MAX or MIN MAX absolute bounds (default: 0.08)",
    )

    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if len(args.initial_roll_range) > 2:
        parser.error("--initial-roll-range takes MAX or MIN MAX")
    initial_roll_min = args.initial_roll_range[0] if len(args.initial_roll_range) == 2 else 0.0
    initial_roll_max = args.initial_roll_range[-1]
    if (
        not all(map(math.isfinite, args.initial_roll_range))
        or not 0 <= initial_roll_min <= initial_roll_max
    ):
        parser.error("--initial-roll-range requires finite bounds with 0 <= MIN <= MAX")
    if len(args.initial_pitch_range) > 2:
        parser.error("--initial-pitch-range takes MAX or MIN MAX")
    initial_pitch_min = args.initial_pitch_range[0] if len(args.initial_pitch_range) == 2 else 0.0
    initial_pitch_max = args.initial_pitch_range[-1]
    if (
        not all(map(math.isfinite, args.initial_pitch_range))
        or not 0 <= initial_pitch_min <= initial_pitch_max
    ):
        parser.error("--initial-pitch-range requires finite bounds with 0 <= MIN <= MAX")
    if args.model is None:
        model_path = Path(BalanceEnv.default_model_path(BalanceEnv.DEFAULT_OBSERVATION))
        if not model_path.is_file():
            candidates = sorted(Path(".").glob("balance_ppo_*_cp_cv_pp_rp_cps*.zip"))
            if len(candidates) == 1:
                model_path = candidates[0]
            elif len(candidates) > 1:
                parser.error(
                    "The default model was not found and multiple standard-observation "
                    "models are available; pass the model path explicitly."
                )
            else:
                parser.error(
                    f"Default model not found: {model_path}. Pass a model path explicitly."
                )
    else:
        model_path = Path(args.model)
        if not model_path.is_file() and model_path.suffix.lower() != ".zip":
            zipped_path = Path(f"{model_path}.zip")
            if zipped_path.is_file():
                model_path = zipped_path
        if not model_path.is_file():
            parser.error(f"Model file not found: {model_path}")

    args.model = str(model_path)
    model = PPO.load(args.model)
    env = BalanceEnv(
        getattr(model, "observation_fields", BalanceEnv.DEFAULT_OBSERVATION),
        initial_roll_range=initial_roll_max,
        initial_roll_min=initial_roll_min,
        initial_pitch_range=initial_pitch_max,
        initial_pitch_min=initial_pitch_min,
        com_progress_scale=getattr(
            model, "com_progress_scale", BalanceEnv.DEFAULT_COM_PROGRESS_SCALE
        ),
    )

    try:
        # Check observation compatibility
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(
                f"Observation shape mismatch: "
                f"model={model.observation_space.shape}, "
                f"environment={env.observation_space.shape}"
            )
        if model.action_space.shape != env.action_space.shape:
            raise ValueError(
                f"Action shape mismatch: "
                f"model={model.action_space.shape}, "
                f"environment={env.action_space.shape}"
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
        if initial_pitch_min == 0:
            print(f"Initial pitch range: {-initial_pitch_max:g} to {initial_pitch_max:g} rad")
        else:
            print(
                f"Initial pitch magnitude: {initial_pitch_min:g} to "
                f"{initial_pitch_max:g} rad (random sign)"
            )
        print("Starting viewer...")

        # Simulation time per control step
        sim_time = env.frame_skip * env.model.opt.timestep

        with mujoco.viewer.launch_passive(
            env.model,
            env.data
        ) as viewer:
            episode = 0
            obs, _ = env.reset(seed=args.seed)
            # Use an oblique view so both pitch and roll motion are visible.
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = env.data.xpos[env.upper_body]
                viewer.cam.distance = 0.75
                viewer.cam.azimuth = 45.0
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
                      f"com=({measurements['cp_x']:+.4f}, {measurements['cp_y']:+.4f}), "
                      f"com_v=({measurements['cv_x']:+.4f}, {measurements['cv_y']:+.4f}), "
                      f"pitch={measurements['pp']:+.3f}, "
                      f"roll={measurements['rp']:+.3f}, "
                      f"ball_yaw_rate={measurements['ball_yaw_rate']:+.3f} rad/s, "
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
