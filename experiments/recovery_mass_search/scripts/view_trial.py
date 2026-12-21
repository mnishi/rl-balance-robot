"""View an initial ball roll tilt recovery trial in the MuJoCo viewer."""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import search
from probe import linearize, lqr, read_state, termination_reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masses-g", nargs=4, type=float, default=(50, 10, 5, 5),
                        metavar=("BALL", "LEG", "SUPPORT", "UPPER"))
    parser.add_argument("--tilt-deg", type=float, default=72.0)
    parser.add_argument("--gain-index", type=int, default=0)
    parser.add_argument("--observation-delay", type=float, default=search.DEFAULT_OBSERVATION_DELAY,
                        metavar="SECONDS")
    args = parser.parse_args()
    if args.tilt_deg < 0 or args.tilt_deg >= 80:
        parser.error("--tilt-deg must be in [0, 80)")
    if args.gain_index not in range(len(search.GAIN_CASES)):
        parser.error("invalid --gain-index")
    if (not np.isfinite(args.observation_delay) or args.observation_delay < 0
            or not np.isclose(args.observation_delay / 0.01,
                              round(args.observation_delay / 0.01), atol=1e-9, rtol=0.0)):
        parser.error("--observation-delay must be a nonnegative multiple of 0.01 seconds")

    masses = tuple(args.masses_g)
    env, _ = search.make_env(masses, args.observation_delay)
    a, b, nominal_z = linearize(env)
    gain = lqr(a, b, search.GAIN_CASES[args.gain_index])
    env.reset(seed=42)
    env.data.qpos[2] = nominal_z
    mujoco.mju_euler2Quat(env.data.qpos[3:7], np.array([np.deg2rad(args.tilt_deg), 0., 0.]), "xyz")
    mujoco.mj_forward(env.model, env.data)
    env.initial_ball_xy = env.data.xpos[env.ball, :2].copy()
    delay_steps = env.observation_delay_steps
    state_history = [read_state(env, env.data).copy() for _ in range(delay_steps + 1)]

    print(f"masses [g] ball/leg/support/upper={masses}; initial ball roll={args.tilt_deg:g} deg")
    print("Close the viewer window to end the trial.")
    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            while viewer.is_running():
                started = time.perf_counter()
                state_history.append(read_state(env, env.data).copy())
                state_history.pop(0)
                action = float(np.clip(-(gain @ state_history[0])[0] / env.max_angle, -1., 1.))
                _, _, terminated, truncated, _ = env.step(np.array([action]))
                viewer.sync()
                if terminated or truncated:
                    actual_angle = np.rad2deg(read_state(env, env.data)[0])
                    reasons = termination_reasons(env)
                    status = "environment limits passed" if truncated and not terminated else ", ".join(reasons)
                    print(f"Trial ended at step {env.steps}; {status}; "
                          f"final ball roll={actual_angle:.3f} deg")
                    break
                time.sleep(max(0., env.frame_skip * env.model.opt.timestep
                               - (time.perf_counter() - started)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
