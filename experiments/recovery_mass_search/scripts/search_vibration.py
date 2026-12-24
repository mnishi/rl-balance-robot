"""Compare legacy and delay-augmented LQR vibration for selected mass layouts."""

import argparse
import csv
import json
import math
from pathlib import Path

import mujoco
import numpy as np

import search
from probe import lqr, lqr_augmented, read_state, termination_reasons


# Hold software weights and the actuator definition fixed across the comparison.
LQR_PARAMETERS = (0.15, 0.8, 0.15, 0.3, 0.05)
TARGET_MASSES = (50, 30, 5, 5)
BASELINE_MASSES = (40, 10, 5, 20)


def trial(masses, tilt_deg, steps=2000, *, delay_mode="legacy", window_steps=1000,
          observation_delay=0.02):
    if delay_mode not in ("legacy", "augmented"):
        raise ValueError("delay_mode must be 'legacy' or 'augmented'")
    if steps < 1 or window_steps < 1:
        raise ValueError("steps and window_steps must be positive")

    env, layout = search.make_env(masses, observation_delay=observation_delay)
    try:
        if not math.isclose(env.model.actuator_gainprm[env.roll_motor, 0], 0.655,
                            rel_tol=0.0, abs_tol=1e-12):
            raise AssertionError("roll motor kp differs from baseline.xml")
        if not math.isclose(env.model.actuator_biasprm[env.roll_motor, 2], -0.012,
                            rel_tol=0.0, abs_tol=1e-12):
            raise AssertionError("roll motor kv differs from baseline.xml")
        roll_axis_id = env.model.geom("roll_axis_geom").id
        roll_axis_body = env.model.geom_bodyid[roll_axis_id]
        if not math.isclose(env.model.body_mass[roll_axis_body], 0.021,
                            rel_tol=0.0, abs_tol=1e-12):
            raise AssertionError("roll_axis_geom mass must remain 21 g")

        a, b, nominal_z = search.linearize(env)
        if delay_mode == "augmented":
            gain = lqr_augmented(
                a, b, LQR_PARAMETERS, env.observation_delay_steps,
                action_scale=env.max_angle,
            )
        else:
            gain = lqr(a, b, LQR_PARAMETERS)

        env.reset(seed=42)
        env.data.qpos[2] = nominal_z
        mujoco.mju_euler2Quat(
            env.data.qpos[3:7], np.array([math.radians(tilt_deg), 0.0, 0.0]), "xyz"
        )
        mujoco.mj_forward(env.model, env.data)
        env.initial_ball_xy = env.data.xpos[env.ball, :2].copy()
        delay_steps = env.observation_delay_steps
        reset_observation = env.get_obs().copy()
        env.observation_history = [reset_observation.copy()
                                  for _ in range(delay_steps + 1)]
        env.previous_upper_tip_xy = env.get_upper_tip_position()[:2].copy()
        observation_history = [read_state(env, env.data).copy()
                               for _ in range(delay_steps + 1)]
        # Oldest to newest applied, clipped normalized actions. Reset state has no
        # prior controller commands, so the history starts at zero.
        action_history = [0.0] * delay_steps
        samples = []
        ended_reason = []

        for step in range(1, steps + 1):
            observation_history.append(read_state(env, env.data).copy())
            observation_history.pop(0)
            delayed_state = observation_history[0]
            if delay_mode == "augmented":
                z = np.concatenate((delayed_state, np.asarray(action_history)))
                action = float(np.clip(-(gain @ z)[0], -1.0, 1.0))
            else:
                action = float(np.clip(-(gain @ delayed_state)[0] / env.max_angle,
                                       -1.0, 1.0))
            _, _, terminated, truncated, info = env.step(np.array([action]))
            action_history.append(action)
            action_history.pop(0)
            if step > steps - window_steps:
                state = read_state(env, env.data)
                samples.append((state[0], state[1], info["upper_tip_speed"], action))
            if terminated:
                ended_reason = termination_reasons(env)
                break
            if truncated:
                break

        values = np.asarray(samples, dtype=float).reshape((-1, 4))
        if len(values):
            ball_deg = np.degrees(values[:, 0])
            joint_deg = np.degrees(values[:, 1])
            action_values = values[:, 3]
            vibration = {
                "window_samples": int(len(values)),
                "ball_roll_std_deg": float(np.std(ball_deg)),
                "ball_roll_rms_deg": float(np.sqrt(np.mean(ball_deg ** 2))),
                "ball_roll_peak_to_peak_deg": float(np.ptp(ball_deg)),
                "joint_roll_std_deg": float(np.std(joint_deg)),
                "joint_roll_rms_deg": float(np.sqrt(np.mean(joint_deg ** 2))),
                "joint_roll_peak_to_peak_deg": float(np.ptp(joint_deg)),
                "tip_speed_rms_m_s": float(np.sqrt(np.mean(values[:, 2] ** 2))),
                "action_rms": float(np.sqrt(np.mean(action_values ** 2))),
                "action_std": float(np.std(action_values)),
                "action_abs_gt_0p95_ratio": float(np.mean(np.abs(action_values) > 0.95)),
            }
        else:
            vibration = None
        return {
            "masses_g": list(masses),
            "tilt_deg": float(tilt_deg),
            "delay_mode": delay_mode,
            "delay_steps": int(delay_steps),
            "steps_requested": int(steps),
            "steps_completed": int(env.steps),
            "completed": bool(env.steps >= steps and not ended_reason),
            "termination_reasons": ended_reason,
            "vibration": vibration,
            "layout": str(layout),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay-mode", choices=("legacy", "augmented", "both"),
                        default="both")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--window-steps", type=int, default=1000)
    parser.add_argument("--tilt-deg", type=float, default=4.0)
    parser.add_argument("--observation-delay", type=float, default=0.02, metavar="SECONDS")
    parser.add_argument("--output", type=Path, default=Path("vibration_delay_comparison.json"))
    args = parser.parse_args()
    if args.steps < 1 or not 0 <= args.window_steps <= args.steps:
        parser.error("steps must be positive and window-steps must be in [0, steps]")
    if not 0 <= args.tilt_deg < 80:
        parser.error("tilt-deg must be in [0, 80)")
    if args.window_steps == 0:
        parser.error("window-steps must be positive")

    modes = ("legacy", "augmented") if args.delay_mode == "both" else (args.delay_mode,)
    trials = []
    for mode in modes:
        for masses in (TARGET_MASSES, BASELINE_MASSES):
            for sign in (-1.0, 1.0):
                result = trial(
                    masses, sign * args.tilt_deg, args.steps,
                    delay_mode=mode, window_steps=args.window_steps,
                    observation_delay=args.observation_delay,
                )
                trials.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)

    payload = {
        "actuator": {"kp": 0.655, "kv": 0.012, "roll_axis_geom_mass_kg": 0.021},
        "observation_delay_seconds": args.observation_delay,
        "lqr_parameters": LQR_PARAMETERS,
        "window_steps": args.window_steps,
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    csv_path = args.output.with_suffix(".csv")
    columns = ["delay_mode", "masses_g", "tilt_deg", "steps_completed", "completed",
               "termination_reasons", "window_samples"]
    metric_names = list(trials[0]["vibration"] or {})
    columns.extend(name for name in metric_names if name != "window_samples")
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for result in trials:
            row = {key: result.get(key) for key in columns}
            row["masses_g"] = json.dumps(result["masses_g"])
            row["termination_reasons"] = json.dumps(result["termination_reasons"], ensure_ascii=False)
            row["window_samples"] = (result["vibration"] or {}).get("window_samples", 0)
            row.update(result["vibration"] or {})
            writer.writerow(row)
    print(f"Saved {args.output} and {csv_path}")


if __name__ == "__main__":
    main()
