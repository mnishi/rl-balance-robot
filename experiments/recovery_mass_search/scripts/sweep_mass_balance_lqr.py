"""Isolated mass-allocation search using the current balance.xml and delayed LQR."""

import argparse
import csv
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIR = ROOT / "experiments" / "recovery_mass_search"
BASE_XML = ROOT / "balance.xml"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXPERIMENT_DIR / "scripts"))
from balance_env import BalanceEnv
from probe import (delayed_augmented_system, linearize, lqr_augmented,
                   read_state, termination_reasons)

CONTROL_DT = 0.01
DELAY_STEPS = 2
STEPS = 2000
WINDOW = 1000
AXIS_MASS_G = 21.0
LQR_PARAMETERS = (0.15, 0.8, 0.15, 0.3, 0.05)
ROLL_TILT_DEG = 0.3
MASS_PARTS = ("ball_geom", "leg_geom", "upper_support_geom", "upper_geom")
DEFAULT_LOWER_BOUNDS = {"ball_geom": 10.0, "leg_geom": 5.0,
                        "upper_support_geom": 7.5, "upper_geom": 0.0}
TOTAL_LEVELS_G = (60.0, 75.0, 90.0, 105.0, 111.0, 120.0, 140.0, 160.0)
SPLITS = ((0.25, 0.25, 0.25, 0.25), (0.60, 0.15, 0.15, 0.10))


def candidate_masses(lower_bounds=None, *, include_minimum=False):
    lower_bounds = lower_bounds or DEFAULT_LOWER_BOUNDS
    rows = []
    floors = np.array([lower_bounds[name] for name in MASS_PARTS], dtype=float)
    if include_minimum:
        rows.append(dict(zip(MASS_PARTS, floors)))
    for total in TOTAL_LEVELS_G:
        extra = total - AXIS_MASS_G - floors.sum()
        if extra < -1e-9:
            continue
        for split in SPLITS:
            values = floors + extra * np.asarray(split)
            rows.append(dict(zip(MASS_PARTS, np.round(values, 3))))
    rows.extend([
        {"ball_geom": 50.0, "leg_geom": 30.0,
         "upper_support_geom": 7.5, "upper_geom": 0.0},
        {"ball_geom": 50.0, "leg_geom": 30.0,
         "upper_support_geom": 5.0, "upper_geom": 5.0},
    ])
    unique = []
    seen = set()
    for row in rows:
        key = tuple(row[name] for name in MASS_PARTS)
        if key not in seen:
            unique.append(row)
            seen.add(key)
    return unique


def focused_candidates(center, lower_bounds):
    """Return a local, two-axis-at-a-time grid around a requested allocation."""
    if any(center[name] < lower_bounds[name] for name in MASS_PARTS):
        raise ValueError("focus center must satisfy every minimum mass")
    levels = {
        "ball_geom": (center["ball_geom"], center["ball_geom"] + 2.5,
                      center["ball_geom"] + 5.0),
        "leg_geom": (center["leg_geom"], center["leg_geom"] + 2.5,
                     center["leg_geom"] + 5.0),
        "upper_support_geom": (center["upper_support_geom"],
                               center["upper_support_geom"] + 2.5,
                               center["upper_support_geom"] + 5.0),
        "upper_geom": (max(lower_bounds["upper_geom"], center["upper_geom"] - 2.5),
                       center["upper_geom"], center["upper_geom"] + 2.5),
    }
    focused = []
    for values in product(*(levels[name] for name in MASS_PARTS)):
        row = dict(zip(MASS_PARTS, values))
        changed_parts = sum(
            not math.isclose(row[name], center[name], abs_tol=1e-12)
            for name in MASS_PARTS
        )
        if changed_parts <= 2:
            focused.append(row)
    return focused


def write_candidate_xml(masses, upper_support_length_m=None,
                        upper_support_center_z_m=None):
    tree = ET.parse(BASE_XML)
    root = tree.getroot()
    ball = root.find(".//geom[@name='ball_geom']")
    if ball is None:
        raise ValueError("current balance.xml has no ball_geom")
    radius, half_length = map(float, ball.attrib["size"].split())
    if not math.isclose(radius, 0.01, abs_tol=1e-12) or not math.isclose(
            half_length, 0.05, abs_tol=1e-12):
        raise ValueError("ball_geom must remain radius 0.01 m and length 0.10 m")
    for name, mass_g in masses.items():
        geom = root.find(".//geom[@name='{}']".format(name))
        if geom is None:
            raise ValueError("current balance.xml has no {}".format(name))
        geom.set("mass", "{:.9g}".format(mass_g / 1000.0))
    if upper_support_length_m is not None:
        support = root.find(".//geom[@name='upper_support_geom']")
        radius, _ = map(float, support.attrib["size"].split())
        support.set("size", "{:.9g} {:.9g}".format(
            radius, upper_support_length_m / 2.0))
    if upper_support_center_z_m is not None:
        support = root.find(".//geom[@name='upper_support_geom']")
        pos = list(map(float, support.attrib["pos"].split()))
        pos[2] = upper_support_center_z_m
        support.set("pos", "{} {} {:.9g}".format(*pos))
    axis = root.find(".//geom[@name='roll_axis_geom']")
    if axis is None:
        raise ValueError("current balance.xml has no roll_axis_geom")
    axis.set("mass", "0.021")
    return tree


def check_model(env, masses):
    model = env.model
    expected = {**masses, "roll_axis_geom": AXIS_MASS_G}
    expected_by_body = {}
    for name, mass_g in expected.items():
        body_id = int(model.geom_bodyid[model.geom(name).id])
        expected_by_body[body_id] = expected_by_body.get(body_id, 0.0) + mass_g
    for body_id, mass_g in expected_by_body.items():
        actual = float(model.body_mass[body_id]) * 1000.0
        if not math.isclose(actual, mass_g, rel_tol=0, abs_tol=1e-5):
            raise AssertionError("compiled body {} mass mismatch: {} g, expected {} g".format(
                body_id, actual, mass_g))
    ball_size = model.geom_size[model.geom("ball_geom").id]
    if not math.isclose(float(ball_size[0]), 0.01, abs_tol=1e-12):
        raise AssertionError("ball_geom radius changed")
    if not math.isclose(float(ball_size[1]), 0.05, abs_tol=1e-12):
        raise AssertionError("ball_geom length changed")
    if not math.isclose(float(model.actuator_gainprm[env.roll_motor, 0]),
                        0.655, abs_tol=1e-12):
        raise AssertionError("actuator kp differs from current balance.xml")
    if not math.isclose(float(model.actuator_biasprm[env.roll_motor, 2]),
                        -0.012, abs_tol=1e-12):
        raise AssertionError("actuator kv differs from current balance.xml")
    force = model.actuator_forcerange[env.roll_motor]
    control = model.actuator_ctrlrange[env.roll_motor]
    if not np.allclose(force, [-0.49, 0.49], atol=1e-12):
        raise AssertionError("actuator force range differs from current balance.xml")
    if not np.allclose(control, [-1.3963, 1.3963], atol=1e-12):
        raise AssertionError("actuator control range differs from current balance.xml")
    if env.observation_delay_steps != DELAY_STEPS:
        raise AssertionError("observation delay must remain 20 ms (d=2)")


def inertia_about_roll_axis(env):
    data = env.data
    mujoco.mj_resetData(env.model, data)
    mujoco.mj_forward(env.model, data)
    roll_joint_id = env.model.joint("roll").id
    anchor = data.xanchor[roll_joint_id]
    axis = data.xaxis[roll_joint_id]
    total = 0.0
    for body_id in range(1, env.model.nbody):
        ancestor = body_id
        included = False
        while ancestor > 0:
            if ancestor == env.model.body("roll_frame").id:
                included = True
                break
            ancestor = int(env.model.body_parentid[ancestor])
        mass = float(env.model.body_mass[body_id])
        if not included or mass <= 0:
            continue
        rotation = data.ximat[body_id].reshape(3, 3)
        inertia = rotation @ np.diag(env.model.body_inertia[body_id]) @ rotation.T
        offset = data.xipos[body_id] - anchor
        inertia += mass * ((offset @ offset) * np.eye(3) - np.outer(offset, offset))
        total += float(axis @ inertia @ axis)
    return total


def scenarios():
    """Evaluate realistic roll noise with larger signed yaw disturbances."""
    cases = []
    for yaw_magnitude in (2.0, 3.0, 4.0):
        for roll_sign in (-1.0, 1.0):
            cases.append((yaw_magnitude, roll_sign * ROLL_TILT_DEG,
                          0.0, "roll_only"))
            cases.append((yaw_magnitude, 0.0, roll_sign * yaw_magnitude,
                          "yaw_only"))
        for roll_sign, yaw_sign in ((-1.0, -1.0), (-1.0, 1.0),
                                    (1.0, -1.0), (1.0, 1.0)):
            phase = "same_phase" if roll_sign == yaw_sign else "opposite_phase"
            cases.append((yaw_magnitude, roll_sign * ROLL_TILT_DEG,
                          yaw_sign * yaw_magnitude, phase))
    for roll_sign, yaw_sign in ((-1.0, -1.0), (-1.0, 1.0),
                                (1.0, -1.0), (1.0, 1.0)):
        phase = "same_phase" if roll_sign == yaw_sign else "opposite_phase"
        cases.append((5.0, roll_sign * ROLL_TILT_DEG,
                      yaw_sign * 5.0, phase))
    return cases


def run_trial(env, gain, nominal_z, roll_deg, yaw_deg):
    env.reset(seed=42)
    env.data.qpos[2] = nominal_z
    mujoco.mju_euler2Quat(
        env.data.qpos[3:7],
        np.array([math.radians(roll_deg), 0.0, math.radians(yaw_deg)]), "xyz")
    mujoco.mj_forward(env.model, env.data)
    env.initial_ball_xy = env.data.xpos[env.ball, :2].copy()
    delay = env.observation_delay_steps
    observation = env.get_obs().copy()
    env.observation_history = [observation.copy() for _ in range(delay + 1)]
    env.previous_upper_tip_xy = env.get_upper_tip_position()[:2].copy()
    state_history = [read_state(env, env.data).copy() for _ in range(delay + 1)]
    action_history = [0.0] * delay
    samples = []
    saturated = 0
    clipped = 0
    action_abs = []
    raw_action_abs = []
    force_abs = []
    window_action_abs = []
    window_force_abs = []
    reason = []
    last_action = 0.0
    last_raw_action = 0.0
    last_force = 0.0
    force_limit = float(env.model.actuator_forcerange[env.roll_motor, 1])
    for step in range(1, STEPS + 1):
        state_history.append(read_state(env, env.data).copy())
        state_history.pop(0)
        augmented = np.concatenate((state_history[0], np.asarray(action_history)))
        raw_action = float(-(gain @ augmented)[0])
        action = float(np.clip(raw_action, -1.0, 1.0))
        saturated += int(abs(action) > 0.95)
        clipped += int(abs(raw_action) > 1.0)
        _, _, terminated, truncated, info = env.step(np.array([action]))
        action_history.append(action)
        action_history.pop(0)
        last_action = action
        last_raw_action = raw_action
        last_force = float(env.data.actuator_force[env.roll_motor])
        action_abs.append(abs(action))
        raw_action_abs.append(abs(raw_action))
        force_abs.append(abs(last_force))
        if step > STEPS - WINDOW:
            state = read_state(env, env.data)
            samples.append((state[0], state[1], info["upper_tip_speed"], action))
            window_action_abs.append(abs(action))
            window_force_abs.append(abs(last_force))
        if terminated:
            reason = termination_reasons(env)
            break
        if truncated:
            break
    values = np.asarray(samples, dtype=float).reshape((-1, 4))
    result = {
        "steps_completed": int(env.steps),
        "completed": bool(env.steps >= STEPS and not reason),
        "termination_reason": "; ".join(reason) if reason else "none",
        "saturation_ratio": float(saturated / max(1, env.steps)),
        "action_clip_ratio": float(clipped / max(1, env.steps)),
        "max_abs_raw_action": float(max(raw_action_abs, default=abs(last_raw_action))),
        "max_abs_normalized_action": float(max(action_abs, default=abs(last_action))),
        "max_abs_control_target_rad": float(max(action_abs, default=abs(last_action)) * env.max_angle),
        "max_abs_actuator_force": float(max(force_abs, default=abs(last_force))),
        "actuator_force_saturation_ratio": float(
            np.mean(np.asarray(force_abs) > 0.95 * force_limit)) if force_abs else 0.0,
        "window_saturation_ratio": float(
            np.mean(np.asarray(window_action_abs) > 0.95)) if window_action_abs else None,
        "window_max_abs_normalized_action": max(window_action_abs, default=None),
        "window_max_abs_actuator_force": max(window_force_abs, default=None),
        "window_actuator_force_saturation_ratio": float(
            np.mean(np.asarray(window_force_abs) > 0.95 * force_limit)) if window_force_abs else None,
        "window_samples": int(len(values)),
        "ball_roll_std_deg": None,
        "joint_roll_std_deg": None,
        "tip_speed_rms_m_s": None,
        "final_ball_roll_deg": float(math.degrees(read_state(env, env.data)[0])),
        "final_joint_roll_deg": float(math.degrees(env.data.qpos[env.roll_qpos])),
        "final_com_offset_m": (float(env.prev_com_offset)
                                if env.prev_com_offset is not None else None),
        "final_normalized_action": last_action,
        "final_actuator_force": last_force,
        "steady_action_mean": float(np.mean(values[:, 3])) if len(values) else last_action,
    }
    if len(values):
        result["ball_roll_std_deg"] = float(np.std(np.degrees(values[:, 0])))
        result["joint_roll_std_deg"] = float(np.std(np.degrees(values[:, 1])))
        result["tip_speed_rms_m_s"] = float(np.sqrt(np.mean(values[:, 2] ** 2)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=EXPERIMENT_DIR / "mass_balance_lqr.csv")
    parser.add_argument("--top-json", type=Path,
                        default=EXPERIMENT_DIR / "mass_balance_lqr_best.json")
    parser.add_argument("--max-candidates", type=int, default=0,
                        help="Optional quick screening cap; 0 runs the full set")
    parser.add_argument(
        "--minimum-masses-g", type=float, nargs=4,
        default=[DEFAULT_LOWER_BOUNDS[name] for name in MASS_PARTS],
        metavar=("BALL", "LEG", "SUPPORT", "UPPER"),
        help="minimum ball, leg, upper-support, and upper geom masses in grams",
    )
    parser.add_argument(
        "--focus-around-g", type=float, nargs=4,
        metavar=("BALL", "LEG", "SUPPORT", "UPPER"),
        help="add a focused local candidate grid around this mass allocation in grams",
    )
    parser.add_argument(
        "--upper-support-length-m", type=float, default=None,
        help="override upper_support_geom total cylinder length in the generated temporary XML",
    )
    parser.add_argument(
        "--upper-support-center-z-m", type=float, default=None,
        help="override upper_support_geom center z in the generated temporary XML",
    )
    args = parser.parse_args()
    if (not np.all(np.isfinite(args.minimum_masses_g))
            or any(value < 0 for value in args.minimum_masses_g)):
        parser.error("minimum masses must be finite and nonnegative")
    if args.upper_support_length_m is not None and args.upper_support_length_m <= 0:
        parser.error("upper-support length must be positive")
    if args.upper_support_center_z_m is not None and not np.isfinite(args.upper_support_center_z_m):
        parser.error("upper-support center z must be finite")
    lower_bounds = dict(zip(MASS_PARTS, args.minimum_masses_g))
    custom_minimums = any(
        not math.isclose(lower_bounds[name], DEFAULT_LOWER_BOUNDS[name], abs_tol=1e-12)
        for name in MASS_PARTS
    )
    candidates = candidate_masses(lower_bounds, include_minimum=custom_minimums)
    focus_center = None
    if args.focus_around_g is not None:
        if (not np.all(np.isfinite(args.focus_around_g))
                or any(value < 0 for value in args.focus_around_g)):
            parser.error("focus masses must be finite and nonnegative")
        focus_center = dict(zip(MASS_PARTS, args.focus_around_g))
        try:
            candidates.extend(focused_candidates(focus_center, lower_bounds))
        except ValueError as exc:
            parser.error(str(exc))
        deduplicated = []
        seen = set()
        for row in candidates:
            key = tuple(round(row[name], 6) for name in MASS_PARTS)
            if key not in seen:
                seen.add(key)
                deduplicated.append(row)
        candidates = deduplicated
    if args.max_candidates > 0:
        candidates = candidates[:args.max_candidates]
    scenarios_list = scenarios()
    all_rows, summaries = [], []

    for candidate_index, masses in enumerate(candidates, 1):
        total_g = AXIS_MASS_G + sum(masses.values())
        constraint_violation = any(
            masses[name] < floor for name, floor in lower_bounds.items())
        try:
            tree = write_candidate_xml(masses, args.upper_support_length_m,
                                       args.upper_support_center_z_m)
            with tempfile.TemporaryDirectory(prefix="mass_balance_lqr_") as temp:
                layout = Path(temp)
                tree.write(layout / "balance.xml", encoding="unicode")
                previous_cwd = Path.cwd()
                try:
                    os.chdir(layout)
                    env = BalanceEnv(initial_roll_range=0.0, initial_yaw_range=0.0,
                                     observation_delay=DELAY_STEPS * CONTROL_DT)
                finally:
                    os.chdir(previous_cwd)
                try:
                    check_model(env, masses)
                    a, b, nominal_z = linearize(env)
                    gain = lqr_augmented(a, b, LQR_PARAMETERS,
                                         env.observation_delay_steps,
                                         action_scale=env.max_angle)
                    aa, bb = delayed_augmented_system(
                        a, b, env.observation_delay_steps, env.max_angle)
                    eig = np.linalg.eigvals(aa - bb @ gain)
                    radius = float(np.max(np.abs(eig)))
                    env.reset(seed=42)
                    env.data.qpos[2] = nominal_z
                    mujoco.mj_forward(env.model, env.data)
                    com_z = float(env.data.subtree_com[env.ball, 2])
                    roll_inertia = inertia_about_roll_axis(env)
                    trial_rows = []
                    for angle, roll_deg, yaw_deg, phase in scenarios_list:
                        trial = run_trial(env, gain, nominal_z, roll_deg, yaw_deg)
                        row = {
                            "candidate": candidate_index,
                            "ball_mass_g": masses["ball_geom"],
                            "leg_mass_g": masses["leg_geom"],
                            "roll_axis_mass_g": AXIS_MASS_G,
                            "upper_support_mass_g": masses["upper_support_geom"],
                            "upper_mass_g": masses["upper_geom"],
                            "total_mass_g": total_g,
                            "com_z_m": com_z,
                            "roll_inertia_kg_m2": roll_inertia,
                            "linearize_ok": True,
                            "lqr_ok": True,
                            "closed_loop_spectral_radius": radius,
                            "stability_margin": 1.0 - radius,
                            "closed_loop_eigenvalues": json.dumps(
                                [[float(v.real), float(v.imag)] for v in eig]),
                            "constraint_violation_reference_only": constraint_violation,
                            "initial_tilt_abs_deg": angle,
                            "initial_roll_deg": roll_deg,
                            "initial_yaw_deg": yaw_deg,
                            "phase_case": phase,
                            **trial,
                        }
                        trial_rows.append(row)
                    rates = {}
                    for angle in (2.0, 3.0, 4.0, 5.0):
                        band = [r for r in trial_rows
                                if r["initial_tilt_abs_deg"] == angle]
                        rates["completion_rate_{}deg".format(int(angle))] = float(
                            np.mean([r["completed"] for r in band]))
                        rates["saturation_rate_{}deg".format(int(angle))] = float(
                            np.mean([r["saturation_ratio"] for r in band]))
                    four_corners = [r for r in trial_rows
                                    if r["initial_tilt_abs_deg"] == 4.0
                                and r["phase_case"] in ("same_phase", "opposite_phase")]
                    five_corners = [r for r in trial_rows
                                    if r["initial_tilt_abs_deg"] == 5.0]
                    roll_pairs = {}
                    for angle in (2.0, 3.0, 4.0):
                        plus = next(r for r in trial_rows if r["initial_tilt_abs_deg"] == angle
                                    and r["initial_roll_deg"] == ROLL_TILT_DEG
                                    and r["initial_yaw_deg"] == 0.0)
                        minus = next(r for r in trial_rows if r["initial_tilt_abs_deg"] == angle
                                     and r["initial_roll_deg"] == -ROLL_TILT_DEG
                                     and r["initial_yaw_deg"] == 0.0)
                        roll_pairs[str(int(angle))] = {
                            "final_pose_abs_sum_deg": abs(
                                plus["final_ball_roll_deg"] + minus["final_ball_roll_deg"]),
                            "steady_action_abs_sum": abs(
                                plus["steady_action_mean"] + minus["steady_action_mean"]),
                        }
                    complete4 = float(np.mean([r["completed"] for r in four_corners]))
                    sat4 = float(np.mean([r["saturation_ratio"] for r in four_corners]))
                    complete5 = float(np.mean([r["completed"] for r in five_corners]))
                    sat5 = float(np.mean([r["saturation_ratio"] for r in five_corners]))
                    vib = [r["ball_roll_std_deg"] for r in trial_rows
                           if r["initial_tilt_abs_deg"] == 5.0 and r["ball_roll_std_deg"] is not None]
                    score = (100.0 * complete5 + 30.0 * rates["completion_rate_4deg"]
                             + 10.0 * rates["completion_rate_3deg"] - 30.0 * sat5
                             - (float(np.mean(vib)) if vib else 100.0)
                             - (2.0 if masses["upper_support_geom"] <= 7.5 else 0.0)
                             - (2.0 if masses["upper_geom"] <= 1e-9 else 0.0))
                    summary = {
                        "candidate": candidate_index,
                        "masses_g": {**masses, "roll_axis_geom": AXIS_MASS_G},
                        "total_mass_g": total_g,
                        "com_z_m": com_z,
                        "roll_inertia_kg_m2": roll_inertia,
                        "linearize_ok": True,
                        "lqr_ok": True,
                        "gain_augmented": gain.tolist(),
                        "closed_loop_spectral_radius": radius,
                        "stability_margin": 1.0 - radius,
                        "constraint_violation_reference_only": constraint_violation,
                        **rates,
                        "corner4_completion_rate": complete4,
                        "corner4_saturation_ratio_mean": sat4,
                        "roll03_yaw5_completion_rate": complete5,
                        "roll03_yaw5_saturation_ratio_mean": sat5,
                        "max_abs_normalized_action": max(
                            r["max_abs_normalized_action"] for r in trial_rows),
                        "max_abs_control_target_rad": max(
                            r["max_abs_control_target_rad"] for r in trial_rows),
                        "max_abs_actuator_force": max(
                            r["max_abs_actuator_force"] for r in trial_rows),
                        "actuator_force_saturation_ratio_mean": float(np.mean(
                            [r["actuator_force_saturation_ratio"] for r in trial_rows])),
                        "shortest_termination_step": min(
                            [r["steps_completed"] for r in trial_rows
                             if not r["completed"]], default=STEPS),
                        "roll_sign_symmetry": roll_pairs,
                        "score": score,
                        "trials": trial_rows,
                    }
                    summaries.append(summary)
                    all_rows.extend(trial_rows)
                    print("candidate {}/{} total={:.1f}g rate5={:.2f} sat5={:.3f} max|u|={:.3f}".format(
                        candidate_index, len(candidates), total_g, complete5, sat5,
                        summary["max_abs_normalized_action"]), flush=True)
                finally:
                    env.close()
        except Exception as exc:
            summaries.append({"candidate": candidate_index, "masses_g": masses,
                              "total_mass_g": total_g, "linearize_ok": False,
                              "lqr_ok": False, "error": str(exc), "score": -1e9})
            print("candidate {}/{} failed: {}".format(candidate_index,
                  len(candidates), exc), flush=True)
            traceback.print_exc()

    fields = list(all_rows[0].keys()) if all_rows else ["candidate", "error"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    ranked = sorted(summaries, key=lambda item: item.get("score", -1e9), reverse=True)
    args.top_json.parent.mkdir(parents=True, exist_ok=True)
    args.top_json.write_text(json.dumps({
        "conditions": {"base_xml": str(BASE_XML), "candidate_count": len(candidates),
                       "minimum_masses_g": lower_bounds,
                       "focus_center_masses_g": focus_center,
                       "roll_tilt_deg": ROLL_TILT_DEG,
                       "yaw_magnitudes_deg": [2.0, 3.0, 4.0, 5.0],
                       "scenario_count_per_candidate": len(scenarios_list),
                       "upper_support_length_m": args.upper_support_length_m,
                       "upper_support_center_z_m": args.upper_support_center_z_m,
                       "input_limits": {
                           "normalized_action": [-1.0, 1.0],
                           "normalized_action_near_saturation_threshold": 0.95,
                           "actuator_force_range_n": [-0.49, 0.49],
                           "actuator_force_near_saturation_threshold_n": 0.95 * 0.49,
                           "control_target_range_rad": [-1.3963, 1.3963],
                       },
                       "steps_per_trial": STEPS, "control_period_s": CONTROL_DT,
                       "observation_delay_s": CONTROL_DT * DELAY_STEPS,
                       "delay_steps": DELAY_STEPS, "lqr_parameters": LQR_PARAMETERS,
                       "actuator_kp": 0.655, "actuator_kv": 0.012,
                       "force_range": [-0.49, 0.49],
                       "control_range": [-1.3963, 1.3963]},
        "ranking": ranked[:10], "all_candidate_summaries": [
            {k: v for k, v in item.items() if k != "trials"} for item in ranked]},
        indent=2), encoding="utf-8")
    print("CSV: {}".format(args.output))
    print("Top gains JSON: {}".format(args.top_json))


if __name__ == "__main__":
    main()
