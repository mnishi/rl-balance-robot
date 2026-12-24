"""Single-axis simulation and LQR helpers for recovery mass search."""

import math
from collections import deque
from pathlib import Path
import sys

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from balance_env import BalanceEnv


def orientation(data):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, data.qpos[3:7])
    return matrix.reshape(3, 3)


def read_state(env, data):
    rotation = orientation(data)
    foot_roll = math.atan2(rotation[2, 1], rotation[2, 2])
    angular_velocity_world = rotation @ data.qvel[3:6]
    return np.array([
        foot_roll,
        data.qpos[env.roll_qpos],
        data.qvel[1],
        angular_velocity_world[0],
        data.qvel[env.roll_dof],
    ])


def linearize(env):
    model = env.model
    equilibrium = mujoco.MjData(model)
    for _ in range(1000):
        mujoco.mj_step(model, equilibrium)

    def transition(state, control):
        data = mujoco.MjData(model)
        data.qpos[:] = equilibrium.qpos
        data.qvel[:] = equilibrium.qvel
        mujoco.mju_euler2Quat(data.qpos[3:7], np.array([state[0], 0., 0.]), "xyz")
        data.qpos[env.roll_qpos] = state[1]
        data.qvel[1] = state[2]
        data.qvel[3:6] = orientation(data).T @ np.array([state[3], 0., 0.])
        data.qvel[env.roll_dof] = state[4]
        data.ctrl[env.roll_motor] = control
        mujoco.mj_step(model, data, nstep=env.frame_skip)
        return read_state(env, data)

    eps = 1e-5
    zero = np.zeros(5)
    a = np.column_stack([(transition(eps * e, 0.) - transition(-eps * e, 0.)) / (2 * eps)
                         for e in np.eye(5)])
    b = ((transition(zero, eps) - transition(zero, -eps)) / (2 * eps)).reshape(5, 1)
    return a, b, equilibrium.qpos[2]


def lqr(a, b, parameters):
    tilt_scale, joint_scale, speed_scale, angular_scale, effort_scale = parameters
    q = np.diag(1 / np.array([tilt_scale, joint_scale, speed_scale,
                              angular_scale, speed_scale]) ** 2)
    r = np.array([[1 / effort_scale**2]])
    p = q.copy()
    for _ in range(3000):
        gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        next_p = q + a.T @ p @ (a - b @ gain)
        next_p = (next_p + next_p.T) / 2
        if np.linalg.norm(next_p - p) < 1e-9 * np.linalg.norm(p):
            return gain
        p = next_p
    raise ValueError("LQR iteration did not converge")


def delayed_augmented_system(a, b, delay_steps, input_scale=1.0):
    """Build x-delay and input-history dynamics for normalized controller inputs.

    The augmented state is [x_(k-d), u_(k-d), ..., u_(k-1)]. The input
    matrix maps the current normalized action into the newest history slot.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("a must be a square matrix")
    if b.ndim != 2 or b.shape[0] != a.shape[0]:
        raise ValueError("b must have the same row count as a")
    if not isinstance(delay_steps, (int, np.integer)) or delay_steps < 0:
        raise ValueError("delay_steps must be a nonnegative integer")
    if not np.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("input_scale must be finite and positive")

    state_dim, input_dim = b.shape
    augmented_dim = state_dim + delay_steps * input_dim
    a_aug = np.zeros((augmented_dim, augmented_dim), dtype=float)
    b_aug = np.zeros((augmented_dim, input_dim), dtype=float)
    a_aug[:state_dim, :state_dim] = a
    if delay_steps == 0:
        b_aug[:, :] = b * input_scale
        assert a_aug.shape == a.shape and b_aug.shape == b.shape
        return a_aug, b_aug
    a_aug[:state_dim, state_dim:state_dim + input_dim] = b * input_scale
    for history_index in range(delay_steps - 1):
        row = state_dim + history_index * input_dim
        col = row + input_dim
        a_aug[row:row + input_dim, col:col + input_dim] = np.eye(input_dim)
    b_aug[-input_dim:, :] = np.eye(input_dim)

    assert a_aug.shape == (state_dim + delay_steps * input_dim,) * 2
    assert b_aug.shape == (state_dim + delay_steps * input_dim, input_dim)
    return a_aug, b_aug


def lqr_augmented(a, b, parameters, delay_steps, *, history_weight=0.0,
                  action_scale=None):
    """Design LQR feedback for delayed state and normalized action history."""
    if not np.isfinite(history_weight) or history_weight < 0:
        raise ValueError("history_weight must be finite and nonnegative")
    if action_scale is None:
        action_scale = np.deg2rad(80.0)
    a_aug, b_aug = delayed_augmented_system(a, b, delay_steps, action_scale)
    tilt_scale, joint_scale, speed_scale, angular_scale, effort_scale = parameters
    q_state = np.diag(1 / np.array([
        tilt_scale, joint_scale, speed_scale, angular_scale, speed_scale
    ]) ** 2)
    input_dim = b.shape[1]
    q_aug = np.zeros_like(a_aug)
    q_aug[:q_state.shape[0], :q_state.shape[1]] = q_state
    q_aug[q_state.shape[0]:, q_state.shape[1]:] = (
        history_weight * np.eye(a_aug.shape[0] - q_state.shape[0])
    )
    # The legacy LQR penalizes physical target-angle input. Here the control
    # variable is normalized action, so convert R by the square of its scale.
    r = np.eye(input_dim) * action_scale**2 / effort_scale**2

    p = q_aug.copy()
    for _ in range(5000):
        gain = np.linalg.solve(r + b_aug.T @ p @ b_aug, b_aug.T @ p @ a_aug)
        next_p = q_aug + a_aug.T @ p @ (a_aug - b_aug @ gain)
        next_p = (next_p + next_p.T) / 2
        if np.linalg.norm(next_p - p) < 1e-9 * max(1.0, np.linalg.norm(p)):
            if gain.shape != (input_dim, a_aug.shape[0]):
                raise AssertionError("augmented LQR gain has an invalid shape")
            return gain
        p = next_p
    raise ValueError("Augmented LQR iteration did not converge")


def rollout(env, tilt_deg, gain, nominal_z, limit=None, *, delay_mode="legacy"):
    if delay_mode not in ("legacy", "augmented"):
        raise ValueError("delay_mode must be 'legacy' or 'augmented'")
    env.reset(seed=42)
    env.data.qpos[2] = nominal_z
    mujoco.mju_euler2Quat(env.data.qpos[3:7], np.array([np.deg2rad(tilt_deg), 0., 0.]), "xyz")
    mujoco.mj_forward(env.model, env.data)
    env.initial_ball_xy = env.data.xpos[env.ball, :2].copy()
    delay_steps = env.observation_delay_steps
    reset_observation = env.get_obs().copy()
    env.observation_history = [reset_observation.copy() for _ in range(delay_steps + 1)]
    env.previous_upper_tip_xy = env.get_upper_tip_position()[:2].copy()
    observed_states = deque(
        (read_state(env, env.data).copy() for _ in range(delay_steps + 1)),
        maxlen=delay_steps + 1,
    )
    action_history = deque((0.0 for _ in range(delay_steps)), maxlen=delay_steps)
    max_steps = env.max_steps if limit is None else limit
    for step in range(1, max_steps + 1):
        observed_states.append(read_state(env, env.data).copy())
        delayed_state = observed_states[0]
        if delay_mode == "augmented":
            augmented_state = np.concatenate((delayed_state, np.asarray(action_history)))
            action = float(np.clip(-(gain @ augmented_state)[0], -1.0, 1.0))
        else:
            action = float(np.clip(-(gain @ delayed_state)[0] / env.max_angle, -1., 1.))
        _, _, terminated, truncated, _ = env.step(np.array([action]))
        action_history.append(action)
        reasons = termination_reasons(env)
        if reasons or terminated:
            return step, False
        if truncated:
            return step, True
    # A shortened screening trial only means the candidate survived the screen.
    return max_steps, limit is not None and not termination_reasons(env)


def termination_reasons(env):
    data = env.data
    com_y = data.subtree_com[env.ball, 1]
    contact_y = data.xpos[env.ball, 1]
    foot_up = data.xmat[env.foot].reshape(3, 3)[2, 2]
    upper_rotation = data.geom_xmat[env.upper_geom].reshape(3, 3)
    upper_tip_height = (data.geom_xpos[env.upper_geom]
                        + upper_rotation[:, 2] * env.model.geom_size[env.upper_geom, 1])[2]
    travel = np.linalg.norm(data.xpos[env.ball, :2] - env.initial_ball_xy)
    reasons = []
    if abs(com_y - contact_y) > 0.05:
        reasons.append("COM offset > 0.05 m")
    if foot_up < np.cos(np.deg2rad(80.0)):
        reasons.append("foot tilt > 80 deg")
    if upper_tip_height <= 0.05:
        reasons.append("upper weight tip height <= 0.05 m")
    if travel > 0.03:
        reasons.append("ball travel > 0.03 m")
    return reasons
