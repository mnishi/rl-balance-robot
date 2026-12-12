from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


class BalanceEnv(gym.Env):
    """Two-axis balance environment with pitch and roll position targets."""

    # cp/cv each expand to world X/Y, followed by pitch and roll angles.
    # This preserves the original six-value default model input ordering.
    DEFAULT_OBSERVATION = ("cp", "cv", "pp", "rp")
    DEFAULT_INITIAL_ROLL_RANGE = 0.08
    DEFAULT_INITIAL_PITCH_RANGE = 0.08
    DEFAULT_COM_PROGRESS_SCALE = 0.05
    OBSERVATION_FIELDS = {
        "cp": "COM X/Y offset",
        "cv": "COM X/Y offset velocity",
        "ca": "COM X/Y offset acceleration",
        "pp": "pitch angle",
        "pv": "pitch angular velocity",
        "pa": "pitch angular acceleration",
        "rp": "roll angle",
        "rv": "roll angular velocity",
        "ra": "roll angular acceleration",
    }

    def __init__(
        self,
        observation=DEFAULT_OBSERVATION,
        *,
        initial_roll_range=DEFAULT_INITIAL_ROLL_RANGE,
        initial_roll_min=0.0,
        initial_pitch_range=DEFAULT_INITIAL_PITCH_RANGE,
        initial_pitch_min=0.0,
        com_progress_scale=DEFAULT_COM_PROGRESS_SCALE,
    ):
        super().__init__()
        self.observation = tuple(observation)
        if not self.observation or any(name not in self.OBSERVATION_FIELDS for name in self.observation):
            raise ValueError(f"Invalid observation fields: {self.observation}")
        if not np.isfinite(com_progress_scale) or com_progress_scale <= 0:
            raise ValueError("com_progress_scale must be finite and positive")
        self.initial_roll_range = initial_roll_range
        self.initial_roll_min = initial_roll_min
        self.initial_pitch_range = initial_pitch_range
        self.initial_pitch_min = initial_pitch_min
        self.com_progress_scale = float(com_progress_scale)
        self.model = mujoco.MjModel.from_xml_path("balance.xml")
        self.data = mujoco.MjData(self.model)

        self.ball = self._id(mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.foot = self._id(mujoco.mjtObj.mjOBJ_BODY, "foot")
        self.upper_body = self._id(mujoco.mjtObj.mjOBJ_BODY, "upper_body")

        pitch_joint = self._id(mujoco.mjtObj.mjOBJ_JOINT, "pitch")
        roll_joint = self._id(mujoco.mjtObj.mjOBJ_JOINT, "roll")
        self.pitch_motor = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "pitch_motor")
        self.roll_motor = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "roll_motor")
        self.pitch_qpos = self.model.jnt_qposadr[pitch_joint]
        self.roll_qpos = self.model.jnt_qposadr[roll_joint]
        self.pitch_dof = self.model.jnt_dofadr[pitch_joint]
        self.roll_dof = self.model.jnt_dofadr[roll_joint]

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(sum(2 if name in ("cp", "cv", "ca") else 1 for name in self.observation),),
            dtype=np.float32,
        )

        self.max_angle = np.deg2rad(80.0)
        self.frame_skip = 5
        self.max_steps = 2000
        self.steps = 0
        self.contact_radius = 0.02
        self.total_mass = self.model.body_subtreemass[self.ball]
        self.gravity_force = self.total_mass * self.model.opt.gravity
        self.com_progress_weight = 100.0
        self.prev_com_offset = None
        self.prev_com_velocity = None
        self.initial_ball_xy = None

    def _id(self, object_type, name):
        object_id = mujoco.mj_name2id(self.model, object_type, name)
        if object_id < 0:
            raise ValueError(f"balance.xml is missing required {object_type.name}: {name}")
        return object_id

    @classmethod
    def add_observation_argument(cls, parser):
        parser.add_argument(
            "--observation",
            nargs="+",
            choices=tuple(cls.OBSERVATION_FIELDS),
            default=cls.DEFAULT_OBSERVATION,
            help="Observation fields in input order (default: cp cv pp rp; cp/cv/ca each contain X and Y)",
        )

    def check_model_observation(self, model):
        model_observation = getattr(model, "observation_fields", self.DEFAULT_OBSERVATION)
        if tuple(model_observation) != self.observation:
            raise ValueError(
                f"Observation mismatch: model={model_observation}, "
                f"environment={self.observation}"
            )

    @classmethod
    def default_model_path(cls, observation):
        tag = format(cls.DEFAULT_COM_PROGRESS_SCALE, ".12g").replace(".", "p").replace("-", "m")
        path = f"balance_ppo_{'_'.join(observation)}_cps{tag}.zip"
        legacy_paths = (f"balance_ppo_{'_'.join(observation)}.zip", "balance_ppo.zip")
        if not Path(path).exists():
            for legacy_path in legacy_paths:
                if tuple(observation) == cls.DEFAULT_OBSERVATION and Path(legacy_path).exists():
                    return legacy_path
        return path

    def get_contact_point(self):
        return self.data.xpos[self.ball] + np.array([0.0, 0.0, -self.contact_radius])

    def _measure_observation(self):
        com_position = self.data.subtree_com[self.ball]
        contact_point = self.get_contact_point()
        com_offset = com_position[:2] - contact_point[:2]
        dt = self.model.opt.timestep * self.frame_skip
        if self.prev_com_offset is None:
            com_velocity = np.zeros(2, dtype=np.float64)
        else:
            com_velocity = (com_offset - self.prev_com_offset) / dt
        if self.prev_com_velocity is None or self.steps == 0:
            com_acceleration = np.zeros(2, dtype=np.float64)
        else:
            com_acceleration = (com_velocity - self.prev_com_velocity) / dt

        values = {
            "cp_x": float(np.float32(com_offset[0])),
            "cp_y": float(np.float32(com_offset[1])),
            "cv_x": float(np.float32(com_velocity[0])),
            "cv_y": float(np.float32(com_velocity[1])),
            "ca_x": float(np.float32(com_acceleration[0])),
            "ca_y": float(np.float32(com_acceleration[1])),
            "pp": float(np.float32(self.data.qpos[self.pitch_qpos])),
            "pv": float(np.float32(self.data.qvel[self.pitch_dof])),
            "pa": float(np.float32(self.data.qacc[self.pitch_dof])),
            "rp": float(np.float32(self.data.qpos[self.roll_qpos])),
            "rv": float(np.float32(self.data.qvel[self.roll_dof])),
            "ra": float(np.float32(self.data.qacc[self.roll_dof])),
            "ball_yaw_rate": self.get_ball_angular_velocity()[2],
        }
        self.prev_com_offset = com_offset.copy()
        self.prev_com_velocity = com_velocity.copy() if self.steps > 0 else None
        return values

    def _observation_vector(self, values):
        parts = []
        for name in self.observation:
            if name in ("cp", "cv", "ca"):
                parts.extend((values[f"{name}_x"], values[f"{name}_y"]))
            else:
                parts.append(values[name])
        return np.asarray(parts, dtype=np.float32)

    def get_obs(self):
        return self._observation_vector(self._measure_observation())

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        if self.initial_roll_min == 0:
            roll = self.np_random.uniform(-self.initial_roll_range, self.initial_roll_range)
        else:
            magnitude = self.np_random.uniform(self.initial_roll_min, self.initial_roll_range)
            roll = magnitude if self.np_random.integers(2) else -magnitude
        if self.initial_pitch_min == 0:
            pitch = self.np_random.uniform(-self.initial_pitch_range, self.initial_pitch_range)
        else:
            magnitude = self.np_random.uniform(self.initial_pitch_min, self.initial_pitch_range)
            pitch = magnitude if self.np_random.integers(2) else -magnitude
        self.data.qpos[self.pitch_qpos] = pitch
        self.data.qpos[self.roll_qpos] = roll
        self.data.ctrl[self.pitch_motor] = 0.0
        self.data.ctrl[self.roll_motor] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.initial_ball_xy = self.data.xpos[self.ball][:2].copy()
        self.steps = 0
        self.prev_com_offset = None
        self.prev_com_velocity = None
        values = self._measure_observation()
        return self._observation_vector(values), {"measurements": values}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.data.ctrl[self.pitch_motor] = float(action[0]) * self.max_angle
        self.data.ctrl[self.roll_motor] = float(action[1]) * self.max_angle

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        previous_com_offset = self.prev_com_offset.copy()
        values = self._measure_observation()
        obs = self._observation_vector(values)
        com_position = self.data.subtree_com[self.ball]
        contact_point = self.get_contact_point()
        com_offset_vector = com_position[:2] - contact_point[:2]
        com_offset = float(np.linalg.norm(com_offset_vector))

        gravity_torque = np.cross(com_position - contact_point, self.gravity_force)
        torque_magnitude = float(np.linalg.norm(gravity_torque[:2]))
        torque_reward = 1.0 / (1.0 + torque_magnitude / 0.01)

        angular_momentum = self.get_total_angular_momentum(contact_point)
        momentum_magnitude = float(np.linalg.norm(angular_momentum[:2]))
        momentum_reward = 1.0 / (1.0 + (momentum_magnitude / 0.001) ** 2)
        ball_yaw_rate = values["ball_yaw_rate"]

        previous_distance = float(np.linalg.norm(previous_com_offset))
        com_progress = previous_distance - com_offset
        com_progress_reward = torque_reward**2 * self.com_progress_weight * np.clip(
            com_progress / self.com_progress_scale, -1.0, 1.0
        )
        reward = max(0.0, torque_reward * momentum_reward + com_progress_reward)

        upper_height = float(self.data.xpos[self.upper_body][2])
        foot_up = float(self.data.xmat[self.foot].reshape(3, 3)[2, 2])
        travel_distance = float(np.linalg.norm(self.data.xpos[self.ball][:2] - self.initial_ball_xy))
        terminated = bool(
            com_offset > 0.05
            or foot_up < np.cos(np.deg2rad(80.0))
            or upper_height <= 0.05
            or travel_distance > 0.03
        )
        truncated = bool(self.steps >= self.max_steps)
        return obs, float(reward), terminated, truncated, {
            "measurements": values,
            "com_offset": com_offset,
            "com_progress_reward": float(com_progress_reward),
            "gravity_torque": gravity_torque.copy(),
            "angular_momentum": angular_momentum.copy(),
            "torque_reward": float(torque_reward),
            "momentum_reward": float(momentum_reward),
            "ball_yaw_rate": float(ball_yaw_rate),
        }

    def get_ball_angular_velocity(self):
        velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.ball,
            velocity,
            0,
        )
        return velocity[:3]

    def get_total_angular_momentum(self, contact_point):
        total_momentum = np.zeros(3, dtype=np.float64)
        for body_id in range(1, self.model.nbody):
            mass = self.model.body_mass[body_id]
            if mass <= 0.0:
                continue
            com = self.data.xipos[body_id]
            velocity = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0
            )
            angular_velocity = velocity[:3]
            linear_velocity = velocity[3:]
            body_origin = self.data.xpos[body_id]
            com_velocity = linear_velocity + np.cross(angular_velocity, com - body_origin)
            rotation = self.data.ximat[body_id].reshape(3, 3)
            inertia_world = rotation @ np.diag(self.model.body_inertia[body_id]) @ rotation.T
            rotational_momentum = inertia_world @ angular_velocity
            orbital_momentum = np.cross(com - contact_point, mass * com_velocity)
            total_momentum += rotational_momentum + orbital_momentum
        return total_momentum

    def close(self):
        pass
