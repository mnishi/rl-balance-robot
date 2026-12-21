from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


class BalanceEnv(gym.Env):
    DEFAULT_OBSERVATION = ("cp", "cv", "rp")
    DEFAULT_INITIAL_ROLL_RANGE = 0.08
    DEFAULT_INITIAL_YAW_RANGE = 0.0
    DEFAULT_COM_PROGRESS_SCALE = 0.05
    DEFAULT_OBSERVATION_DELAY = 0.02
    OBSERVATION_FIELDS = {
        "cp": "com_y",
        "cv": "com_vy",
        "ca": "com_ay",
        "rp": "roll",
        "rv": "roll_velocity",
        "ra": "roll_acceleration",
    }

    def __init__(
        self, observation=DEFAULT_OBSERVATION, *,
        initial_roll_range=DEFAULT_INITIAL_ROLL_RANGE, initial_roll_min=0.0,
        initial_yaw_range=DEFAULT_INITIAL_YAW_RANGE,
        com_progress_scale=DEFAULT_COM_PROGRESS_SCALE,
        observation_delay=DEFAULT_OBSERVATION_DELAY,
    ):
        super().__init__()

        self.observation = tuple(observation)
        if not self.observation or any(name not in self.OBSERVATION_FIELDS for name in self.observation):
            raise ValueError(f"Invalid observation fields: {self.observation}")
        if not np.isfinite(com_progress_scale) or com_progress_scale <= 0:
            raise ValueError("com_progress_scale must be finite and positive")
        if not np.isfinite(observation_delay) or observation_delay < 0:
            raise ValueError("observation_delay must be finite and nonnegative")
        self.initial_roll_range = initial_roll_range
        self.initial_roll_min = initial_roll_min
        if not np.isfinite(initial_yaw_range) or initial_yaw_range < 0:
            raise ValueError("initial_yaw_range must be finite and nonnegative")
        self.initial_yaw_range = float(initial_yaw_range)
        self.com_progress_scale = float(com_progress_scale)
        self.observation_delay = float(observation_delay)
        self.model = mujoco.MjModel.from_xml_path("balance.xml")
        self.data = mujoco.MjData(self.model)

        # Body IDs
        self.ball = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "ball"
        )

        # Foot body ID
        self.foot = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "foot"
        )

        # Upper body ID
        self.upper_body = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "upper_body"
        )
        self.upper_geom = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "upper_geom"
        )

        # Joint ID
        roll_joint = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "roll"
        )
        ball_free_joint = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free"
        )

        # Actuator ID
        self.roll_motor = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "roll_motor"
        )

        # Joint addresses
        self.roll_qpos = self.model.jnt_qposadr[roll_joint]
        self.roll_dof = self.model.jnt_dofadr[roll_joint]
        self.ball_quat_qpos = self.model.jnt_qposadr[ball_free_joint] + 3

        # Action: Roll target angle
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.observation),),
            dtype=np.float32
        )

        # Simulation settings
        self.max_angle = np.deg2rad(80.0)
        self.frame_skip = 5
        self.observation_delay_steps = int(round(
            self.observation_delay / (self.model.opt.timestep * self.frame_skip)
        ))
        if not np.isclose(
            self.observation_delay,
            self.observation_delay_steps * self.model.opt.timestep * self.frame_skip,
            atol=1e-12,
            rtol=0.0,
        ):
            raise ValueError("observation_delay must be a multiple of the control period")
        self.observation_history = []
        self.max_steps = 2000
        self.steps = 0

        # Cylinder radius
        self.contact_radius = 0.02

        # Gravity settings
        self.total_mass = self.model.body_subtreemass[self.ball]

        self.gravity_force = (
            self.total_mass * self.model.opt.gravity
        )

        self.prev_com_offset = None
        self.prev_com_velocity = None
        
        # Initial ground-contact body position in world coordinates
        self.initial_ball_xy = None

        self.com_progress_weight = 100.0

    @classmethod
    def add_observation_argument(cls, parser):
        parser.add_argument(
            "--observation", nargs="+", choices=tuple(cls.OBSERVATION_FIELDS),
            default=cls.DEFAULT_OBSERVATION,
            help="Observation fields in input order (default: cp cv rp)",
        )

    @classmethod
    def add_delay_argument(cls, parser):
        parser.add_argument("--observation-delay", type=float, default=cls.DEFAULT_OBSERVATION_DELAY,
                            metavar="SECONDS", help="Observation delay in seconds (default: 0.02)")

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
        # Approximate the cylinder contact point.
        # This assumes the cylinder remains approximately horizontal.
        ball_position = self.data.xpos[self.ball]

        return ball_position + np.array([
            0.0,
            0.0,
            -self.contact_radius
        ])

    def _measure_observation(self):
        com_position = self.data.subtree_com[self.ball]
        contact_point = self.get_contact_point()

        # COM offset along the controlled direction
        com_offset = (
            com_position[1] - contact_point[1]
        )

        # COM offset velocity
        dt = self.model.opt.timestep * self.frame_skip
        if self.prev_com_offset is None:
            com_velocity = 0.0
        else:
            com_velocity = (
                com_offset - self.prev_com_offset
            ) / dt

        self.prev_com_offset = float(com_offset)
        com_acceleration = 0.0
        if self.prev_com_velocity is not None:
            com_acceleration = (com_velocity - self.prev_com_velocity) / dt
        # The reset observation has no finite-difference velocity sample.
        self.prev_com_velocity = com_velocity if self.steps > 0 else None

        # Roll joint angle
        roll = self.data.qpos[self.roll_qpos]

        values = {
            "cp": com_offset,
            "cv": com_velocity,
            "ca": com_acceleration,
            "rp": roll,
            "rv": self.data.qvel[self.roll_dof],
            "ra": self.data.qacc[self.roll_dof],
        }
        return {name: float(np.float32(value)) for name, value in values.items()}

    def _observation_vector(self, values):
        return np.array([values[name] for name in self.observation], dtype=np.float32)

    def get_obs(self):
        return self._observation_vector(self._measure_observation())

    def _delayed_observation(self, values):
        current = self._observation_vector(values)
        self.observation_history.append(current)
        index = max(0, len(self.observation_history) - 1 - self.observation_delay_steps)
        return self.observation_history[index].copy()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(
            self.model,
            self.data
        )

        # Randomize initial roll joint angle
        if self.initial_roll_min == 0:
            initial_roll = self.np_random.uniform(-self.initial_roll_range, self.initial_roll_range)
        else:
            magnitude = self.np_random.uniform(self.initial_roll_min, self.initial_roll_range)
            initial_roll = magnitude if self.np_random.integers(2) else -magnitude
        self.data.qpos[self.roll_qpos] = initial_roll

        initial_yaw = self.np_random.uniform(-self.initial_yaw_range, self.initial_yaw_range)
        mujoco.mju_euler2Quat(
            self.data.qpos[self.ball_quat_qpos:self.ball_quat_qpos + 4],
            np.array([0.0, 0.0, initial_yaw]),
            "xyz",
        )

        # Reset actuator target
        self.data.ctrl[self.roll_motor] = 0.0

        mujoco.mj_forward(
            self.model,
            self.data
        )

        # Save the initial XY position in world coordinates
        self.initial_ball_xy = self.data.xpos[self.ball][:2].copy()

        self.steps = 0
        self.prev_com_offset = None
        self.prev_com_velocity = None
        self.observation_history = []

        values = self._measure_observation()
        obs = self._delayed_observation(values)
        return obs, {"measurements": values}

    def step(self, action):
        action = np.clip(
            np.asarray(action, dtype=np.float32),
            -1.0,
            1.0
        )

        # Convert normalized action to roll target angle
        self.data.ctrl[self.roll_motor] = (
            float(action[0]) * self.max_angle
        )

        # Advance simulation
        for _ in range(self.frame_skip):
            mujoco.mj_step(
                self.model,
                self.data
            )

        self.steps += 1

        previous_com_offset = self.prev_com_offset
        values = self._measure_observation()
        obs = self._delayed_observation(values)

        com_position = self.data.subtree_com[self.ball]
        contact_point = self.get_contact_point()

        # Gravity torque around the contact point
        gravity_torque = np.cross(
            com_position - contact_point,
            self.gravity_force
        )

        # Only evaluate torque around the Roll axis
        torque_magnitude = abs(gravity_torque[0])

        torque_scale = 0.01

        torque_reward = 1.0 / (
            1.0 + torque_magnitude / torque_scale
        )

        # Total angular momentum around the contact point
        angular_momentum = (
            self.get_total_angular_momentum(contact_point)
        )

        # Only evaluate angular momentum around the Roll axis
        momentum_magnitude = abs(angular_momentum[0])

        momentum_scale = 0.001

        momentum_reward = 1.0 / (
            1.0 +
            (momentum_magnitude / momentum_scale) ** 2
        )

        # Reward movement toward the contact point along Y.
        com_offset = abs(com_position[1] - contact_point[1])
        com_progress = abs(previous_com_offset) - com_offset
        com_progress_reward = torque_reward ** 2 * self.com_progress_weight * np.clip(
            com_progress / self.com_progress_scale, -1.0, 1.0
        )
        reward = max(0.0, torque_reward * momentum_reward + com_progress_reward)

        # Height of the upper weight's top endpoint above the ground.
        upper_geom_rotation = self.data.geom_xmat[self.upper_geom].reshape(3, 3)
        upper_tip = (
            self.data.geom_xpos[self.upper_geom]
            + upper_geom_rotation[:, 2] * self.model.geom_size[self.upper_geom, 1]
        )
        upper_tip_height = upper_tip[2]
        
        # Foot tilt angle
        foot_rotation = self.data.xmat[self.foot].reshape(3, 3)
        foot_up = foot_rotation[2, 2]
        
        # Calculate horizontal displacement from the initial position
        ball_xy = self.data.xpos[self.ball][:2]
        
        travel_distance = np.linalg.norm(
            ball_xy - self.initial_ball_xy
        )
        
        # Terminate if:
        # - COM offset exceeds 5 cm
        # - Foot tilts more than 80 degrees
        # - Upper weight tip height falls to 5 cm or below
        # - Robot moves more than 3 cm from its initial position
        terminated = bool(
            com_offset > 0.05
            or foot_up < np.cos(np.deg2rad(80.0))
            or upper_tip_height <= 0.05
            or travel_distance > 0.03
        )       

        truncated = bool(
            self.steps >= self.max_steps
        )

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            {
                "measurements": values,
                "com_progress_reward": float(com_progress_reward),
            }
        )

    def get_total_angular_momentum(self, contact_point):
        total_momentum = np.zeros(
            3,
            dtype=np.float64
        )

        for body_id in range(1, self.model.nbody):
            mass = self.model.body_mass[body_id]

            if mass <= 0.0:
                continue

            com = self.data.xipos[body_id]

            velocity = np.zeros(
                6,
                dtype=np.float64
            )

            # Get world-frame spatial velocity
            mujoco.mj_objectVelocity(
                self.model,
                self.data,
                mujoco.mjtObj.mjOBJ_BODY,
                body_id,
                velocity,
                0
            )

            angular_velocity = velocity[:3]
            linear_velocity = velocity[3:]

            # Convert velocity at the body origin to COM velocity
            body_origin = self.data.xpos[body_id]

            com_velocity = (
                linear_velocity +
                np.cross(
                    angular_velocity,
                    com - body_origin
                )
            )

            # Body inertia in world coordinates
            rotation = (
                self.data.ximat[body_id].reshape(3, 3)
            )

            inertia_world = (
                rotation
                @ np.diag(self.model.body_inertia[body_id])
                @ rotation.T
            )

            rotational_momentum = (
                inertia_world @ angular_velocity
            )

            # Orbital angular momentum
            r = com - contact_point

            orbital_momentum = np.cross(
                r,
                mass * com_velocity
            )

            total_momentum += (
                rotational_momentum +
                orbital_momentum
            )

        return total_momentum
