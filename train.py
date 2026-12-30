import os
import argparse
import math
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from balance_env import BalanceEnv


class PPOWithPostUpdateEvaluation(PPO):
    """PPO that runs checkpoint selection after each completed policy update."""

    after_policy_update = None

    def train(self):
        super().train()
        callback = type(self).after_policy_update
        if callback is not None:
            callback(self)


class TopCheckpointSelector:
    def __init__(self, env, *, top_k=100, first_seed=196, episodes=4):
        self.env = env
        self.top_k = top_k
        self.seeds = range(first_seed, first_seed + episodes)
        self.entries = []
        self.run_dir = None
        self.update_count = 0

    def evaluate(self, model):
        lengths = []
        rewards = []
        completions = 0
        for seed in self.seeds:
            obs, _ = self.env.reset(seed=seed)
            episode_reward = 0.0
            for step in range(1, self.env.max_steps + 1):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                episode_reward += float(reward)
                if terminated or truncated:
                    completions += int(truncated and not terminated)
                    break
            lengths.append(step)
            rewards.append(episode_reward)
        return (
            sum(lengths) / len(lengths),
            completions,
            sum(rewards) / len(rewards),
        )

    def _write_manifest(self):
        manifest_path = self.run_dir / "top_checkpoints.json"
        temporary_path = manifest_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(
                [
                    {
                        "checkpoint": path.name,
                        "steps": steps,
                        "mean_steps": score[0],
                        "finished": score[1],
                        "mean_reward": score[2],
                    }
                    for score, steps, path in self.entries
                ],
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(manifest_path)

    def after_update(self, model):
        self.update_count += 1
        score = self.evaluate(model)
        steps = int(model.num_timesteps)
        if self.run_dir is None:
            raise RuntimeError("Checkpoint run directory was not initialized")

        ranking_key = (*score, steps)
        if len(self.entries) >= self.top_k:
            worst = min(self.entries, key=lambda entry: (*entry[0], entry[1]))
            if ranking_key <= (*worst[0], worst[1]):
                if self.update_count % 100 == 0:
                    print(
                        f"Policy update {self.update_count}: mean_steps={score[0]:.1f}; "
                        f"not in top {self.top_k}.",
                        flush=True,
                    )
                return

        checkpoint_path = self.run_dir / f"{MODEL_OUTPUT_PATH}_{steps}_steps.zip"
        temporary_path = checkpoint_path.with_name(checkpoint_path.stem + ".tmp")
        model.save(str(temporary_path))
        # SB3 keeps the supplied suffix, so its archive is written to "<stem>.tmp".
        temporary_path.replace(checkpoint_path)
        self.entries.append((score, steps, checkpoint_path))
        self.entries.sort(key=lambda entry: (*entry[0], entry[1]), reverse=True)

        evicted = self.entries[self.top_k:]
        self.entries = self.entries[:self.top_k]
        for _, _, path in evicted:
            path.unlink(missing_ok=True)
        self._write_manifest()
        print(
            f"Policy update {self.update_count}: mean_steps={score[0]:.1f}, "
            f"finished={score[1]}/{len(self.seeds)}, mean_reward={score[2]:.2f}; "
            f"retained {len(self.entries)}/{self.top_k} checkpoints.",
            flush=True,
        )


class RunMetadataCallback(BaseCallback):
    def __init__(
        self, selector, *, checkpoint_root, resume_from,
        initial_roll_min, initial_roll_max,
        initial_yaw_range,
        observation_delay,
        action_history_steps,
    ):
        super().__init__()
        self.selector = selector
        self.checkpoint_root = checkpoint_root
        self.resume_from = resume_from
        self.initial_roll_min = initial_roll_min
        self.initial_roll_max = initial_roll_max
        self.initial_yaw_range = initial_yaw_range
        self.observation_delay = observation_delay
        self.action_history_steps = action_history_steps

    def _on_training_start(self):
        log_dir = self.logger.get_dir()
        if log_dir is None:
            raise RuntimeError("TensorBoard run directory is unavailable")
        run_dir = self.checkpoint_root / Path(log_dir).name
        run_dir.mkdir(parents=True, exist_ok=True)
        self.selector.run_dir = run_dir
        print(f"Checkpoints: {run_dir}")

        settings = {
            "start_step": self.model.num_timesteps,
            "ent_coef": self.model.ent_coef,
            "com_progress_scale": self.model.com_progress_scale,
            "resume_from": self.resume_from,
            "checkpoint_policy": "top_k_after_each_ppo_update",
            "checkpoint_top_k": self.selector.top_k,
            "checkpoint_eval_seeds": [self.selector.seeds.start, self.selector.seeds.stop - 1],
            "initial_roll_range": [self.initial_roll_min, self.initial_roll_max],
            "initial_yaw_range": self.initial_yaw_range,
            "observation_delay": self.observation_delay,
            "action_history_steps": self.action_history_steps,
            "tip_velocity_weight": self.model.tip_velocity_weight,
            "tip_velocity_scale": self.model.tip_velocity_scale,
            "tip_velocity_com_fade_strength": (
                self.model.tip_velocity_com_fade_strength
            ),
            "tip_velocity_penalty_fade_distance": (
                self.model.tip_velocity_penalty_fade_distance
            ),
        }
        with (run_dir / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(settings) + "\n")

    def _on_step(self):
        return True


parser = argparse.ArgumentParser()
parser.add_argument(
    "timesteps",
    nargs="?",
    type=int,
    default=1_000_000,
    help="Number of training steps (default: 1000000)"
)
parser.add_argument(
    "--net-arch",
    nargs="+",
    type=int,
    metavar="WIDTH",
    default=list(BalanceEnv.DEFAULT_NET_ARCH),
    help="One or more positive hidden layer widths, in order from input to output (default: 128 128)"
)
parser.add_argument(
    "--resume-from",
    type=Path,
    metavar="MODEL.zip",
    help="Branch training from this PPO model or checkpoint instead of the matching final model",
)
parser.add_argument(
    "--top-checkpoints",
    type=int,
    default=100,
    metavar="N",
    help="Number of best post-update checkpoints to retain (default: 100)",
)
parser.add_argument(
    "--checkpoint-eval-episodes",
    type=int,
    default=4,
    metavar="N",
    help="Deterministic episodes used to rank each PPO update (default: 4)",
)
parser.add_argument(
    "--checkpoint-eval-seed",
    type=int,
    default=196,
    metavar="SEED",
    help="First fixed seed used to rank each PPO update (default: 196)",
)
parser.add_argument("--seed", type=int, help="Random seed for a new run")
parser.add_argument(
    "--ent-coef",
    type=float,
    help="PPO entropy coefficient (default: 0 for new models; keep the saved value when resuming)",
)
parser.add_argument(
    "--initial-roll-range",
    nargs="+",
    type=float,
    default=[BalanceEnv.DEFAULT_INITIAL_ROLL_RANGE],
    metavar="RAD",
    help=("Initial roll angle in radians: MAX or MIN MAX absolute bounds "
          "(default: 0.034906585, about 2 deg)")
)
parser.add_argument(
    "--initial-yaw-range",
    type=float,
    default=BalanceEnv.DEFAULT_INITIAL_YAW_RANGE,
    metavar="RAD",
    help=("Initial ball yaw angle sampled uniformly from -RAD to +RAD "
          "(default: 0, fixed at zero)"),
)
parser.add_argument(
    "--com-progress-scale",
    type=float,
    default=BalanceEnv.DEFAULT_COM_PROGRESS_SCALE,
    metavar="METERS",
    help="COM distance change that saturates the progress reward (default: 0.051 m)",
)
parser.add_argument(
    "--tip-velocity-weight",
    type=float,
    default=BalanceEnv.DEFAULT_TIP_VELOCITY_WEIGHT,
    metavar="WEIGHT",
    help="Penalty weight for horizontal upper-tip speed (default: 0.115)",
)
parser.add_argument(
    "--tip-velocity-scale",
    type=float,
    default=BalanceEnv.DEFAULT_TIP_VELOCITY_SCALE,
    metavar="M_PER_S",
    help="Upper-tip speed scale for the penalty (default: 0.1 m/s)",
)
parser.add_argument(
    "--tip-velocity-com-fade-strength",
    type=float,
    default=BalanceEnv.DEFAULT_TIP_VELOCITY_COM_FADE_STRENGTH,
    metavar="STRENGTH",
    help="COM-dependent fade strength for tip-speed penalty, from 0 (off) to 1 (full)",
)
BalanceEnv.add_observation_argument(parser)
BalanceEnv.add_delay_argument(parser)
BalanceEnv.add_action_history_argument(parser)
args = parser.parse_args()
if args.ent_coef is not None and (not math.isfinite(args.ent_coef) or args.ent_coef < 0):
    parser.error("--ent-coef must be finite and nonnegative")
if args.top_checkpoints < 1 or args.checkpoint_eval_episodes < 1:
    parser.error("--top-checkpoints and --checkpoint-eval-episodes must be positive")
if args.checkpoint_eval_seed < 0:
    parser.error("--checkpoint-eval-seed must be nonnegative")
if len(args.initial_roll_range) > 2:
    parser.error("--initial-roll-range takes MAX or MIN MAX")
initial_roll_min = args.initial_roll_range[0] if len(args.initial_roll_range) == 2 else 0.0
initial_roll_max = args.initial_roll_range[-1]
if not all(map(math.isfinite, args.initial_roll_range)) or not 0 <= initial_roll_min <= initial_roll_max:
    parser.error("--initial-roll-range requires finite bounds with 0 <= MIN <= MAX")
if not math.isfinite(args.initial_yaw_range) or args.initial_yaw_range < 0:
    parser.error("--initial-yaw-range must be finite and nonnegative")
if not math.isfinite(args.com_progress_scale) or args.com_progress_scale <= 0:
    parser.error("--com-progress-scale must be finite and positive")
if not math.isfinite(args.tip_velocity_weight) or args.tip_velocity_weight < 0:
    parser.error("--tip-velocity-weight must be finite and nonnegative")
if not math.isfinite(args.tip_velocity_scale) or args.tip_velocity_scale <= 0:
    parser.error("--tip-velocity-scale must be finite and positive")
if (not math.isfinite(args.tip_velocity_com_fade_strength)
        or not 0.0 <= args.tip_velocity_com_fade_strength <= 1.0):
    parser.error("--tip-velocity-com-fade-strength must be in [0, 1]")
if not math.isfinite(args.observation_delay) or args.observation_delay < 0:
    parser.error("--observation-delay must be finite and nonnegative")
net_arch = args.net_arch
if not net_arch or min(net_arch) < 1:
    parser.error("--net-arch widths must be positive")

action_history_steps = 2 if args.action_history else 0
MODEL_PATH = BalanceEnv.model_stem(
    args.observation,
    net_arch=net_arch,
    com_progress_scale=args.com_progress_scale,
    tip_velocity_weight=args.tip_velocity_weight,
    tip_velocity_scale=args.tip_velocity_scale,
    tip_velocity_com_fade_strength=args.tip_velocity_com_fade_strength,
    action_history_steps=action_history_steps,
)
resume_path = MODEL_PATH + ".zip"
TOTAL_TIMESTEPS = args.timesteps

env = BalanceEnv(
    args.observation,
    initial_roll_range=initial_roll_max,
    initial_roll_min=initial_roll_min,
    initial_yaw_range=args.initial_yaw_range,
    com_progress_scale=args.com_progress_scale,
    observation_delay=args.observation_delay,
    tip_velocity_weight=args.tip_velocity_weight,
    tip_velocity_scale=args.tip_velocity_scale,
    tip_velocity_com_fade_strength=args.tip_velocity_com_fade_strength,
    action_history_steps=action_history_steps,
)


def check_resume_settings(model):
    env.check_model_observation(model)
    saved_scale = getattr(model, "com_progress_scale", None)
    if saved_scale is not None and not math.isclose(
            saved_scale, env.com_progress_scale, rel_tol=0.0, abs_tol=1e-12):
        parser.error(
            f"Model COM progress scale {saved_scale} does not match "
            f"--com-progress-scale {env.com_progress_scale}"
        )
    settings = (
        ("observation_delay", env.observation_delay, "--observation-delay"),
        ("tip_velocity_weight", env.tip_velocity_weight, "--tip-velocity-weight"),
        ("tip_velocity_scale", env.tip_velocity_scale, "--tip-velocity-scale"),
        ("tip_velocity_com_fade_strength", env.tip_velocity_com_fade_strength,
         "--tip-velocity-com-fade-strength"),
        ("tip_velocity_penalty_fade_distance", env.tip_velocity_penalty_fade_distance,
         None),
    )
    for attribute, requested, option in settings:
        saved = getattr(model, attribute, None)
        if saved is not None and not math.isclose(
                saved, requested, rel_tol=0.0, abs_tol=1e-12):
            if option is None:
                parser.error(
                    f"Model {attribute} {saved} does not match the fixed "
                    f"environment value {requested}"
                )
            parser.error(
                f"Model {attribute} {saved} does not match the environment; "
                f"specify matching {option}"
            )

# Load an existing model or create a new one
branching = args.resume_from is not None
if branching:
    if not args.resume_from.is_file():
        parser.error(f"--resume-from model not found: {args.resume_from}")
    print(f"Branching from {args.resume_from}...")
    model = PPOWithPostUpdateEvaluation.load(
        str(args.resume_from), env=env, tensorboard_log="./logs/"
    )
    check_resume_settings(model)
    reset_num_timesteps = False
elif os.path.exists(resume_path):
    print(f"Loading existing model from {resume_path}...")
    model = PPOWithPostUpdateEvaluation.load(
        resume_path, env=env, tensorboard_log="./logs/"
    )
    check_resume_settings(model)
    reset_num_timesteps = False
else:
    print("Creating new model...")
    policy_kwargs = {}
    policy_kwargs["net_arch"] = net_arch
    model = PPOWithPostUpdateEvaluation(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.999,
        gae_lambda=0.95,
        ent_coef=0.0,
        clip_range=0.2,
        verbose=1,
        seed=args.seed,
        policy_kwargs=policy_kwargs,
        tensorboard_log="./logs/"
    )
    model.observation_fields = env.observation
    reset_num_timesteps = True

model.com_progress_scale = env.com_progress_scale
model.initial_roll_range = (initial_roll_min, initial_roll_max)
model.initial_yaw_range = args.initial_yaw_range
model.observation_delay = env.observation_delay
model.tip_velocity_weight = env.tip_velocity_weight
model.tip_velocity_scale = env.tip_velocity_scale
model.tip_velocity_com_fade_strength = env.tip_velocity_com_fade_strength
model.tip_velocity_penalty_fade_distance = env.tip_velocity_penalty_fade_distance
model.action_history_steps = env.action_history_steps
if args.ent_coef is not None:
    model.ent_coef = args.ent_coef

if branching:
    source_stem = args.resume_from.stem
    source_stem = re.sub(r"_\d+_steps$", "", source_stem)
    source_prefix = source_stem or MODEL_PATH
    branch_timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    MODEL_OUTPUT_PATH = (
        f"{source_prefix}_branch_{model.num_timesteps}_{branch_timestamp}_p{os.getpid()}"
    )
    branch_log_dir = Path("logs") / f"{MODEL_OUTPUT_PATH}_1"
    if branch_log_dir.exists():
        parser.error(f"Branch log directory already exists: {branch_log_dir}")
    from stable_baselines3.common.logger import configure
    model.set_logger(configure(
        str(branch_log_dir),
        ["stdout", "csv", "tensorboard"],
    ))
    model.resume_from = str(args.resume_from)
else:
    MODEL_OUTPUT_PATH = MODEL_PATH

checkpoint_selector = TopCheckpointSelector(
    BalanceEnv(
        args.observation,
        initial_roll_range=initial_roll_max,
        initial_roll_min=initial_roll_min,
        initial_yaw_range=args.initial_yaw_range,
        com_progress_scale=args.com_progress_scale,
        observation_delay=args.observation_delay,
        tip_velocity_weight=args.tip_velocity_weight,
        tip_velocity_scale=args.tip_velocity_scale,
        tip_velocity_com_fade_strength=args.tip_velocity_com_fade_strength,
        action_history_steps=env.action_history_steps,
    ),
    top_k=args.top_checkpoints,
    first_seed=args.checkpoint_eval_seed,
    episodes=args.checkpoint_eval_episodes,
)
PPOWithPostUpdateEvaluation.after_policy_update = checkpoint_selector.after_update
training_callback = RunMetadataCallback(
    checkpoint_selector,
    checkpoint_root=Path("checkpoints"),
    resume_from=str(args.resume_from) if branching else None,
    initial_roll_min=initial_roll_min,
    initial_roll_max=initial_roll_max,
    initial_yaw_range=args.initial_yaw_range,
    observation_delay=args.observation_delay,
    action_history_steps=env.action_history_steps,
)
print(
    f"Training for {TOTAL_TIMESTEPS:,} additional steps with "
    f"ent_coef={model.ent_coef:g}; retaining the top {args.top_checkpoints} "
    f"checkpoints after each PPO update, evaluated on "
    f"{args.checkpoint_eval_episodes} seeds starting at {args.checkpoint_eval_seed}..."
)

# Continue training
try:
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        reset_num_timesteps=reset_num_timesteps,
        callback=training_callback,
        tb_log_name=MODEL_OUTPUT_PATH,
    )

    # Save the final model separately from the top-ranked update snapshots.
    model.save(MODEL_OUTPUT_PATH)
finally:
    PPOWithPostUpdateEvaluation.after_policy_update = None
    env.close()
    checkpoint_selector.env.close()

print(f"Training completed. Final model: {MODEL_OUTPUT_PATH}.zip")
