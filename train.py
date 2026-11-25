import os
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from balance_env import BalanceEnv


parser = argparse.ArgumentParser()
parser.add_argument(
    "timesteps",
    nargs="?",
    type=int,
    default=1_000_000,
    help="Number of training steps (default: 1000000)"
)
parser.add_argument(
    "--hidden-size",
    type=int,
    choices=(32, 64, 96, 128, 160, 192),
    help="Neurons per hidden layer in the policy and value networks"
)
parser.add_argument(
    "--hidden-layers",
    type=int,
    choices=(2, 3),
    help="Number of hidden layers in each network (default: 2)"
)
parser.add_argument(
    "--net-arch",
    nargs=3,
    type=int,
    metavar="WIDTH",
    help="Three hidden layer widths in order from input to output"
)
parser.add_argument("--seed", type=int, help="Random seed for a new run")
args = parser.parse_args()
if args.net_arch is not None:
    if min(args.net_arch) < 1:
        parser.error("--net-arch widths must be positive")
    if args.hidden_size is not None or args.hidden_layers is not None:
        parser.error("--net-arch cannot be combined with --hidden-size or --hidden-layers")

MODEL_PATH = "balance_ppo"
resume_path = MODEL_PATH + ".zip"
hidden_layers = args.hidden_layers or 2
net_arch = args.net_arch
if net_arch is None and (args.hidden_size is not None or hidden_layers != 2):
    hidden_size = args.hidden_size if args.hidden_size is not None else 64
    net_arch = [hidden_size] * hidden_layers
if net_arch is not None:
    architecture = "x".join(map(str, net_arch))
    MODEL_PATH = f"balance_ppo_{architecture}"
    resume_path = MODEL_PATH + ".zip"
    if len(net_arch) == 2 and not os.path.exists(resume_path):
        resume_path = f"balance_ppo_{net_arch[0]}.zip"
TOTAL_TIMESTEPS = args.timesteps

env = BalanceEnv()

# Save checkpoints every 100,000 steps
checkpoint_callback = CheckpointCallback(
    save_freq=100_000,
    save_path="./checkpoints/",
    name_prefix=MODEL_PATH
)

# Load an existing model or create a new one
if os.path.exists(resume_path):
    print(f"Loading existing model from {resume_path}...")
    model = PPO.load(resume_path, env=env, tensorboard_log="./logs/")
    reset_num_timesteps = False
else:
    print("Creating new model...")
    policy_kwargs = {}
    if net_arch is not None:
        policy_kwargs["net_arch"] = net_arch
    model = PPO(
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
    reset_num_timesteps = True

print(f"Training for {TOTAL_TIMESTEPS:,} steps...")

# Continue training
model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    reset_num_timesteps=reset_num_timesteps,
    callback=checkpoint_callback,
    tb_log_name="PPO" if net_arch is None else MODEL_PATH
)

# Save the final model
model.save(MODEL_PATH)

env.close()

print("Training completed.")
