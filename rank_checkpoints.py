"""Rank saved PPO checkpoints by mean episode length on fixed evaluation seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from statistics import mean

import torch
from stable_baselines3 import PPO

from balance_env import BalanceEnv


class ModelSpecificationMismatch(ValueError):
    pass


def evaluate_checkpoint(path, seeds, observation_delay_override=None):
    model = PPO.load(path, device="cpu")
    observation = getattr(model, "observation_fields", BalanceEnv.DEFAULT_OBSERVATION)
    com_progress_scale = getattr(
        model, "com_progress_scale", BalanceEnv.DEFAULT_COM_PROGRESS_SCALE
    )
    initial_roll_min, initial_roll_max = getattr(
        model, "initial_roll_range",
        (0.0, BalanceEnv.DEFAULT_INITIAL_ROLL_RANGE),
    )
    initial_yaw_range = getattr(
        model, "initial_yaw_range", BalanceEnv.DEFAULT_INITIAL_YAW_RANGE
    )
    observation_delay = getattr(
        model, "observation_delay", BalanceEnv.DEFAULT_OBSERVATION_DELAY
    )
    if observation_delay_override is not None:
        observation_delay = observation_delay_override
    tip_velocity_weight = getattr(
        model, "tip_velocity_weight", BalanceEnv.DEFAULT_TIP_VELOCITY_WEIGHT
    )
    tip_velocity_scale = getattr(
        model, "tip_velocity_scale", BalanceEnv.DEFAULT_TIP_VELOCITY_SCALE
    )
    tip_velocity_com_fade_strength = getattr(
        model, "tip_velocity_com_fade_strength",
        BalanceEnv.LEGACY_TIP_VELOCITY_COM_FADE_STRENGTH,
    )
    action_history_steps = getattr(model, "action_history_steps", 0)
    try:
        env = BalanceEnv(
            observation,
            initial_roll_range=initial_roll_max,
            initial_roll_min=initial_roll_min,
            initial_yaw_range=initial_yaw_range,
            observation_delay=observation_delay,
            tip_velocity_weight=tip_velocity_weight,
            tip_velocity_scale=tip_velocity_scale,
            tip_velocity_com_fade_strength=tip_velocity_com_fade_strength,
            com_progress_scale=com_progress_scale,
            action_history_steps=action_history_steps,
        )
    except (TypeError, ValueError) as exc:
        raise ModelSpecificationMismatch(f"{path}: invalid stored observation {observation!r}") from exc
    lengths = []
    rewards = []
    completions = 0
    try:
        for label, model_space, env_space in (
            ("observation", model.observation_space, env.observation_space),
            ("action", model.action_space, env.action_space),
        ):
            if model_space.shape != env_space.shape:
                raise ModelSpecificationMismatch(
                    f"Model specification mismatch for {path}. "
                    f"Model {label} shape: {model_space.shape}. "
                    f"Current environment {label} shape: {env_space.shape}."
                )
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            total_reward = 0.0
            for step in range(1, env.max_steps + 1):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    completions += int(truncated and not terminated)
                    break
            lengths.append(step)
            rewards.append(total_reward)
    finally:
        env.close()

    return (
        path,
        mean(lengths),
        completions,
        mean(rewards),
        sum(length > 1600 for length in lengths),
        "_".join(env.observation),
    )


def limit_worker_threads():
    torch.set_num_threads(1)


def rank(pool, paths, seeds, observation_delay):
    results = []
    for index, result in enumerate(pool.map(
        evaluate_checkpoint, paths, repeat(seeds), repeat(observation_delay)
    ), 1):
        results.append(result)
        if index % 50 == 0 or index == len(paths):
            print(f"  Evaluated {index}/{len(paths)}", flush=True)

    return sorted(results, key=lambda row: (-row[1], -row[2], -row[3], str(row[0])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("checkpoints"))
    parser.add_argument(
        "--pattern", nargs="+", action="extend", metavar="GLOB",
        help="Globs relative to the search directory or run directories (default: *.zip)",
    )
    parser.add_argument(
        "--run", nargs="+", action="extend", metavar="NAME",
        help="Only evaluate checkpoints in these run directories",
    )
    parser.add_argument("--top", type=int, default=10, help="Number of results to display")
    parser.add_argument(
        "--shortlist", type=int, default=40,
        help="Candidates retained after screening (0 evaluates every model on the final seeds)",
    )
    parser.add_argument("--screen-episodes", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=90)
    parser.add_argument("--seed", type=int, default=200, help="First final evaluation seed")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--observation-delay", type=float, metavar="SECONDS",
                        help="Override saved delay (default: use model value or 0.02)")
    args = parser.parse_args()
    if min(args.top, args.screen_episodes, args.episodes, args.workers) < 1:
        parser.error("--top, --screen-episodes, --episodes and --workers must be positive")
    if args.shortlist != 0 and args.shortlist < args.top:
        parser.error("--shortlist must be 0 or at least --top")
    if args.seed < args.screen_episodes:
        parser.error("--seed must be at least --screen-episodes")
    if (args.observation_delay is not None
            and (not math.isfinite(args.observation_delay) or args.observation_delay < 0)):
        parser.error("--observation-delay must be finite and nonnegative")

    patterns = args.pattern or ["*.zip"]
    if args.run:
        search_dirs = []
        for name in dict.fromkeys(args.run):
            if Path(name).name != name or name in (".", ".."):
                parser.error(f"Invalid run name: {name!r}")
            directory = args.directory / name
            if not directory.is_dir():
                parser.error(f"Run directory not found: {directory}")
            search_dirs.append(directory)
    else:
        search_dirs = [args.directory]

    paths = sorted({
        path
        for directory in search_dirs
        for pattern in patterns
        for path in (
            directory.rglob(pattern)
            if not args.run and "/" not in pattern
            else directory.glob(pattern)
        )
        if path.is_file()
    })
    if not paths:
        parser.error(f"No checkpoints match {patterns!r} in {args.directory}")
    if not Path("balance.xml").is_file():
        parser.error("Run from the project directory containing balance.xml")

    print(f"Found {len(paths)} checkpoints.", flush=True)
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(paths)), initializer=limit_worker_threads
    ) as pool:
        if args.shortlist and len(paths) > args.shortlist:
            first_seed = args.seed - args.screen_episodes
            print(f"Screening with seeds {first_seed}–{args.seed - 1}.", flush=True)
            screened = rank(pool, paths, range(first_seed, args.seed), args.observation_delay)
            paths = [row[0] for row in screened[:args.shortlist]]
        print(
            f"Final evaluation of {len(paths)} checkpoints with seeds "
            f"{args.seed}–{args.seed + args.episodes - 1}.",
            flush=True,
        )
        results = rank(pool, paths, range(args.seed, args.seed + args.episodes),
                       args.observation_delay)

    displayed = results[:args.top]
    observation_width = max(len("Observation"), max(len(row[-1]) for row in displayed))
    print(
        f"{'Rank':>4}  {'Mean steps':>10}  {'>1600':>9}  {'Finished':>9}  "
        f"{'Mean reward':>11}  {'Observation':<{observation_width}}  Checkpoint"
    )
    for index, (path, length, full, reward, over1600, observation) in enumerate(displayed, 1):
        print(
            f"{index:>4}  {length:>10.1f}  {f'{over1600}/{args.episodes}':>9}  "
            f"{f'{full}/{args.episodes}':>9}  {reward:>11.2f}  "
            f"{observation:<{observation_width}}  {path}"
        )


if __name__ == "__main__":
    try:
        main()
    except ModelSpecificationMismatch as exc:
        raise SystemExit(f"Error: {exc}") from None
