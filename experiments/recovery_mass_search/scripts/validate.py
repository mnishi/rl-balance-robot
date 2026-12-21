"""Run full-duration single-axis recovery trials for searched layouts."""

import argparse
import csv
import json

import search


def validate(candidate):
    masses = tuple(candidate["masses"])
    gain_index = candidate["best"]["gain_index"]
    env, layout = search.make_env(masses)
    a, b, z = search.linearize(env)
    gain = search.lqr(a, b, search.GAIN_CASES[gain_index])
    results = []
    with (layout / "validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("initial_ball_tilt_deg", "steps", "recovered"))
        for degrees in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
            for sign in (-1, 1):
                steps, recovered = search.rollout(env, sign * degrees, gain, z)
                row = (sign * degrees, steps, recovered)
                writer.writerow(row)
                results.append(row)
                print(masses, gain_index, row, flush=True)
    env.close()
    return dict(masses=masses, gain_index=gain_index, outcomes=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=4)
    parser.add_argument("--observation-delay", type=float, default=search.DEFAULT_OBSERVATION_DELAY,
                        metavar="SECONDS")
    args = parser.parse_args()
    if (not search.np.isfinite(args.observation_delay) or args.observation_delay < 0
            or not search.np.isclose(args.observation_delay / .01,
                                     round(args.observation_delay / .01), atol=1e-9, rtol=0.0)):
        parser.error("--observation-delay must be a nonnegative multiple of 0.01 seconds")
    search.DEFAULT_OBSERVATION_DELAY = args.observation_delay
    candidates = json.loads((search.ROOT / "refined.json").read_text())
    candidates = candidates[:args.top]
    results = [validate(candidate) for candidate in candidates]
    (search.ROOT / "validation.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
