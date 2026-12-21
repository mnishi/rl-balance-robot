"""Confirm the selected layout's single-axis recovery boundary."""

import csv
import json
import argparse

import search


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation-delay", type=float, default=search.DEFAULT_OBSERVATION_DELAY,
                        metavar="SECONDS")
    args = parser.parse_args()
    if args.observation_delay < 0 or not search.np.isclose(args.observation_delay / .01,
                                                          round(args.observation_delay / .01),
                                                          atol=1e-9, rtol=0.0):
        parser.error("--observation-delay must be a nonnegative multiple of 0.01 seconds")
    search.DEFAULT_OBSERVATION_DELAY = args.observation_delay
    candidates = json.loads((search.ROOT / "refined.json").read_text())
    candidate = candidates[0]
    masses = tuple(candidate["masses"])
    index = candidate["best"]["gain_index"]
    env, layout = search.make_env(masses)
    a, b, z = search.linearize(env)
    gain = search.lqr(a, b, search.GAIN_CASES[index])
    with (layout / "confirmed_boundary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("initial_ball_tilt_deg", "steps", "recovered"))
        for degrees in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1., 1.5, 2., 3., 4., 5.):
            row = search.rollout(env, degrees, gain, z)
            writer.writerow((degrees, *row))
            print(degrees, row, flush=True)
    env.close()


if __name__ == "__main__":
    main()
