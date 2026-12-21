"""Check recovery over both signs of the 1-DOF ball tilt."""

import csv
import argparse

import search

CASES = (((40, 10, 5, 20), 0),)
ANGLES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
DIRECTIONS = ((-1, -1.0), (1, 1.0))


def compare(case):
    masses, gain_index = case
    env, layout = search.make_env(masses)
    a, b, z = search.linearize(env)
    gain = search.lqr(a, b, search.GAIN_CASES[gain_index])
    rows = []
    with (layout / f"circle_gain{gain_index}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tilt_deg", "sign", "steps", "recovered"))
        for angle in ANGLES:
            for sign, _ in DIRECTIONS:
                steps, recovered = search.rollout(env, sign * angle, gain, z)
                writer.writerow((angle, sign, steps, int(recovered)))
                rows.append((angle, sign, steps, recovered))
    env.close()
    return masses, gain_index, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation-delay", type=float, default=search.DEFAULT_OBSERVATION_DELAY,
                        metavar="SECONDS")
    args = parser.parse_args()
    if args.observation_delay < 0 or not np.isclose(args.observation_delay / .01,
                                                   round(args.observation_delay / .01),
                                                   atol=1e-9, rtol=0.0):
        parser.error("--observation-delay must be a nonnegative multiple of 0.01 seconds")
    search.DEFAULT_OBSERVATION_DELAY = args.observation_delay
    for result in map(compare, CASES):
        print(result, flush=True)
