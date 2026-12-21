"""Refine the single-axis mass search around the best coarse layouts."""

import json
import argparse

import search


MASS_CASES = ()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation-delay", type=float, default=search.DEFAULT_OBSERVATION_DELAY,
                        metavar="SECONDS")
    args = parser.parse_args()
    if (not search.np.isfinite(args.observation_delay) or args.observation_delay < 0
            or not search.np.isclose(args.observation_delay / .01,
                                     round(args.observation_delay / .01), atol=1e-9, rtol=0.0)):
        parser.error("--observation-delay must be a nonnegative multiple of 0.01 seconds")
    search.DEFAULT_OBSERVATION_DELAY = args.observation_delay
    search.ROOT.mkdir(parents=True, exist_ok=True)
    coarse = json.loads((search.ROOT / "screen.json").read_text())
    selected = {tuple(item["masses"]) for item in coarse[:12]}
    for item in coarse:
        if item["masses"] == list(search.BASELINE):
            selected.add(tuple(item["masses"]))
    results = [search.screen(masses) for masses in sorted(selected)]
    results.sort(key=lambda item: item["best"]["score"] if item["best"] else (0, 0), reverse=True)
    (search.ROOT / "refined.json").write_text(json.dumps(results, indent=2))
    for item in results:
        print(item["masses"], item["best"], flush=True)


if __name__ == "__main__":
    main()
