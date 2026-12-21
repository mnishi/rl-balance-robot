"""Search 1-DOF mass layouts and single-axis LQR recovery limits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from probe import BalanceEnv, linearize, lqr, rollout

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("RECOVERY_MASS_SEARCH_OUTPUT", EXPERIMENT_DIR / "work_kp0p655_kv0p012")).resolve()
PARTS = ("ball_geom", "leg_geom", "upper_support_geom", "upper_geom")
BASELINE = (40, 10, 5, 20)
MASS_CASES = tuple(
    (ball, leg, support, upper)
    for ball in (5, 10, 15, 20, 30, 40, 50, 60)
    for leg in (5, 10, 15, 20, 30)
    for support in (5, 10, 15, 20)
    for upper in (5, 10, 15, 20, 25, 30, 40)
)
GAIN_CASES = ((.05, .4, .03, .75, .1), (.08, .4, .03, .75, .15),
              (.10, .5, .05, 1., .2), (.15, .6, .08, 1.2, .25))
ANGLES = (.5, 1., 2., 3., 4.)


DEFAULT_OBSERVATION_DELAY = 0.02


def make_env(masses, observation_delay=DEFAULT_OBSERVATION_DELAY):
    layout = ROOT / "-".join(map(str, masses))
    layout.mkdir(parents=True, exist_ok=True)
    xml = ET.parse(EXPERIMENT_DIR / "baseline.xml")
    for name, mass in zip(PARTS, masses):
        xml.find(f".//geom[@name='{name}']").set("mass", f"{mass / 1000:.6f}")
    assert float(xml.find(".//geom[@name='roll_axis_geom']").attrib["mass"]) == .021
    model_path = layout / "balance.xml"
    xml.write(model_path, encoding="unicode")
    old = Path.cwd()
    try:
        os.chdir(layout)
        return BalanceEnv(initial_roll_range=0.0, observation_delay=observation_delay), layout
    finally:
        os.chdir(old)


def screen(masses):
    env, layout = make_env(masses)
    a, b, z = linearize(env)
    candidates = []
    for index, parameters in enumerate(GAIN_CASES):
        try:
            gain = lqr(a, b, parameters)
            if max(abs(np.linalg.eigvals(a - b @ gain))) >= 1:
                continue
        except (ValueError, np.linalg.LinAlgError):
            continue
        trials = [(angle, *rollout(env, angle, gain, z, limit=300)) for angle in ANGLES]
        consecutive = 0.
        for angle, _, passed in trials:
            if not passed:
                break
            consecutive = angle
        candidates.append(dict(gain_index=index, score=(consecutive, sum(x[2] for x in trials)),
                               trials=trials))
    env.close()
    candidates.sort(key=lambda item: item["score"], reverse=True)
    result = dict(masses=masses, best=candidates[0] if candidates else None, trials=candidates)
    (layout / "screen.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    global DEFAULT_OBSERVATION_DELAY
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--observation-delay", type=float, default=DEFAULT_OBSERVATION_DELAY,
                        metavar="SECONDS")
    args = parser.parse_args()
    if not np.isfinite(args.observation_delay) or args.observation_delay < 0:
        parser.error("--observation-delay must be finite and nonnegative")
    if not np.isclose(args.observation_delay / 0.01,
                      round(args.observation_delay / 0.01), atol=1e-9, rtol=0.0):
        parser.error("--observation-delay must be a multiple of the 0.01 s control period")
    DEFAULT_OBSERVATION_DELAY = args.observation_delay
    ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for index, result in enumerate(pool.map(screen, MASS_CASES), 1):
            results.append(result)
            if index % 25 == 0 or index == len(MASS_CASES):
                print(f"screened {index}/{len(MASS_CASES)}", flush=True)
    results.sort(key=lambda item: item["best"]["score"] if item["best"] else (0, 0), reverse=True)
    (ROOT / "screen.json").write_text(json.dumps(results, indent=2))
    for result in results:
        print(result["masses"], result["best"], flush=True)


if __name__ == "__main__":
    main()
