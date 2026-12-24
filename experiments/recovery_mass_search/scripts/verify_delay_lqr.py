"""Verify zero-delay gain and rollout equivalence for the legacy and augmented LQR."""

import json

import numpy as np

import search
from probe import lqr, lqr_augmented
from search_vibration import LQR_PARAMETERS, TARGET_MASSES, trial


def main():
    env, _ = search.make_env(TARGET_MASSES, observation_delay=0.0)
    try:
        a, b, _ = search.linearize(env)
        legacy_gain = lqr(a, b, LQR_PARAMETERS)
        augmented_gain = lqr_augmented(
            a, b, LQR_PARAMETERS, 0, action_scale=env.max_angle
        )
        gain_error = float(np.max(np.abs(augmented_gain * env.max_angle - legacy_gain)))
        if not np.allclose(augmented_gain * env.max_angle, legacy_gain,
                           rtol=1e-8, atol=1e-8):
            raise AssertionError(f"zero-delay gain mismatch: {gain_error}")
    finally:
        env.close()

    rollout_results = []
    for tilt_deg in (-1.0, 1.0):
        legacy = trial(TARGET_MASSES, tilt_deg, delay_mode="legacy", observation_delay=0.0)
        augmented = trial(TARGET_MASSES, tilt_deg, delay_mode="augmented", observation_delay=0.0)
        if legacy["completed"] != augmented["completed"]:
            raise AssertionError(f"zero-delay completion differs at {tilt_deg} degrees")
        if legacy["vibration"] != augmented["vibration"]:
            for key in legacy["vibration"]:
                if not np.isclose(legacy["vibration"][key], augmented["vibration"][key],
                                  rtol=1e-8, atol=1e-10):
                    raise AssertionError(
                        f"zero-delay rollout differs at {tilt_deg} degrees: {key}"
                    )
        rollout_results.append({
            "tilt_deg": tilt_deg,
            "legacy_steps": legacy["steps_completed"],
            "augmented_steps": augmented["steps_completed"],
            "completed": legacy["completed"],
            "metrics": legacy["vibration"],
        })
    print(json.dumps({
        "max_abs_gain_error_rad_units": gain_error,
        "rollouts": rollout_results,
    }, indent=2))


if __name__ == "__main__":
    main()
