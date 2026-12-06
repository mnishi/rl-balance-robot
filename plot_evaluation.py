import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def save_plot(filename, title, ylabel, time, series):

    plt.figure(figsize=(12, 5))

    for values, label, style in series:
        plt.plot(time, values, style, label=label)

    plt.xlabel("Time [s]")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(filename, dpi=150)
    plt.close()

    print(f"Saved: {filename}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episode",
        type=int,
        default=10,
        help="Episode number to plot (default: 10)"
    )

    parser.add_argument(
        "--csv",
        help="Evaluation CSV file"
    )

    args = parser.parse_args()
    if args.csv is None:
        candidates = (
            Path("evaluation_balance_ppo_cp_cv_rp.csv"),
            Path("evaluation_balance_ppo.csv"),
            Path("evaluation_cp_cv_rp.csv"),
            Path("evaluation.csv"),
        )
        args.csv = next((path for path in candidates if path.is_file()), candidates[0])

    # Load evaluation data
    df = pd.read_csv(args.csv)

    # Select episode
    df = df[df["episode"] == args.episode].copy()

    if df.empty:
        raise ValueError(
            f"Episode {args.episode} not found in {args.csv}"
        )

    # Simulation time: timestep=0.002, frame_skip=5
    dt = 0.01

    # CSV step starts at zero
    time = (df["step"].to_numpy() + 1) * dt

    plots = (
        ("roll", "Roll: Target vs Actual", "Angle [deg]", 180.0 / math.pi, (
            ("roll", "Actual", "-"),
            ("roll_target", "Target", "--"),
        )),
        ("com_position", "COM Y Offset", "Position [mm]", 1000.0, (
            ("com_y", "COM Y", "-"),
        )),
        ("com_velocity", "COM Y Offset Velocity", "Velocity [m/s]", 1.0, (
            ("com_vy", "COM Vy", "-"),
        )),
        ("com_acceleration", "COM Y Offset Acceleration", "Acceleration [m/s²]", 1.0, (
            ("com_ay", "COM Ay", "-"),
        )),
        ("roll_velocity", "Roll Angular Velocity", "Angular velocity [rad/s]", 1.0, (
            ("roll_velocity", "Roll angular velocity", "-"),
        )),
        ("roll_acceleration", "Roll Angular Acceleration", "Angular acceleration [rad/s²]", 1.0, (
            ("roll_acceleration", "Roll angular acceleration", "-"),
        )),
        ("actuator_torque", "Roll Actuator Torque", "Torque [N m]", 1.0, (
            ("roll_torque", "Roll torque", "-"),
        )),
        ("torque", "Roll-Axis Gravitational Torque", "Torque [N m]", 1.0, (
            ("gravity_torque", "Gravity torque", "-"),
        )),
        ("momentum", "Roll-Axis Angular Momentum", "Angular momentum [kg m²/s]", 1.0, (
            ("angular_momentum", "Angular momentum", "-"),
        )),
        ("com_tilt", "Center of Mass Tilt", "Tilt [deg]", 1.0, (
            ("com_tilt_deg", "COM tilt", "-"),
        )),
        ("reward", "Reward Components", "Reward", 1.0, (
            ("torque_reward", "Torque reward", "-"),
            ("momentum_reward", "Momentum reward", "--"),
            ("com_progress_reward", "COM progress reward", ":"),
            ("reward", "Total reward", "-."),
        )),
    )

    for name, title, ylabel, scale, fields in plots:
        series = [
            (df[column] * scale, label, style)
            for column, label, style in fields
            if column in df.columns
        ]
        if series:
            save_plot(f"evaluation_{name}.png", title, ylabel, time, series)


if __name__ == "__main__":
    main()
