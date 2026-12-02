
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.electrostatics import COULOMB_CONSTANT

from src.particle_dynamics import (
    simulate_euler,
    simulate_rk4,
    simulate_verlet,
)


def main():

    # Physical parameters

    charges = np.array([-5e-9])

    charge_positions = np.array([
        [0.0, 0.0]
    ])

    particle_charge = 1e-9
    particle_mass = 1e-9

    radius = 2.0

    speed = np.sqrt(
        COULOMB_CONSTANT
        * abs(charges[0] * particle_charge)
        / (particle_mass * radius)
    )

    period = 2 * np.pi * radius / speed

    steps = 1000
    dt = period / steps

    initial_state = np.array([
        radius, 0.0, 0.0, speed
    ])

    times = np.arange(steps + 1) * dt
    normalized_times = times / period

    # Analytical circular orbit

    theta = 2 * np.pi * normalized_times

    exact_positions = np.column_stack([
        radius * np.cos(theta),
        radius * np.sin(theta)
    ])

    # Numerical integration methods

    methods = {
        "Euler": (simulate_euler, "#D55E00"),
        "Velocity Verlet": (simulate_verlet, "#009E73"),
        "RK4": (simulate_rk4, "#0072B2"),
    }

    results = {}
    statistics = {}

    print("\nORBITAL TRAJECTORY COMPARISON")
    print("=" * 65)
    print(f"Initial radius: {radius:.6f} m")
    print(f"Initial speed: {speed:.10e} m/s")
    print(f"Orbital period: {period:.10e} s")
    print(f"Time step: {dt:.10e} s")
    print(f"Number of steps: {steps}")

    for name, (solver, color) in methods.items():

        states = solver(
            initial_state,
            dt,
            steps,
            particle_charge,
            particle_mass,
            charges,
            charge_positions
        )

        positions = states[:, :2]

        # Euclidean position error

        position_error = np.linalg.norm(
            positions - exact_positions,
            axis=1
        )

        # Radial deviation from the exact orbit

        numerical_radius = np.linalg.norm(
            positions,
            axis=1
        )

        radial_error = numerical_radius - radius

        results[name] = {
            "positions": positions,
            "position_error": position_error,
            "radial_error": radial_error,
        }

        statistics[name] = {
            "maximum_position_error": np.max(
                position_error
            ),
            "mean_position_error": np.mean(
                position_error
            ),
            "rms_position_error": np.sqrt(
                np.mean(position_error**2)
            ),
            "final_position_error": position_error[-1],
            "maximum_radial_error": np.max(
                np.abs(radial_error)
            ),
        }

        print(f"\n{name}")
        print("-" * 50)

        for key, value in statistics[name].items():
            print(f"{key:30s}: {value:.10e} m")

    # Output directories

    root = Path(__file__).resolve().parents[1]

    figures_dir = root / "report" / "figures"
    data_dir = root / "report" / "data"

    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Export trajectory data

    csv_path = data_dir / "trajectory_comparison.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "time_s",
            "orbital_periods",
            "exact_x_m",
            "exact_y_m",
            "euler_x_m",
            "euler_y_m",
            "verlet_x_m",
            "verlet_y_m",
            "rk4_x_m",
            "rk4_y_m",
            "euler_position_error_m",
            "verlet_position_error_m",
            "rk4_position_error_m",
            "euler_radial_error_m",
            "verlet_radial_error_m",
            "rk4_radial_error_m",
        ])

        for i in range(steps + 1):

            writer.writerow([
                times[i],
                normalized_times[i],
                exact_positions[i, 0],
                exact_positions[i, 1],
                *results["Euler"]["positions"][i],
                *results["Velocity Verlet"]["positions"][i],
                *results["RK4"]["positions"][i],
                results["Euler"]["position_error"][i],
                results["Velocity Verlet"]["position_error"][i],
                results["RK4"]["position_error"][i],
                results["Euler"]["radial_error"][i],
                results["Velocity Verlet"]["radial_error"][i],
                results["RK4"]["radial_error"][i],
            ])

    # Export summary statistics

    summary_path = data_dir / "trajectory_summary.csv"

    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "method",
            "maximum_position_error_m",
            "mean_position_error_m",
            "rms_position_error_m",
            "final_position_error_m",
            "maximum_radial_error_m",
        ])

        for name, stats in statistics.items():

            writer.writerow([
                name,
                stats["maximum_position_error"],
                stats["mean_position_error"],
                stats["rms_position_error"],
                stats["final_position_error"],
                stats["maximum_radial_error"],
            ])

    plt.style.use("default")

    # Figure 1: orbital trajectories

    fig1, ax1 = plt.subplots(figsize=(8, 8))

    for name, (_, color) in methods.items():

        positions = results[name]["positions"]

        ax1.plot(
            positions[:, 0],
            positions[:, 1],
            color=color,
            linewidth=1.8,
            label=name
        )

    ax1.plot(
        exact_positions[:, 0],
        exact_positions[:, 1],
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Analytical solution"
    )

    ax1.scatter(
        0, 0,
        color="#0072B2",
        s=90,
        zorder=5,
        label="Central charge"
    )

    ax1.scatter(
        radius, 0,
        color="black",
        marker="D",
        s=45,
        zorder=5,
        label="Initial position"
    )

    ax1.set_aspect("equal")
    ax1.set_xlabel("x (m)", fontsize=12)
    ax1.set_ylabel("y (m)", fontsize=12)

    ax1.set_title(
        "Orbital Trajectory Comparison",
        fontsize=14
    )

    ax1.grid(
        True,
        linestyle=":",
        alpha=0.35
    )

    ax1.legend(
        loc="center",
        fontsize=10
    )

    fig1.tight_layout()

    fig1.savefig(
        figures_dir / "trajectory_comparison.pdf",
        bbox_inches="tight"
    )

    fig1.savefig(
        figures_dir / "trajectory_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Figure 2: position and radial errors

    fig2, axes = plt.subplots(
        2, 1,
        figsize=(10, 9),
        sharex=True
    )

    for name, (_, color) in methods.items():

        position_error = results[name]["position_error"]

        axes[0].semilogy(
            normalized_times,
            np.where(
                position_error > 0,
                position_error,
                np.nan
            ),
            color=color,
            linewidth=1.6,
            label=name
        )

        axes[1].plot(
            normalized_times,
            results[name]["radial_error"],
            color=color,
            linewidth=1.6,
            label=name
        )

    axes[0].set_title(
        "Euclidean Position Error",
        fontsize=13
    )

    axes[0].set_ylabel(
        "Position error (m)",
        fontsize=11
    )

    axes[1].set_title(
        "Radial Deviation from the Analytical Orbit",
        fontsize=13
    )

    axes[1].set_yscale(
        "symlog",
        linthresh=1e-12
    )

    axes[1].axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=0.8
    )

    axes[1].set_ylabel(
        "Signed radial error (m)",
        fontsize=11
    )

    axes[1].set_xlabel(
        "Time / initial orbital period",
        fontsize=12
    )

    for ax in axes:

        ax.grid(
            True,
            which="both",
            linestyle=":",
            alpha=0.35
        )

        ax.legend(fontsize=10)

    fig2.suptitle(
        "Numerical Trajectory Error Analysis",
        fontsize=14
    )

    fig2.tight_layout()

    fig2.savefig(
        figures_dir / "trajectory_errors.pdf",
        bbox_inches="tight"
    )

    fig2.savefig(
        figures_dir / "trajectory_errors.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nFILES GENERATED")
    print("=" * 65)
    print(csv_path)
    print(summary_path)
    print(figures_dir / "trajectory_comparison.pdf")
    print(figures_dir / "trajectory_errors.pdf")

    plt.show()


if __name__ == "__main__":
    main()
