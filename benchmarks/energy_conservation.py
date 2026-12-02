
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.electrostatics import COULOMB_CONSTANT
from src.energy import calculate_particle_energy

from src.particle_dynamics import (
    simulate_euler,
    simulate_rk4,
    simulate_verlet,
)


def main():

    charges = np.array([-5e-9])

    charge_positions = np.array([
        [0.0, 0.0]
    ])

    particle_charge = 1e-9
    particle_mass = 1e-9

    radius = 2.0

    velocity = np.sqrt(
        COULOMB_CONSTANT
        * abs(charges[0] * particle_charge)
        / (particle_mass * radius)
    )

    initial_state = np.array([
        radius, 0.0, 0.0, velocity
    ])

    period = 2 * np.pi * radius / velocity

    orbits = 100
    steps_per_orbit = 1000

    dt = period / steps_per_orbit
    steps = orbits * steps_per_orbit

    times = np.arange(steps + 1) * dt
    normalized_times = times / period

    methods = {
        "Euler": (simulate_euler, "#D55E00"),
        "Velocity Verlet": (simulate_verlet, "#009E73"),
        "RK4": (simulate_rk4, "#0072B2"),
    }

    results = {}
    statistics = {}

    print("\nLONG-TERM ENERGY CONSERVATION")
    print("=" * 65)
    print(f"Orbital period: {period:.10e} s")
    print(f"Time step: {dt:.10e} s")
    print(f"Total simulation time: {steps * dt:.6f} s")
    print(f"Total steps per method: {steps}")

    for name, (solver, color) in methods.items():

        print(f"\nSimulating {name}...")

        states = solver(
            initial_state,
            dt,
            steps,
            particle_charge,
            particle_mass,
            charges,
            charge_positions
        )

        energies = np.array([
            calculate_particle_energy(
                state,
                particle_charge,
                particle_mass,
                charges,
                charge_positions
            )[2]
            for state in states
        ])

        initial_energy = energies[0]

        signed_error = (
            (energies - initial_energy)
            / abs(initial_energy)
        )

        relative_error = np.abs(signed_error)

        results[name] = {
            "energy": energies,
            "signed_error": signed_error,
            "relative_error": relative_error,
        }

        statistics[name] = {
            "initial_energy": initial_energy,
            "maximum_error": np.max(relative_error),
            "mean_error": np.mean(relative_error),
            "rms_error": np.sqrt(
                np.mean(relative_error**2)
            ),
            "final_error": relative_error[-1],
            "final_signed_error": signed_error[-1],
        }

        print(f"\n{name}")
        print("-" * 50)

        for key, value in statistics[name].items():
            print(f"{key:25s}: {value:.10e}")

    # Output directories

    root = Path(__file__).resolve().parents[1]

    figures_dir = root / "report" / "figures"
    data_dir = root / "report" / "data"

    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Export complete time series

    csv_path = data_dir / "energy_conservation.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "time_s",
            "orbital_periods",
            "euler_energy_J",
            "verlet_energy_J",
            "rk4_energy_J",
            "euler_signed_error",
            "verlet_signed_error",
            "rk4_signed_error",
        ])

        for i in range(steps + 1):

            writer.writerow([
                times[i],
                normalized_times[i],
                results["Euler"]["energy"][i],
                results["Velocity Verlet"]["energy"][i],
                results["RK4"]["energy"][i],
                results["Euler"]["signed_error"][i],
                results["Velocity Verlet"]["signed_error"][i],
                results["RK4"]["signed_error"][i],
            ])

    # Export summary statistics

    summary_path = data_dir / "energy_summary.csv"

    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "method",
            "initial_energy_J",
            "maximum_relative_error",
            "mean_relative_error",
            "rms_relative_error",
            "final_relative_error",
            "final_signed_error",
        ])

        for name, stats in statistics.items():

            writer.writerow([
                name,
                stats["initial_energy"],
                stats["maximum_error"],
                stats["mean_error"],
                stats["rms_error"],
                stats["final_error"],
                stats["final_signed_error"],
            ])

    # Figure 1: absolute relative energy error

    plt.style.use("default")

    fig1, ax1 = plt.subplots(figsize=(10, 6))

    for name, (_, color) in methods.items():

        error = results[name]["relative_error"]

        ax1.semilogy(
            normalized_times,
            np.where(error > 0, error, np.nan),
            color=color,
            linewidth=1.3,
            label=name
        )

    ax1.set_xlabel(
        "Time / initial orbital period",
        fontsize=12
    )

    ax1.set_ylabel(
        "Absolute relative energy error",
        fontsize=12
    )

    ax1.set_title(
        "Long-Term Energy Conservation",
        fontsize=14
    )

    ax1.grid(
        True,
        which="both",
        linestyle=":",
        alpha=0.35
    )

    ax1.legend()
    fig1.tight_layout()

    fig1.savefig(
        figures_dir / "energy_conservation.pdf",
        bbox_inches="tight"
    )

    fig1.savefig(
        figures_dir / "energy_conservation.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Figure 2: signed energy deviation
    fig2, axes = plt.subplots(3, 1, figsize=(8.6, 7.6), sharex=True)

    for ax, name, color in zip(
        axes,
        ("Euler", "Velocity Verlet", "RK4"),
        ("tab:orange", "tab:green", "tab:blue")
    ):
        ax.plot(
            normalized_times,
            results[name]["signed_error"],
            color=color,
            linewidth=1.35
        )
        ax.axhline(
            0.0, color="0.35",
            linestyle="--", linewidth=0.8
        )
        ax.set_title(name, fontsize=11, pad=5)
        ax.grid(True, which="major", alpha=0.22)
        ax.ticklabel_format(
            axis="y", style="sci", scilimits=(0, 0)
        )

    axes[-1].set_xlabel("Time / initial orbital period")

    fig2.supylabel(
        "Signed relative energy error",
        x=0.025, fontsize=10
    )

    fig2.suptitle(
        "Signed Energy Deviation by Numerical Method",
        fontsize=13, y=0.985
    )

    fig2.subplots_adjust(
        left=0.14, right=0.98,
        top=0.92, bottom=0.09, hspace=0.38
    )

    fig2.savefig(
        figures_dir / "energy_deviation.pdf",
        bbox_inches="tight"
    )

    fig2.savefig(
        figures_dir / "energy_deviation.png",
        dpi=220, bbox_inches="tight"
    )

    print("\nFILES GENERATED")
    print("=" * 65)
    print(csv_path)
    print(summary_path)
    print(figures_dir / "energy_conservation.pdf")
    print(figures_dir / "energy_deviation.pdf")

    plt.show()


if __name__ == "__main__":
    main()
