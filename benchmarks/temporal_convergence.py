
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

    charges = np.array([-5e-9])
    charge_positions = np.array([[0.0, 0.0]])

    particle_charge = 1e-9
    particle_mass = 1e-9
    radius = 2.0

    speed = np.sqrt(
        COULOMB_CONSTANT
        * abs(charges[0] * particle_charge)
        / (particle_mass * radius)
    )

    period = 2 * np.pi * radius / speed

    initial_state = np.array([
        radius, 0.0, 0.0, speed
    ])

    step_counts = np.array([
        100, 200, 400, 800,
        1600, 3200, 6400, 12800
    ])

    time_steps = period / step_counts

    methods = {
        "Euler": simulate_euler,
        "Velocity Verlet": simulate_verlet,
        "RK4": simulate_rk4,
    }

    theoretical_orders = {
        "Euler": 1,
        "Velocity Verlet": 2,
        "RK4": 4,
    }

    errors = {
        name: [] for name in methods
    }

    print("\nTEMPORAL CONVERGENCE ANALYSIS")
    print("=" * 65)
    print(f"Orbital period: {period:.8f} s")
    print(f"Initial radius: {radius:.2f} m")
    print(f"Initial speed: {speed:.8f} m/s")

    for steps, dt in zip(step_counts, time_steps):

        steps = int(steps)

        theta = np.linspace(
            0, 2 * np.pi, steps + 1
        )

        exact_positions = np.column_stack([
            radius * np.cos(theta),
            radius * np.sin(theta)
        ])

        print(f"\nSteps: {steps}")
        print(f"Time step: {dt:.10e} s")

        for name, solver in methods.items():

            states = solver(
                initial_state,
                dt,
                steps,
                particle_charge,
                particle_mass,
                charges,
                charge_positions
            )

            error = np.max(
                np.linalg.norm(
                    states[:, :2] - exact_positions,
                    axis=1
                )
            )

            errors[name].append(error)

            print(f"{name:16s}: {error:.10e} m")

    orders = {}

    # Use finer steps for Euler and Verlet.
    # Exclude the two finest RK4 steps from the fit
    # to reduce the influence of floating-point errors.

    fit_ranges = {
        "Euler": slice(3, None),
        "Velocity Verlet": slice(3, None),
        "RK4": slice(0, 6),
    }

    print("\nESTIMATED CONVERGENCE ORDERS")
    print("=" * 65)

    for name in methods:

        fit_range = fit_ranges[name]

        orders[name] = np.polyfit(
            np.log(time_steps[fit_range]),
            np.log(np.array(errors[name])[fit_range]),
            1
        )[0]

        print(
            f"{name:16s} "
            f"theoretical = {theoretical_orders[name]} | "
            f"experimental = {orders[name]:.4f}"
        )

    # Output directories

    root = Path(__file__).resolve().parents[1]

    figures_dir = root / "report" / "figures"
    data_dir = root / "report" / "data"

    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Export numerical results

    csv_path = data_dir / "temporal_convergence.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "steps",
            "time_step_s",
            "euler_error_m",
            "verlet_error_m",
            "rk4_error_m",
        ])

        for i, steps in enumerate(step_counts):

            writer.writerow([
                steps,
                time_steps[i],
                errors["Euler"][i],
                errors["Velocity Verlet"][i],
                errors["RK4"][i],
            ])

    # Publication-quality figure

    plt.style.use("default")

    fig, ax = plt.subplots(figsize=(9, 6))

    styles = {
        "Euler": ("#D55E00", "o"),
        "Velocity Verlet": ("#009E73", "^"),
        "RK4": ("#0072B2", "s"),
    }

    for name in methods:

        color, marker = styles[name]

        ax.loglog(
            time_steps,
            errors[name],
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=5,
            label=f"{name} (p = {orders[name]:.2f})"
        )

        # Theoretical reference slope

        p = theoretical_orders[name]

        reference = (
            errors[name][3]
            * (time_steps / time_steps[3]) ** p
        )

        ax.loglog(
            time_steps,
            reference,
            linestyle="--",
            color=color,
            linewidth=1.2,
            alpha=0.55,
            label=f"Reference: order {p}"
        )

    ax.set_xlabel("Time step (s)", fontsize=12)
    ax.set_ylabel("Maximum position error (m)", fontsize=12)

    ax.set_title(
        "Temporal Convergence of Numerical Integrators",
        fontsize=14
    )

    ax.grid(
        True,
        which="both",
        linestyle=":",
        alpha=0.35
    )

    ax.legend(fontsize=9)
    fig.tight_layout()

    pdf_path = figures_dir / "temporal_convergence.pdf"
    png_path = figures_dir / "temporal_convergence.png"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")

    print("\nFILES GENERATED")
    print("=" * 65)
    print(csv_path)
    print(pdf_path)
    print(png_path)

    plt.show()


if __name__ == "__main__":
    main()
