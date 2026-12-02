
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.grid import create_grid
from src.field_solver import (
    calculate_field_grid_vectorized,
    calculate_potential_grid,
)
from src.numerical_methods import calculate_field_from_potential


def main():

    charges = np.array([2e-9, -2e-9])

    charge_positions = np.array([
        [-1.0, 0.0],
        [1.0, 0.0]
    ])

    resolutions = [50, 100, 200, 500, 1000]

    exclusion_radius = 0.5

    grid_spacings = []
    mean_errors = []
    max_errors = []
    valid_points = []

    print("\nSPATIAL CONVERGENCE ANALYSIS")
    print("=" * 65)

    for resolution in resolutions:

        X, Y = create_grid(
            -5, 5, -5, 5, resolution
        )

        h = X[0, 1] - X[0, 0]

        # Direct electric field from Coulomb's law

        Ex, Ey = calculate_field_grid_vectorized(
            charges, charge_positions, X, Y
        )

        # Electric potential

        V = calculate_potential_grid(
            charges, charge_positions, X, Y
        )

        # Electric field from numerical differentiation

        Ex_num, Ey_num = calculate_field_from_potential(
            V, X, Y
        )

        # Pointwise Euclidean error

        error = np.sqrt(
            (Ex - Ex_num)**2 +
            (Ey - Ey_num)**2
        )

        # Exclude non-finite values and regions
        # close to point-charge singularities

        mask = np.isfinite(error)

        for position in charge_positions:

            distance = np.sqrt(
                (X - position[0])**2 +
                (Y - position[1])**2
            )

            mask &= distance > exclusion_radius

        mean_error = np.mean(error[mask])
        max_error = np.max(error[mask])

        grid_spacings.append(h)
        mean_errors.append(mean_error)
        max_errors.append(max_error)
        valid_points.append(np.count_nonzero(mask))

        print(f"\nResolution: {resolution} x {resolution}")
        print(f"Grid spacing: {h:.10e} m")
        print(f"Mean error: {mean_error:.10e} N/C")
        print(f"Maximum error: {max_error:.10e} N/C")
        print(f"Valid grid points: {valid_points[-1]}")

    grid_spacings = np.array(grid_spacings)
    mean_errors = np.array(mean_errors)
    max_errors = np.array(max_errors)

    # Estimate convergence orders using
    # log-log linear regression

    mean_order = np.polyfit(
        np.log(grid_spacings),
        np.log(mean_errors),
        1
    )[0]

    max_order = np.polyfit(
        np.log(grid_spacings),
        np.log(max_errors),
        1
    )[0]

    print("\nESTIMATED CONVERGENCE ORDERS")
    print("=" * 65)
    print("Theoretical order: 2")
    print(f"Mean error order: {mean_order:.4f}")
    print(f"Maximum error order: {max_order:.4f}")

    # Second-order reference curves

    mean_reference = mean_errors[-1] * (
        grid_spacings / grid_spacings[-1]
    )**2

    max_reference = max_errors[-1] * (
        grid_spacings / grid_spacings[-1]
    )**2

    # Output directories

    root = Path(__file__).resolve().parents[1]

    figures_dir = root / "report" / "figures"
    data_dir = root / "report" / "data"

    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Export experimental data

    csv_path = data_dir / "spatial_convergence.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "resolution",
            "grid_spacing_m",
            "mean_error_N_per_C",
            "maximum_error_N_per_C",
            "valid_grid_points",
        ])

        for i, resolution in enumerate(resolutions):

            writer.writerow([
                resolution,
                grid_spacings[i],
                mean_errors[i],
                max_errors[i],
                valid_points[i],
            ])

    # Publication-quality figure

    plt.style.use("default")

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.loglog(
        grid_spacings,
        mean_errors,
        color="#0072B2",
        marker="o",
        linewidth=1.8,
        markersize=6,
        label=f"Mean error (p = {mean_order:.2f})"
    )

    ax.loglog(
        grid_spacings,
        max_errors,
        color="#D55E00",
        marker="s",
        linewidth=1.8,
        markersize=6,
        label=f"Maximum error (p = {max_order:.2f})"
    )

    ax.loglog(
        grid_spacings,
        mean_reference,
        color="#0072B2",
        linestyle="--",
        linewidth=1.2,
        alpha=0.55,
        label="Mean error: second-order reference"
    )

    ax.loglog(
        grid_spacings,
        max_reference,
        color="#D55E00",
        linestyle="--",
        linewidth=1.2,
        alpha=0.55,
        label="Maximum error: second-order reference"
    )

    ax.set_xlabel(
        "Grid spacing h (m)",
        fontsize=12
    )

    ax.set_ylabel(
        "Absolute electric field error (N/C)",
        fontsize=12
    )

    ax.set_title(
        "Spatial Convergence of Electric Field Reconstruction",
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

    pdf_path = figures_dir / "spatial_convergence.pdf"
    png_path = figures_dir / "spatial_convergence.png"

    fig.savefig(pdf_path, bbox_inches="tight")

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nFILES GENERATED")
    print("=" * 65)
    print(csv_path)
    print(pdf_path)
    print(png_path)

    plt.show()


if __name__ == "__main__":
    main()
