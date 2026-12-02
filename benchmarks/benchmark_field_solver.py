
import csv
import time
import platform
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.grid import create_grid

from src.field_solver import (
    calculate_field_grid,
    calculate_field_grid_vectorized,
)


def measure_time(solver, charges, positions, X, Y):

    start = time.perf_counter()

    solver(charges, positions, X, Y)

    return time.perf_counter() - start


def main():

    charges = np.array([2e-9, -2e-9])

    charge_positions = np.array([
        [-1.0, 0.0],
        [1.0, 0.0]
    ])

    resolutions = [50, 100, 200, 500, 1000]

    repetitions = 5

    results = []
    raw_measurements = []

    print("\nELECTRIC FIELD SOLVER BENCHMARK")
    print("=" * 70)

    print(f"Platform: {platform.platform()}")
    print(f"Processor: {platform.processor()}")
    print(f"Python: {platform.python_version()}")
    print(f"NumPy: {np.__version__}")
    print(f"Repetitions: {repetitions}")

    # Warm-up on a small grid

    X_warm, Y_warm = create_grid(
        -5, 5, -5, 5, 20
    )

    calculate_field_grid(
        charges, charge_positions, X_warm, Y_warm
    )

    calculate_field_grid_vectorized(
        charges, charge_positions, X_warm, Y_warm
    )

    for resolution in resolutions:

        print(f"\nResolution: {resolution} x {resolution}")
        print("-" * 60)

        X, Y = create_grid(
            -5, 5, -5, 5, resolution
        )

        # Numerical equivalence validation

        Ex_original, Ey_original = calculate_field_grid(
            charges, charge_positions, X, Y
        )

        Ex_vectorized, Ey_vectorized = (
            calculate_field_grid_vectorized(
                charges, charge_positions, X, Y
            )
        )

        equivalent = (
            np.allclose(
                Ex_original,
                Ex_vectorized,
                rtol=1e-10,
                atol=1e-10,
                equal_nan=True
            )
            and
            np.allclose(
                Ey_original,
                Ey_vectorized,
                rtol=1e-10,
                atol=1e-10,
                equal_nan=True
            )
        )

        if not equivalent:

            raise RuntimeError(
                "Numerical equivalence validation failed."
            )

        error = np.hypot(
            Ex_original - Ex_vectorized,
            Ey_original - Ey_vectorized
        )

        maximum_difference = np.max(
            error[np.isfinite(error)]
        )

        print("Numerical validation: PASSED")

        print(
            f"Maximum field difference: "
            f"{maximum_difference:.10e} N/C"
        )

        del Ex_original, Ey_original
        del Ex_vectorized, Ey_vectorized
        del error

        original_times = []
        vectorized_times = []

        # Alternate execution order to reduce timing bias

        for repetition in range(repetitions):

            if repetition % 2 == 0:

                original_time = measure_time(
                    calculate_field_grid,
                    charges, charge_positions, X, Y
                )

                vectorized_time = measure_time(
                    calculate_field_grid_vectorized,
                    charges, charge_positions, X, Y
                )

            else:

                vectorized_time = measure_time(
                    calculate_field_grid_vectorized,
                    charges, charge_positions, X, Y
                )

                original_time = measure_time(
                    calculate_field_grid,
                    charges, charge_positions, X, Y
                )

            original_times.append(original_time)
            vectorized_times.append(vectorized_time)

            raw_measurements.append([
                resolution,
                resolution**2,
                repetition + 1,
                original_time,
                vectorized_time,
            ])

            print(
                f"Run {repetition + 1}/{repetitions}: "
                f"Original = {original_time:.6f} s, "
                f"Vectorized = {vectorized_time:.6f} s"
            )

        original_times = np.array(original_times)
        vectorized_times = np.array(vectorized_times)

        original_mean = np.mean(original_times)
        vectorized_mean = np.mean(vectorized_times)

        original_median = np.median(original_times)
        vectorized_median = np.median(vectorized_times)

        original_std = np.std(
            original_times, ddof=1
        )

        vectorized_std = np.std(
            vectorized_times, ddof=1
        )

        speedup = original_mean / vectorized_mean

        reduction = (
            1 - vectorized_mean / original_mean
        ) * 100

        results.append({
            "resolution": resolution,
            "grid_points": resolution**2,
            "original_mean_s": original_mean,
            "original_median_s": original_median,
            "original_std_s": original_std,
            "vectorized_mean_s": vectorized_mean,
            "vectorized_median_s": vectorized_median,
            "vectorized_std_s": vectorized_std,
            "speedup": speedup,
            "time_reduction_percent": reduction,
            "maximum_difference_N_per_C": maximum_difference,
            "validation_passed": equivalent,
        })

        print("\nSUMMARY")

        print(
            f"Original: "
            f"{original_mean:.6f} +/- "
            f"{original_std:.6f} s"
        )

        print(
            f"Vectorized: "
            f"{vectorized_mean:.6f} +/- "
            f"{vectorized_std:.6f} s"
        )

        print(f"Speedup: {speedup:.2f}x")
        print(f"Time reduction: {reduction:.2f}%")

    # Extract benchmark results

    grid_points = np.array([
        row["grid_points"] for row in results
    ])

    original_means = np.array([
        row["original_mean_s"] for row in results
    ])

    vectorized_means = np.array([
        row["vectorized_mean_s"] for row in results
    ])

    original_stds = np.array([
        row["original_std_s"] for row in results
    ])

    vectorized_stds = np.array([
        row["vectorized_std_s"] for row in results
    ])

    speedups = np.array([
        row["speedup"] for row in results
    ])

    # Empirical computational scaling

    original_fit = np.polyfit(
        np.log(grid_points),
        np.log(original_means),
        1
    )

    vectorized_fit = np.polyfit(
        np.log(grid_points),
        np.log(vectorized_means),
        1
    )

    original_order = original_fit[0]
    vectorized_order = vectorized_fit[0]

    print("\nEMPIRICAL COMPUTATIONAL SCALING")
    print("=" * 70)

    print(
        f"Original solver exponent: "
        f"{original_order:.4f}"
    )

    print(
        f"Vectorized solver exponent: "
        f"{vectorized_order:.4f}"
    )

    # Output directories

    root = Path(__file__).resolve().parents[1]

    figures_dir = root / "report" / "figures"
    data_dir = root / "report" / "data"

    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Export summary statistics

    summary_path = data_dir / "field_solver_benchmark.csv"

    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    # Export individual timing measurements

    raw_path = data_dir / "field_solver_raw_timings.csv"

    with raw_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "resolution",
            "grid_points",
            "repetition",
            "original_time_s",
            "vectorized_time_s",
        ])

        writer.writerows(raw_measurements)

    # Save experimental environment

    environment_path = data_dir / "benchmark_environment.txt"

    environment_path.write_text(
        f"Platform: {platform.platform()}\n"
        f"Processor: {platform.processor()}\n"
        f"Python: {platform.python_version()}\n"
        f"NumPy: {np.__version__}\n"
        f"Repetitions: {repetitions}\n"
        f"Original scaling exponent: {original_order:.6f}\n"
        f"Vectorized scaling exponent: {vectorized_order:.6f}\n",
        encoding="utf-8"
    )

    plt.style.use("default")

    # Figure 1: execution time and scaling

    fig1, ax1 = plt.subplots(figsize=(9, 6))

    ax1.errorbar(
        grid_points,
        original_means,
        yerr=original_stds,
        color="#D55E00",
        marker="o",
        linewidth=1.8,
        capsize=4,
        label=f"Original solver (p = {original_order:.2f})"
    )

    ax1.errorbar(
        grid_points,
        vectorized_means,
        yerr=vectorized_stds,
        color="#0072B2",
        marker="s",
        linewidth=1.8,
        capsize=4,
        label=f"Vectorized solver (p = {vectorized_order:.2f})"
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")

    ax1.set_xlabel(
        "Number of grid points",
        fontsize=12
    )

    ax1.set_ylabel(
        "Mean execution time (s)",
        fontsize=12
    )

    ax1.set_title(
        "Computational Performance of Electric Field Solvers",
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
        figures_dir / "field_solver_performance.pdf",
        bbox_inches="tight"
    )

    fig1.savefig(
        figures_dir / "field_solver_performance.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Figure 2: computational speedup

    fig2, ax2 = plt.subplots(figsize=(9, 6))

    labels = [
        f"{n} x {n}" for n in resolutions
    ]

    bars = ax2.bar(
        labels,
        speedups,
        color="#0072B2",
        width=0.6
    )

    ax2.bar_label(
        bars,
        labels=[
            f"{value:.2f}x" for value in speedups
        ],
        padding=5,
        fontsize=11
    )

    ax2.set_ylim(
        0,
        np.max(speedups) * 1.2
    )

    ax2.set_xlabel(
        "Grid resolution",
        fontsize=12
    )

    ax2.set_ylabel(
        "Speedup factor",
        fontsize=12
    )

    ax2.set_title(
        "Speedup Achieved through NumPy Vectorization",
        fontsize=14
    )

    ax2.grid(
        True,
        axis="y",
        linestyle=":",
        alpha=0.35
    )

    ax2.set_axisbelow(True)

    fig2.tight_layout()

    fig2.savefig(
        figures_dir / "field_solver_speedup.pdf",
        bbox_inches="tight"
    )

    fig2.savefig(
        figures_dir / "field_solver_speedup.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nFILES GENERATED")
    print("=" * 70)

    print(summary_path)
    print(raw_path)
    print(environment_path)
    print(figures_dir / "field_solver_performance.pdf")
    print(figures_dir / "field_solver_speedup.pdf")

    plt.show()


if __name__ == "__main__":
    main()
