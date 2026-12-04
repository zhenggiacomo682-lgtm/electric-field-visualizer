# Electric Field Simulator

An interactive scientific computing application for visualizing
electrostatic fields and investigating charged-particle dynamics
in a two-dimensional plane.

## Overview

The project combines computational electrostatics, numerical
integration and interactive scientific visualization.

Users can configure multiple point charges, inspect electric
fields and potentials, and simulate the motion of a test particle
under electrostatic forces.

## Features

- Interactive positive and negative point charges
- Electric field streamlines
- Electric potential and equipotential contours
- Combined field and potential visualization
- Logarithmic electric field color scale
- Interactive field and potential probe
- Configurable test-particle initial conditions
- Euler, fourth-order Runge-Kutta and Verlet integrators
- Real-time trajectory visualization
- Kinetic, potential and total energy monitoring
- Interactive zoom and domain controls
- Asynchronous field rendering
- Numba-accelerated numerical computations

## Mathematical Model

The simulator considers point charges in three-dimensional
electrostatics, with positions and motion restricted to a
two-dimensional plane.

### Electric Field

The electric field is calculated using Coulomb's law and
the superposition principle:

$$
\mathbf{E}(\mathbf{r}) =
\frac{1}{4\pi\varepsilon_0}
\sum_{i=1}^{N}
q_i
\frac{\mathbf{r}-\mathbf{r}_i}
{\|\mathbf{r}-\mathbf{r}_i\|^3}
$$

### Electric Potential

$$
V(\mathbf{r}) =
\frac{1}{4\pi\varepsilon_0}
\sum_{i=1}^{N}
\frac{q_i}{\|\mathbf{r}-\mathbf{r}_i\|}
$$

The electric field and potential satisfy:

$$
\mathbf{E}=-\nabla V
$$

### Particle Dynamics

The test particle evolves according to Newton's second law:

$$
m\frac{d^2\mathbf{r}}{dt^2}
=q\mathbf{E}(\mathbf{r})
$$

The corresponding first-order system is:

$$
\frac{d\mathbf{r}}{dt}=\mathbf{v}
$$

$$
\frac{d\mathbf{v}}{dt}
=\frac{q}{m}\mathbf{E}(\mathbf{r})
$$

### Energy Conservation

For stationary source charges, the mechanical energy is:

$$
H=\frac{1}{2}m\|\mathbf{v}\|^2+qV(\mathbf{r})
$$

The numerical evolution of this quantity provides a useful
diagnostic for assessing integration accuracy.

## Numerical Methods

| Method | Global order | Characteristics |
|--------|--------------|-----------------|
| Explicit Euler | 1 | Simple baseline integrator |
| Runge-Kutta 4 | 4 | High accuracy for smooth trajectories |
| Verlet | 2 | Suitable for conservative mechanical systems |

## Installation

Clone this repository and open its root directory.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

### Controls

1. Add positive or negative source charges.
2. Drag charges or edit their numerical parameters.
3. Select the electric field, potential or combined view.
4. Right-click the graph to place a measurement probe.
5. Place a test particle and configure its initial conditions.
6. Select a numerical integrator and start the simulation.
7. Monitor the trajectory, velocity and mechanical energy.

## Project Structure

```text
electric-field-visualizer/
    main.py
    requirements.txt
    src/
    tests/
    benchmarks/
```

The source directory contains the electrostatic model,
field solvers, numerical integration methods, particle
dynamics and graphical application.

## Numerical Validation

The project includes numerical tests covering electrostatics,
field superposition, potential, energy, particle dynamics
and integration methods.

Benchmark scripts are provided to investigate computational
performance, numerical convergence and energy conservation.

## Limitations

- Source charges are prescribed rather than dynamically coupled.
- The test particle does not modify the source electric field.
- Point-charge singularities require numerical safeguards.
- Magnetic forces, radiation and relativistic effects are neglected.
- Numerical accuracy depends on the integration method and time step.
- Energy conservation is not expected when source charges are moved
  externally during a simulation.

## Technologies

Python, NumPy, SciPy, Numba, Matplotlib, PyQtGraph,
PySide6 and Pillow.

## License

See the LICENSE file for licensing information.

## Performance Benchmarks

Measured locally on Windows using Python 3.14.3.

### Vectorized Field Solver

Mean timings from `report/data/field_solver_benchmark.csv`.

| Grid resolution | Original solver | Vectorized solver | Speedup |
|---|---:|---:|---:|
| 1000 x 1000 | 12.843188 s | 0.158210 s | 81.18x |

### Matplotlib Rendering Benchmark

| Method | Frame time | FPS |
|---|---:|---:|
| Full rendering | 78.6733 ms | 12.71 |
| Blitting | 2.4054 ms | 415.73 |

Rendering speedup: 32.71x.

This benchmark evaluates the Matplotlib rendering
implementation, not the final PyQtGraph interface.

### Numerical Accuracy

| Integrator | Position error in orbital test |
|---|---:|
| Euler | 7.17065e-1 m |
| Verlet | 1.65364e-4 m |
| RK4 | 4.64952e-10 m |

Maximum relative energy error for Verlet: 3.89608e-10.

All 10 numerical test modules executed successfully.
Rendering benchmark validation: PASSED.


## Technical Report

The mathematical formulation, numerical methods, convergence analysis,
energy conservation experiments and computational benchmarks are
documented in the accompanying technical report.

[Read the full technical report (PDF)](report/report-electric.pdf)

