# Numerical derivatives and gradient checks

How does the step size affect derivative estimates, and how closely do analytical gradients match numerical ones?

## Data and approach

The [Python exercise](https://github.com/aruzhan1919/topology_derivatives_homework_ml_school/blob/programming-exercise-1/homework3.py) plots three norm balls, checks Jacobians and a sigmoid squared-loss gradient at seeded random points, and differentiates x³ at x = 1. No external data is required.

## Results

In the [saved run](https://github.com/aruzhan1919/topology_derivatives_homework_ml_school/blob/programming-exercise-1/output.txt), the largest absolute discrepancy across the three checks was 2.086 × 10⁻¹⁰. The best sampled forward step was 10⁻⁸ (error 3.97 × 10⁻⁹). The central difference reached 8.03 × 10⁻¹¹ at 10⁻⁶.

![Error by step size](https://raw.githubusercontent.com/aruzhan1919/topology_derivatives_homework_ml_school/programming-exercise-1/finite_differences.png)

[Compare the three norm balls](https://github.com/aruzhan1919/topology_derivatives_homework_ml_school/blob/programming-exercise-1/norms.png)

## Run locally

The implementation lives on `programming-exercise-1`. From a fresh clone with Python and a virtual environment, run the following to regenerate both figures and print the checks.

```bash
git switch programming-exercise-1
python -m pip install numpy matplotlib
python homework3.py
```
