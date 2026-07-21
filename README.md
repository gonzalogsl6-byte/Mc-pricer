# Mc-pricer

A Monte Carlo options pricing engine with a C++17 simulation core and a Python analytics layer (via pybind11), pricing European options under both geometric Brownian motion and the Heston stochastic-volatility model.

## What it does

- **Black-Scholes closed-form pricing** as ground truth for validation.
- **Monte Carlo European option pricing** (plain, antithetic variates, control variates), validated against the closed-form solution across 1M+ paths (10.47 vs 10.45, within the 95% confidence interval).
- **Greeks estimation** (Delta, Vega) via three independent methods — pathwise, likelihood-ratio, and finite-difference — cross-checked against analytic Black-Scholes values.
- **Heston stochastic-volatility model**, simulated via Euler discretisation.
  - Validated against Black-Scholes in the degenerate case (vol-of-vol = 0).
  - Under realistic parameters that violate the Feller condition, the naive Euler scheme produces negative variances (66,988 in testing); a **full-truncation scheme** resolves this while returning valid prices.
- **Convergence analysis** in Python, confirming the theoretical O(N^-1/2) Monte Carlo error decay.

## Structure

```
src/            Core C++ pricing logic (Black-Scholes, Monte Carlo, Greeks, Heston)
bindings/       pybind11 bindings exposing the C++ core to Python
python/         Python analytics: variance reduction comparison, convergence study
report/         Generated plots (e.g. convergence.png)
CMakeLists.txt  Build configuration for the C++ executable and Python module
```

## Building

Requires CMake 3.15+, a C++17 compiler, and `pybind11` (for the Python module).

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

This builds:
- `pricer` — a standalone executable running the C++ pricing/Greeks/Heston phases.
- `mc_cpp` — a Python extension module (output to `python/`) used by the analytics scripts.

## Running the Python analytics

```bash
python python/fase4.py
```

Compares variance-reduction techniques and produces the convergence plot in `report/`.
