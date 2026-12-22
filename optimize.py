"""AI-based design optimization of a steel cantilever beam.

A Gaussian Process learns stress and deflection from sample designs, then
Differential Evolution searches it for the lightest safe cross-section.
"""
import numpy as np
from scipy.optimize import differential_evolution
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

P, L = 1000.0, 1.0                  # end load (N), length (m)
E, RHO = 200e9, 7850.0              # Young's modulus (Pa), density (kg/m^3)
MAX_STRESS, MAX_DEFL = 150e6, 0.005  # limits: Pa, m
BOUNDS = [(10, 60), (20, 120)]      # width, height (mm)

def simulate(x):
    """Physics model (stands in for a costly simulation or experiment)."""
    b, h = np.atleast_2d(x).T / 1000
    stress = 6 * P * L / (b * h**2)
    defl = 4 * P * L**3 / (E * b * h**3)
    return np.column_stack([stress, defl])

def mass(x):
    return RHO * L * (x[0] / 1000) * (x[1] / 1000)

def train(n=80, seed=42):
    lo, hi = np.array(BOUNDS).T
    X = np.random.default_rng(seed).uniform(lo, hi, (n, 2))
    kernel = ConstantKernel() * RBF([1.0, 1.0])
    model = GaussianProcessRegressor(kernel, normalize_y=True, alpha=1e-8)
    return model.fit(np.log(X), np.log(simulate(X)))

def optimize(model, seed=42):
    limits = np.log([MAX_STRESS, MAX_DEFL])

    def cost(x):
        pred = model.predict(np.log([x]))[0]
        violation = np.maximum(pred - limits, 0).sum()
        slender = max(x[1] / x[0] - 4, 0)   # keep height <= 4 x width
        return mass(x) + 1000 * (violation + slender)

    return differential_evolution(cost, BOUNDS, seed=seed, tol=1e-7).x

if __name__ == "__main__":
    best = optimize(train())
    stress, defl = simulate(best)[0]
    print(f"Width      : {best[0]:.2f} mm")
    print(f"Height     : {best[1]:.2f} mm")
    print(f"Mass       : {mass(best):.2f} kg")
    print(f"Stress     : {stress/1e6:.1f} MPa (limit {MAX_STRESS/1e6:.0f})")
    print(f"Deflection : {defl*1000:.3f} mm (limit {MAX_DEFL*1000:.0f})")
