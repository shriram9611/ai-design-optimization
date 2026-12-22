"""Suggest the next design to check, from ANSYS results stored in a CSV file."""
import csv
import numpy as np
from scipy.optimize import differential_evolution
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

# Edit these to match your SolidWorks part and ANSYS outputs
VARIABLES = ["width_mm", "height_mm"]
OBJECTIVE = "mass_kg"                                   # minimised
LIMITS = {"stress_mpa": 150, "deflection_mm": 5}        # upper limits

with open("designs.csv") as f:
    rows = list(csv.DictReader(f))

def column(name):
    return np.array([float(r[name]) for r in rows])

X = np.column_stack([column(v) for v in VARIABLES])
lo, hi = X.min(axis=0), X.max(axis=0)
scale = lambda x: np.log(x / lo) / np.log(hi / lo)

def fit(name):
    kernel = ConstantKernel() * RBF(np.ones(len(VARIABLES)))
    model = GaussianProcessRegressor(kernel, normalize_y=True, alpha=1e-6)
    return model.fit(scale(X), np.log(column(name)))

models = {name: fit(name) for name in [OBJECTIVE, *LIMITS]}

def predict(name, x):
    return np.exp(models[name].predict([scale(x)])[0])

def cost(x):
    over = sum(max(predict(n, x) / lim - 1, 0) for n, lim in LIMITS.items())
    return predict(OBJECTIVE, x) * (1 + 100 * over)

best = differential_evolution(cost, list(zip(lo, hi)), seed=1, tol=1e-6).x
for name, value in zip(VARIABLES, best):
    print(f"{name}: {value:.2f}")
for name in models:
    print(f"predicted {name}: {predict(name, best):.2f}")
