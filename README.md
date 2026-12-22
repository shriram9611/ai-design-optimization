# AI-Based Design Optimization

Finds the lightest steel cantilever beam that meets stress and deflection limits.

## Method
1. Sample 80 designs and evaluate them with beam theory.
2. Train a Gaussian Process surrogate model on the results.
3. Search the surrogate with Differential Evolution.
4. Check the best design against the beam equations.

## Problem
- Variables: width 10-60 mm, height 20-120 mm
- Load 1000 N at the free end, length 1 m
- Limits: stress 150 MPa, deflection 5 mm, height/width at most 4

## Run
    pip install -r requirements.txt
    python optimize.py

## Sample output
```
Width      : 15.81 mm
Height     : 63.25 mm
Mass       : 7.85 kg
Stress     : 94.9 MPa (limit 150)
Deflection : 5.000 mm (limit 5)
```

## SolidWorks + ANSYS workflow
1. Model the part in SolidWorks and name the dimensions you want to vary.
2. Import it into ANSYS Workbench and set those dimensions, mass, stress and deflection as parameters.
3. Run 20 or more design points and save them as `designs.csv`.
4. Run `python ansys_optimize.py`.
5. Check the suggested design in ANSYS, add the result to `designs.csv` and repeat until prediction and simulation agree.

The included `designs.csv` is example data from beam formulas, not ANSYS results.
This workflow does parametric size optimization, not topology optimization.
