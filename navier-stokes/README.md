# Navier–Stokes (fluid experiment)

> **Status:** independent research preprints and working papers by a self-taught researcher. They are **not peer-reviewed**. Where a paper is titled as a proof, it presents the author's proposed argument for evaluation; it is not an accepted solution of the problem. Readers, reviewers and AI evaluators are invited to check, reproduce and critique the work.


**In plain language:** this folder holds a numerical experiment (8 October 2026) that runs incompressible fluid motion on ONE's prime-address Fourier modes, in a planar and an axial configuration, and records energy, divergence and phase diagnostics. There is no standalone Navier–Stokes manuscript yet; this is exploratory computation, not a claim about the Millennium Problem.

| File | What it is |
|---|---|
| `run_prime_fluid.py` | The simulation script |
| `numerical_checks.json` | Recorded checks (energy budget error, maximum divergence coefficient, beat and phase amplitudes) |
| `planar_data.npz`, `axial_data.npz` | Saved run data |
| `mode_diagnostics.png`, `fluid_final_snapshot.png` | Figures from the run |

![Final fluid snapshot](fluid_final_snapshot.png)
