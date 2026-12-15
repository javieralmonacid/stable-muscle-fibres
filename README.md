# Stability of Hill-type muscle fibres

This repository has the code and the Jupyter notebook that make the figures for our study of the stability of Hill-type muscle fibres during isometric contractions.

A muscle fibre is modelled as a chain of $N$ contractile segments in series, joined by $N-1$ point masses. Both ends of the fibre are held fixed at a prescribed whole-muscle stretch $\lambda_M$. Each segment produces a force from Hill-type active force-length, passive force-length and force-velocity curves. The initial positions of the masses are perturbed slightly, and the resulting system of ODEs is integrated in time to see whether the segment stretches $\lambda_i$ return to the uniform state or move apart.

The main findings that the notebook reproduces:

- **Hill-type segments alone are unstable** on the descending limb of the force-length curve. For $\lambda_M > 1$, the segments split into a short group and a long group instead of staying at a uniform length.
- **Adding a small fraction of a base material restores stability.** The base material is a compressible neo-Hookean solid in parallel with the Hill-type elements, with fraction $\chi_{BM}$. The total segment force is

  $$F = (1-\chi_{BM})\,F_0\,\big(F_A(\lambda)\,F_V(\dot\varepsilon) + F_P(\lambda)\big) + \chi_{BM}\,F_0\,F_{NH}(\lambda).$$

  Above a critical value of $\chi_{BM}$, the segment stretches converge to the uniform state $\lambda_i = \lambda_M$.

The model is described in more detail in:

> J. A. Almonacid Paredes. *On the nonlinear elastodynamics of skeletal muscle tissue.* PhD thesis, Department of Mathematics, Simon Fraser University, 2025. [PDF](https://www.sfu.ca/~javiera/files/thesis-javier-almonacid-2025-06-24.pdf)

Head over to [github.com/javieralmonacid/stable-muscle-fibres](https://github.com/javieralmonacid/stable-muscle-fibres) to find the latest version of this work, including a link to the published article.

## Repository layout

```
.
├── stability_analysis.ipynb        # Runs every simulation and makes the paper figures
├── src/stable_muscle_fibres/
│   ├── ode_solvers.py              # Multi-mass ODE model and solver (main_solver)
│   └── force_relationships/
│       └── force_curves.py         # Active/passive force-length and force-velocity curves
├── pyproject.toml
└── LICENSE
```

### `stable_muscle_fibres.ode_solvers`

- `main_solver(total_length, total_stretch, noise_percent, n_masses, muscle_mass, FM, segment_length, strain_rate_naught, Tend, dt)` sets up an isometric contraction at stretch `total_stretch`. It perturbs the initial mass positions with seeded Gaussian noise and integrates the system with SciPy's `solve_ivp` (BDF method). It returns the `OdeResult` and a matrix of segment stretches, with one row per segment and one column per time step.
- `FM(t, lm, vm)` is any user-supplied force law. It takes normalized length and velocity and returns a force in newtons. This makes it easy to swap the Hill-only model for the Hill + base material model, or for any other model.

### `stable_muscle_fibres.force_relationships`

- `force_length_active(lm)`, `force_length_passive(lm)` and `force_velocity(vm)` are cubic-spline versions of the Bézier curves in Ross & Wakeling (2016), *Biology Letters* 12:20151041. They are ported from the MATLAB code in [sfu-nml/force-relationships](https://github.com/sfu-nml/force-relationships).

## Requirements

- Python ≥ 3.11
- `numpy`, `scipy`, `matplotlib`
- Jupyter, to run the notebook
- A working LaTeX installation. The notebook sets `text.usetex = True` for the figure fonts. If you have no LaTeX, set that option to `False` in the first cell.

## Getting started

```bash
git clone <repo-url>
cd stable-muscle-fibres

python -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib jupyter

jupyter notebook stability_analysis.ipynb
```

You do not need to install the package itself: the first cell of the notebook adds `src/` to `sys.path`. If you want to import `stable_muscle_fibres` from somewhere else, run `pip install -e .` from the repository root.

## Reproducing the figures

Run `stability_analysis.ipynb` from top to bottom. Each figure is saved as a PDF in the repository root:

| File        | Contents                                                                                         |
|-------------|--------------------------------------------------------------------------------------------------|
| `Fig3.pdf`  | Hill-only model: segment stretches over time for $\lambda_M = 0.85,\ 1.15,\ 1.45$ (unstable)     |
| `Fig5a.pdf` | Active, passive and base material force components for the chosen $\chi_{BM}$                   |
| `Fig5b.pdf` | Total force–stretch curve for $\chi_{BM} \in \{0, 0.02, 0.03, 0.04, 0.05\}$                     |
| `Fig6.pdf`  | Hill + neo-Hookean model ($\chi_{BM} = 0.04$): segment stretches for the same three $\lambda_M$  |
| `Fig7.pdf`  | Segment stretches at $\lambda_M = 1.15$ for increasing $\chi_{BM}$ (35 s simulations)            |

The default parameters used in the notebook are 16 segments, a muscle length of 0.3 m, a muscle mass of 1 kg, $F_0 = 525$ N, a maximum strain rate of 5 s⁻¹, Poisson's ratio 0.499, a Young's modulus of 100 kPa and a maximum isometric stress of 200 kPa. The initial perturbation uses a fixed random seed (`1234`), so the runs can be reproduced exactly.

## Citation

If you use this code, please cite the article above (or the thesis, if the article hasn't been published yet).

## License

This project is released under the [MIT License](LICENSE).
