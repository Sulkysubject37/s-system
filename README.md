# Non-Markovian Manifold Weak-Form S-System Engine

Standalone Zig engine and C-ABI shared library (`libssystem`) for discovering sparse, dropout-regularized Biochemical Systems Theory (S-system) differential equations directly from **unpaired single-cell snapshots**, **static velocity cohorts**, and **longitudinal trajectories**.

## Mathematical & Algorithmic Core

- **Dropout-Regularized S-System (`src/s_system.zig`):** Evaluates
  $$F_i(\mathbf{z}) = \alpha_i \exp\!\left(\sum_{j=1}^{K+P} g_{ij} \ln z_{j,\text{eff}}\right) - \beta_i \exp\!\left(\sum_{j=1}^{K+P} h_{ij} \ln z_{j,\text{eff}}\right) - c_i u_i^3, \quad z_{j,\text{eff}} = \max(z_j, 0) + \varepsilon$$
  via 4-wide SIMD `@Vector(4, f64)` log-space Structure-of-Arrays kernels (`evaluateBatchSoA`), shifted dropout floor $\varepsilon \ge 0$, zero-rate short-circuiting, late-anchored quartic confinement, and analytical Jacobians.
- **Weak-Form Continuity / Fokker-Planck Inference (`src/weak_form.zig`):** Infers sparse kinetic orders $\mathbf{G}, (\mathbf{H})$, non-negative rates $(\boldsymbol{\alpha}, \boldsymbol{\beta}, \mathbf{c})$, per-module diagonal diffusivity $\mathbf{D}$, and optional proliferation scale $\gamma$ from unpaired snapshots without pseudotime or optimal transport:
  - Adaptive test-function bank: `Coordinate1D`, anti-dilution `Pairwise2D` ($K > 6$, up to 512 pairs), and farthest-point `ManifoldD` RBF landmarks
  - Hybrid 2-point Trapezoidal + balanced 3-point Simpson weak slabs ($M \ge 3$)
  - Empirical CLT inverse-SE slab weighting and duration balancing
  - Closed-form birth–death covariance term $\mathbb{E}_\rho[\phi_l(r - \bar{r})]$
  - Variable-Projection Gauss-Newton + SR3 $L_1$ + active-set Lawson-Hanson NNLS rate projection + module-local minimum-BIC backward pruning
  - Internal held-out timepoint cross-validation ($t_0 \dots t_{M-2} \to t_{M-1}$) for receptor-adaptation time mapping $\tau(t; r) = t_0 + \ln(1 + r\max(t - t_0, 0))/r$
- **Zero-Allocation Integrators & Velocity/Trajectory SR3 (`src/integrator.zig`, `src/sr3.zig`):** Pre-allocated RK4, adaptive Dormand-Prince 5(4), SIMD SoA SDE cloud propagation (`propagateSSystemSoA`), and Cholesky-cached SR3 supporting paired longitudinal trajectories and static $M=1$ velocity data.
- **Streaming Single-Cell I/O & Standalone CLI (`src/stream_io.zig`, `src/cli_io.zig`, `src/main.zig`):** Buffered `.csv`/`.tsv(.gz)` and 10x `.mtx(.gz)` streaming via `std.compress.flate`, read-only AnnData `.h5ad` loading via runtime `libhdf5`, training-only ANOVA + K-Means `--auto-k` program discovery, JSON/CSV model I/O, knockouts/perturbations, and file inspection (`inspect`).
- **History-Conditioned Port-Hamiltonian Simulator (`src/port_hamiltonian.zig`, `src/dynamical_engine.zig`):** Coupled fast-slow system over $[\mathbf{x}_{\text{mod}}, \mathbf{u}_{\text{anch}}, \mathbf{h}(t)]$ with SPD Gram dissipation $\mathbf{D}=\mathbf{L}\mathbf{L}^T$ and skew-symmetric circulation $\mathbf{J}=-\mathbf{J}^T$.

## Repository Structure

```text
├── build.zig                     # Zig 0.16 build config (libssystem, s-system-cli, unit-tests)
├── PROJECT_SPECIFICATION.md      # Mathematical formulation, validation status & limitations
├── README.md
├── src/
│   ├── s_system.zig              # SIMD log-space S-system evaluator, Jacobian & confinement
│   ├── port_hamiltonian.zig      # History-conditioned Waddington potential & D/J operators
│   ├── dynamical_engine.zig      # Coupled fast-slow non-Markovian ODE simulator
│   ├── integrator.zig            # RK4, adaptive DP54, AoS/SIMD SoA SDE propagation
│   ├── sr3.zig                   # Cholesky-cached SR3 optimizer, trajectory & M=1 velocity fit
│   ├── weak_form.zig             # Manifold weak-form Fokker-Planck & VarPro-SR3-NNLS-BIC solver
│   ├── stream_io.zig             # Streaming CSV/MTX/H5AD/table loaders, --auto-k, inspect
│   ├── cli_io.zig                # Model JSON R/W, matrix/cloud CSV export, interventions
│   ├── c_abi.zig                 # 27 C-ABI exports (std.heap.c_allocator)
│   ├── main.zig                  # Standalone CLI (`s-system-cli`)
│   └── test_s_system.zig         # 18-test Zig unit suite
└── python/
    ├── s_system.py               # NumPy ctypes wrapper (`SSystemEngine`)
    ├── verify_python_bridge.py   # C-ABI equivalence & synthetic verification (5 checks)
    ├── benchmark_real_sc.py      # Head-to-head real single-cell & NB-UMI stress benchmarks
    └── validate_biology.py       # Bootstraps, shuffled negative controls & perturbation validation
├── LICENSE
└── requirements.txt
```

## Build & CLI Usage

Requires Zig `0.16.0-dev` (libc only; optional system `libhdf5` for `.h5ad` streaming). Python scripts require Python 3 + NumPy (and AnnData/pandas for external validation scripts).

```bash
# Run 18 Zig unit tests
zig build test --summary all

# Build optimized ReleaseFast CLI (zig-out/bin/s-system-cli) and shared library (zig-out/lib/libssystem.*)
zig build -Doptimize=ReleaseFast

# Inspect single-cell file dimensions, metadata columns, and timepoints
./zig-out/bin/s-system-cli inspect --csv data/gse147405/GSE147405_A549_TGFB1_TimeCourse_UMI_matrix.csv.gz --meta data/gse147405/GSE147405_A549_TGFB1_TimeCourse_metadata.csv.gz
./zig-out/bin/s-system-cli inspect --h5ad data/larry_subsampled.h5ad

# Standalone inference + JSON/CSV export + knockout simulation
./zig-out/bin/s-system-cli run --csv <mat.csv.gz> --meta <meta.csv.gz> \
  --time 0d=0 --time 1d=1 --time 3d=3 --time 7d=7 \
  --train 0d,1d,3d --ic 3d --target 7d --auto-k 4 \
  --out-json model.json --out-g g_matrix.csv --out-pred pred.csv

./zig-out/bin/s-system-cli simulate --model model.json --init pred.csv --out ko.csv --time-span 2.0 --scale-by-model --knockout Prog_0
./zig-out/bin/s-system-cli velocity --table vel.csv --state-cols x0,x1 --vel-cols dx0,dx1 --out-json vel_model.json

# Built-in benchmarks & self-test
./zig-out/bin/s-system-cli gse147405
./zig-out/bin/s-system-cli larry
./zig-out/bin/s-system-cli bench --k 16
./zig-out/bin/s-system-cli demo

# Verify Python C-ABI bridge
python3 python/verify_python_bridge.py
```

## Python C-ABI Example

```python
from python.s_system import SSystemEngine

engine = SSystemEngine(num_modules=4, num_anchors=0, reg_floor=0.15)
weak_rmse, d_mean = engine.discover_weak_form(times, snapshots, learn_diffusion=True)
alpha, beta, g_mat, h_mat = engine.get_parameters()
```

Note: The C-ABI `discover_weak_form*` wrapper exposes `discoverWeakFormSSystem` directly; internal `AdaptR` time-warp CV (`discoverWeakFormAdaptive`) is currently wired into the standalone Zig CLI.

## Python Setup & Optional External Data

```bash
pip install -r requirements.txt
```

`zig build test`, `demo`, `bench`, `run`/`inspect`/`velocity`/`simulate` on your own files, and `python/verify_python_bridge.py` work without external datasets. The `gse147405`, `larry`, `benchmark_real_sc.py`, and `validate_biology.py` runners expect the public datasets (excluded from git via `.gitignore`) under `data/`:
- `data/gse147405/` (`GSE147405_A549_TGFB1_TimeCourse_{UMI_matrix,metadata}.csv.gz` and `KinaseScreen_{UMI_matrix,metadata}.csv.gz`)
- `data/emt/` (`AE_EMT_normalized.csv.zip`, `AE_EMT_time.csv`)
- `data/endocrinogenesis_day15.h5ad`
- `data/larry_subsampled.h5ad`

## License

MIT License — see [LICENSE](LICENSE).
