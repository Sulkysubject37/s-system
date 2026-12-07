# S-SYSTEM: Mathematical Specification & Audit Summary

**A Standalone Zig & C-ABI Engine for Dropout-Regularized Weak-Form S-System Discovery from Unpaired and Longitudinal Single-Cell Observations**

---

## 1. Problem Formulation

Inferring sparse, interpretable gene-module regulatory networks from single-cell sequencing faces four structural obstacles:
1. **Destructive (Unpaired) Measurements:** Assays yield empirical marginals $\rho(t_m, \mathbf{z})$ at discrete timestamps rather than paired cell trajectories $\mathbf{z}_c(t)$.
2. **Zero-Inflation / Dropouts:** Classical power-law S-systems evaluate $\ln(z_j)$ and $z_j^{g_{ij}}$, producing singularities whenever $z_j = 0$.
3. **Asymmetric Proliferation Bias:** Normalized cross-sectional snapshots confound differential cell division/death $r(\mathbf{z}) - \bar{r}(t)$ with intracellular expression drift.
4. **Non-Genetic Lineage Bias & Saturation:** Unmeasured slow cellular history / clonal state biases future fate, while sustained stimuli desensitize over multi-day horizons.

---

## 2. Core Equations & Pipeline Order

### 2.1 Shifted Power-Law S-System (`src/s_system.zig`)
State $\mathbf{z} = [\mathbf{x}_{\text{mod}}, \mathbf{u}_{\text{anch}}] \in \mathbb{R}_{\ge 0}^{K+P}$ separates $K$ dynamic modules from $P$ fixed anchors. With `reg_floor` $\varepsilon \ge 0$, effective level is $z_{j,\text{eff}} = \max(z_j, 0) + \varepsilon$, and module dynamics ($i = 1,\dots,K$) follow:
$$\frac{dx_i}{dt} = \alpha_i \exp\!\left(\sum_{j=1}^{K+P} g_{ij} \ln z_{j,\text{eff}}\right) - \beta_i \exp\!\left(\sum_{j=1}^{K+P} h_{ij} \ln z_{j,\text{eff}}\right) - c_i u_i^3$$
with $h_{ij} = \delta_{ij}$ by default, $\alpha_i, \beta_i, c_i \ge 0$, and $u_i = \operatorname{clip}((z_i - \mu_i)/s_i, -10, 10)$ anchored on the final training timepoint ($\mu_i = \mathbb{E}_{t_{M-1}}[z_i]$, $s_i = \max(\sigma_{i, t_{M-1}}, 0.35)$).

### 2.2 Receptor-Adaptation Time Mapping (`src/weak_form.zig`)
$$\tau(t; r) = t_0 + \frac{\ln(1 + r\max(t - t_0, 0))}{r} \quad (r > 0), \qquad \tau(t; 0) = t$$
When $M \ge 4$, `discoverWeakFormAdaptive` evaluates $r \in \{0.0, 0.5, 1.5\}$ strictly inside training ($t_0 \dots t_{M-2} \to t_{M-1}$) and selects $r > 0$ only if held-out Wasserstein-1 improves by $>10\%$.

### 2.3 Weak-Form Continuity & Birth–Death Covariance
With diagonal diffusivity $D_i \ge 0$, test functions $\phi_l(\mathbf{z})$ (`Coordinate1D`, `Pairwise2D` for $K > 6$, `ManifoldD`), and slab quadrature weights $(w_0, w_1, w_2)$ combining adjacent 2-point Trapezoidal slabs and balanced ($0.5 \le h_2/h_1 \le 2.0$) 3-point Simpson slabs:
$$\mathbb{E}_{\rho(i_2)}[\phi_l] - \mathbb{E}_{\rho(i_0)}[\phi_l] = \sum_{q \in \{i_0, i_1, i_2\}} w_q \left(\sum_{i=1}^K \mathbb{E}_{\rho(q)}[\partial_i \phi_l\, F_i] + \sum_{i=1}^K D_i\,\mathbb{E}_{\rho(q)}[\partial_i^2 \phi_l] + \gamma\,\mathbb{E}_{\rho(q)}[\phi_l (r - \bar{r}_q)]\right)$$
Each equation $(s, l)$ is weighted by duration-balanced empirical CLT inverse standard error:
$$\text{SE}_{s,l} = \sqrt{\frac{\widehat{\text{Var}}_{i_0}[\phi_l]}{N_{i_0}} + \frac{\widehat{\text{Var}}_{i_2}[\phi_l]}{N_{i_2}}}, \qquad \tilde{w}_{s,l} = \frac{\text{slab\_mult}_s}{\text{SE}_{s,l} + 0.10 \max \text{SE}}$$

### 2.4 VarPro-SR3-NNLS-BIC Solver
Holding $(\mathbf{G}, \mathbf{H})$ fixed makes the weak system linear in $\boldsymbol{\theta}_{\text{lin}} = [\boldsymbol{\alpha}, \boldsymbol{\beta}, \mathbf{D}, \mathbf{c}, \gamma]^T \ge \mathbf{0}$. Discovery proceeds in three stages under stability bounds ($g_{ii} \le 0.65$, $|g_{ij}| \le 2.0$, $\sum_{j=1}^K g_{ij}^+ \le 0.85$):
1. Lawson-Hanson NNLS initialization at $\mathbf{G}=\mathbf{0}$ (with $\alpha_i < 0.05 \to 1.0$ saddle escape).
2. Stage 1 Levenberg-Marquardt Gauss-Newton (coupled sparse when $K \le 6, n_{\text{joint}} \le 240$; row-decoupled otherwise) + SR3 $L_1$ step + exact NNLS rate projection on accepted backtracking steps.
3. Stage 2 thresholded support ($\tau_{\text{prune}} = 0.25$) + debiased ($\lambda_1 = 0$) row polish + greedy module-local minimum-BIC edge pruning ($\text{SSE}_{\text{drop}}/\text{SSE}_{\text{base}} \le \exp(2\ln N_i / N_i)$).

*(For static $M=1$ velocity or paired trajectories, [src/sr3.zig](file:///Users/sulky/Desktop/s-system-/src/sr3.zig) fits $\ln(\dot{x}_i + \beta_i x_{i,\text{eff}}) = \ln\alpha_i + \sum_j g_{ij}\ln z_{j,\text{eff}}$ via beta sweep + golden-section refinement + Cholesky-cached SR3.)*

---

## 3. Repository Architecture

- **Core Kernels:** [src/s_system.zig](file:///Users/sulky/Desktop/s-system-/src/s_system.zig), [src/port_hamiltonian.zig](file:///Users/sulky/Desktop/s-system-/src/port_hamiltonian.zig), [src/dynamical_engine.zig](file:///Users/sulky/Desktop/s-system-/src/dynamical_engine.zig)
- **Integrators & Solvers:** [src/integrator.zig](file:///Users/sulky/Desktop/s-system-/src/integrator.zig), [src/sr3.zig](file:///Users/sulky/Desktop/s-system-/src/sr3.zig), [src/weak_form.zig](file:///Users/sulky/Desktop/s-system-/src/weak_form.zig)
- **Streaming I/O & CLI:** [src/stream_io.zig](file:///Users/sulky/Desktop/s-system-/src/stream_io.zig), [src/cli_io.zig](file:///Users/sulky/Desktop/s-system-/src/cli_io.zig), [src/main.zig](file:///Users/sulky/Desktop/s-system-/src/main.zig) (`inspect`, `run`, `velocity`, `simulate`, `gse147405`, `larry`, `bench`, `demo`)
- **C-ABI & Python Interop:** [src/c_abi.zig](file:///Users/sulky/Desktop/s-system-/src/c_abi.zig) (27 exports), [python/s_system.py](file:///Users/sulky/Desktop/s-system-/python/s_system.py), verification/benchmark scripts in [python/](file:///Users/sulky/Desktop/s-system-/python)
- **Test Suite:** [src/test_s_system.zig](file:///Users/sulky/Desktop/s-system-/src/test_s_system.zig) (18 unit tests)

---

## 4. Measured Verification & Known Limitations (Current State)

| Benchmark / Suite | Measured Result | Scope / Limitations |
| :--- | :--- | :--- |
| **Zig Unit Tests + Python Bridge** | **18/18** Zig unit tests pass; **5/5** `verify_python_bridge.py` checks pass (dropout batch `max_err=1.07e-14`, RK4 Goodwin `RMSE=2.10e-3`, SDE weak-form, velocity, growth bias). | Synthetic ground truth and bridge equivalence. |
| **Synthetic Dynamic $K=16$ (`s-system-cli bench`)** | $M=8, N=7200$: `WeakRMSE=0.01876`, `G_RMSE=0.1438`, Precision `0.778`, Recall `0.438` (7/16 TP, 2 FP, 9 FN). | Conservative recall on weak synthetic couplings at high $K$. |
| **NB UMI Synthetic Stress ($K=6$, 3 seeds)** | Mean edge `F1=0.182` (LinODE `0.143`, PT `0.286`), $t=2.5$ $W_1$: Null `0.0183` vs S-Sys `0.0222`. | Strong UMI count noise + short extrapolation horizon sits near null noise floor. |
| **GSE147405 EMT (`s-system-cli gse147405`, Canonical)** | Interp (`->3d`) $W_1$: Null `0.2057` $\to$ S-Sys `0.1366`; Extrap (`->7d`, `AdaptR=1.5`) $W_1$: Null `0.1289` $\to$ `0.1180`. | Canonical markers improve over persistence; `Mesenchymal` extrap row is sparse-zero (`[0,0,0,0]`). Unsupervised `--auto-k 4` extrap (`0.1598`) underperforms Persistence (`0.0327`). |
| **GSE147405 Experimental Perturbations (`validate_biology.py`)** | Full ON+OFF (`P=1`) zero-shot predicts `LY364947` with `Dir=3/4, r=0.980, W1=0.2148` (Null `0.4884`, Linear `0.1871`). | Withdrawal Test A (`1d_rm`/`3d_rm`) learns `G[:,4]=0` and matches Null (`0.0562` vs `0.0509`); Clamped Test B overshoots (`W1=1.0036`). |
| **Weinreb LARRY (`larry_subsampled.h5ad`)** | Interp (`Day 2,6->4`) beats Persistence (`W1=0.8460` vs `1.0437`); 5-fold clone CV recovers consistent clonal anchor `t2_PC2 -> Baso_Mast` (4/5 folds). | Only $M=3$ timepoints (Day 2 has $N=286$). `Day 2,4->6` ($M=2$) extrap underperforms Persistence (`0.4447` vs `0.2085`) and recovers empty $\mathbf{G}$. CloneMeanRMSE sits within 1 SD of null. |
| **Pancreas E15.5 ($M=1$ Velocity)** | `100%` sign consistency across cascade edges (`Ngn3_EP -> PreEndo +0.413`, `Ductal -> Ngn3_EP -1.190`). | Held-out test velocity RMSE (`0.7221`) slightly trails Linear Ridge (`0.6255`) and Zero Null (`0.7187`); velocity-shuffle null achieves comparable RMSE (`0.6416` vs `0.6593`). |
