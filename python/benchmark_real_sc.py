import os
import sys
import time
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.decomposition import NMF
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(__file__))
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
from s_system import SSystemEngine, linearize_log1p


def rbf_mmd(x: np.ndarray, y: np.ndarray, sigmas=(0.5, 1.0, 2.0)) -> float:
    xx = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=2)
    yy = np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=2)
    xy = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2)
    mmd2 = 0.0
    for s in sigmas:
        inv2s2 = 1.0 / (2.0 * s * s)
        kxx = np.exp(-xx * inv2s2)
        kyy = np.exp(-yy * inv2s2)
        kxy = np.exp(-xy * inv2s2)
        np.fill_diagonal(kxx, 0.0)
        np.fill_diagonal(kyy, 0.0)
        nx, ny = x.shape[0], y.shape[0]
        mmd2 += (kxx.sum() / max(nx * (nx - 1), 1)) + (kyy.sum() / max(ny * (ny - 1), 1)) - 2.0 * kxy.mean()
    return float(np.sqrt(max(mmd2 / len(sigmas), 0.0)))


def evaluate_cloud_forecast(pred: np.ndarray, true: np.ndarray) -> dict:
    pred_clean = np.clip(pred, 0.0, 1e4)
    mean_rmse = float(np.sqrt(np.mean((pred_clean.mean(axis=0) - true.mean(axis=0)) ** 2)))
    std_rmse = float(np.sqrt(np.mean((pred_clean.std(axis=0) - true.std(axis=0)) ** 2)))
    w1 = float(np.mean([wasserstein_distance(pred_clean[:, j], true[:, j]) for j in range(pred_clean.shape[1])]))
    mmd = rbf_mmd(pred_clean, true)
    return {"mean_rmse": mean_rmse, "std_rmse": std_rmse, "w1": w1, "mmd": mmd}


def fit_weak_form_linear_ode(times, snapshots, ridge=0.5):
    k = snapshots[0].shape[1]
    m_tp = len(times)
    all_z = np.vstack(snapshots)
    n_gauss = 6
    sigmas = np.maximum(0.65 * all_z.std(axis=0), 0.15)
    centers = [np.linspace(all_z[:, j].min() + 0.05, all_z[:, j].max() - 0.05, n_gauss) for j in range(k)]

    phi_m = np.zeros((m_tp, k * n_gauss))
    dphi_z_m = np.zeros((m_tp, k * n_gauss, k))
    dphi_1_m = np.zeros((m_tp, k * n_gauss))

    for m, z in enumerate(snapshots):
        for j in range(k):
            inv_s2 = 1.0 / (sigmas[j] ** 2)
            for q in range(n_gauss):
                idx = j * n_gauss + q
                diff = z[:, j] - centers[j][q]
                phi = np.exp(-0.5 * diff * diff * inv_s2)
                dphi = -diff * inv_s2 * phi
                phi_m[m, idx] = phi.mean()
                dphi_1_m[m, idx] = dphi.mean()
                dphi_z_m[m, idx, :] = (dphi[:, None] * z).mean(axis=0)

    # Match adaptive slabs: all 2-pt + balanced 3-pt Simpson
    slabs = []
    for s in range(m_tp - 1):
        dt = times[s + 1] - times[s]
        slabs.append((s, s + 1, s + 1, 0.5 * dt, 0.5 * dt, 0.0))
    for s in range(m_tp - 2):
        h1, h2 = times[s + 1] - times[s], times[s + 2] - times[s + 1]
        if 0.5 * h1 <= h2 <= 2.0 * h1:
            hs = h1 + h2
            wa, wb, wc = (hs / 6) * (2 - h2 / h1), (hs ** 3) / (6 * h1 * h2), (hs / 6) * (2 - h1 / h2)
            slabs.append((s, s + 1, s + 2, wa, wb, wc))

    A = np.zeros((k, k))
    b_vec = np.zeros(k)
    for j in range(k):
        X_rows, y_rows = [], []
        for i0, i1, i2, w0, w1, w2 in slabs:
            for q in range(n_gauss):
                idx = j * n_gauss + q
                lhs = phi_m[i2, idx] - phi_m[i0, idx]
                gz = w0 * dphi_z_m[i0, idx] + w1 * dphi_z_m[i1, idx] + w2 * dphi_z_m[i2, idx]
                g1 = w0 * dphi_1_m[i0, idx] + w1 * dphi_1_m[i1, idx] + w2 * dphi_1_m[i2, idx]
                X_rows.append(np.append(gz, g1))
                y_rows.append(lhs)
        X_mat = np.array(X_rows)
        y_vec = np.array(y_rows)
        coef = np.linalg.solve(X_mat.T @ X_mat + ridge * np.eye(k + 1), X_mat.T @ y_vec)
        A[j, :] = coef[:k]
        b_vec[j] = coef[k]
    return A, b_vec


def integrate_linear_ode(z0_cloud, A, b_vec, t_span, dt=0.02, D_diff=0.0, rng=None):
    n_steps = max(int(round(t_span / dt)), 1)
    h = t_span / n_steps
    z = z0_cloud.copy()
    d_arr = np.asarray(D_diff, dtype=np.float64)
    noise = np.sqrt(2.0 * np.maximum(d_arr, 0.0) * h)
    for _ in range(n_steps):
        k1 = z @ A.T + b_vec[None, :]
        k2 = (z + 0.5 * h * k1) @ A.T + b_vec[None, :]
        k3 = (z + 0.5 * h * k2) @ A.T + b_vec[None, :]
        k4 = (z + h * k3) @ A.T + b_vec[None, :]
        z = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if rng is not None:
            z = z + rng.standard_normal(z.shape) * noise
        z = np.clip(z, 0.0, 1e3)
    return z


def integrate_ssystem_sde(eng: SSystemEngine, z0_cloud: np.ndarray, t_span: float, dt: float = 0.02, D_diff=0.0, seed: int = 42) -> np.ndarray:
    return eng.propagate_ensemble(z0_cloud, t_span=t_span, dt=dt, diff_diag=D_diff, seed=seed, enforce_non_negative=True)


def fit_pseudotime_linear_baseline(times, snapshots, ridge=1.0):
    all_z = np.vstack(snapshots)
    centered = all_z - all_z.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pt = centered @ vt[0]
    t_cell = np.concatenate([np.full(len(s), times[i]) for i, s in enumerate(snapshots)])
    if np.corrcoef(pt, t_cell)[0, 1] < 0:
        pt = -pt
    pt_t = times[0] + (pt - pt.min()) / max(pt.max() - pt.min(), 1e-8) * (times[-1] - times[0])
    bins = np.linspace(times[0], times[-1], 13)
    b_means, b_t = [], []
    for b in range(12):
        mask = (pt_t >= bins[b]) & (pt_t <= bins[b + 1] if b == 11 else pt_t < bins[b + 1])
        if mask.sum() >= 5:
            b_means.append(all_z[mask].mean(axis=0))
            b_t.append(0.5 * (bins[b] + bins[b + 1]))
    b_means = np.array(b_means)
    b_t = np.array(b_t)
    dz = np.gradient(b_means, b_t, axis=0)
    X = np.hstack([b_means, np.ones((len(b_means), 1))])
    k = all_z.shape[1]
    coef = np.linalg.solve(X.T @ X + ridge * np.eye(k + 1), X.T @ dz)
    return coef[:-1].T, coef[-1]


def eval_suite(label, tp_order, Z_all, tp_labels, cc_score, mod_names):
    print(f"\n================ EMT REPRESENTATION: {label} ================")
    for i, nm in enumerate(mod_names):
        means = [round(Z_all[(tp_labels == lbl).values, i].mean(), 3) for lbl, _ in tp_order]
        pct0 = round((Z_all[:, i] == 0.0).mean() * 100, 1)
        print(f"  {nm:20s} (zeros={pct0:4.1f}%): means(0d,8h,1d,3d,7d)={means}")

    rng = np.random.default_rng(2026)
    splits = [
        ("EXTRAPOLATION (0d..3d -> 7d)", ["0d", "8h", "1d", "3d"], "3d", 4.0, "7d"),
        ("INTERPOLATION (0d,8h,1d,7d -> 3d)", ["0d", "8h", "1d", "7d"], "1d", 2.0, "3d"),
    ]
    time_map = dict(tp_order)

    for sname, tr_lbls, ic_lbl, dt_fwd, tg_lbl in splits:
        tr_t = np.array([time_map[l] for l in tr_lbls], dtype=np.float64)
        tr_s = [Z_all[(tp_labels == l).values] for l in tr_lbls]
        tr_gr = [cc_score[(tp_labels == l).values] for l in tr_lbls]
        z_ic = Z_all[(tp_labels == ic_lbl).values]
        z_target = Z_all[(tp_labels == tg_lbl).values]

        eng_s = SSystemEngine(len(mod_names), 0, reg_floor=0.15)
        t0 = time.perf_counter()
        rmse_s, _ = eng_s.discover_weak_form(
            tr_t, tr_s, n_1d_per_dim=8, n_manifold=12, lambda_l1=0.0015, lambda_l2=1e-4, max_self_order=0.65, learn_diffusion=True
        )
        t_zig = (time.perf_counter() - t0) * 1000.0
        a_s, b_s, g_s, _ = eng_s.get_parameters()
        d_vec = eng_s.last_diffusion_per_module
        pred_s = integrate_ssystem_sde(eng_s, z_ic, dt_fwd, dt=0.02, D_diff=d_vec, seed=2026)

        eng_sg = SSystemEngine(len(mod_names), 0, reg_floor=0.15)
        rmse_sg, _ = eng_sg.discover_weak_form(
            tr_t, tr_s, growth_rates=tr_gr, n_1d_per_dim=8, n_manifold=12, lambda_l1=0.0015, lambda_l2=1e-4, max_self_order=0.65, learn_diffusion=True, learn_growth_scale=True
        )
        pred_sg = integrate_ssystem_sde(eng_sg, z_ic, dt_fwd, dt=0.02, D_diff=eng_sg.last_diffusion_per_module, seed=2027)

        A_lin, b_lin = fit_weak_form_linear_ode(tr_t, tr_s, ridge=0.5)
        pred_lin = integrate_linear_ode(z_ic, A_lin, b_lin, dt_fwd, dt=0.02, D_diff=d_vec, rng=rng)

        A_pt, b_pt = fit_pseudotime_linear_baseline(tr_t, tr_s, ridge=1.0)
        pred_pt = integrate_linear_ode(z_ic, A_pt, b_pt, dt_fwd, dt=0.02, D_diff=0.0, rng=rng)

        print(f"\n  [{sname}] Weak RMSE={rmse_s:.5f} ({t_zig:.1f} ms), D_diag={np.round(d_vec, 4)}, Growth gamma={eng_sg.last_growth_scale:.3f}")
        for bname, pc in [
            ("Persistence Null", z_ic),
            ("Pseudotime Ridge", pred_pt),
            ("Weak Linear Ridge", pred_lin),
            ("S-System Weak   ", pred_s),
            ("S-Sys + Growth  ", pred_sg),
        ]:
            met = evaluate_cloud_forecast(pc, z_target)
            print(f"    {bname:18s}: MeanRMSE={met['mean_rmse']:.4f} | StdRMSE={met['std_rmse']:.4f} | W1={met['w1']:.4f} | MMD={met['mmd']:.4f}")

        if "EXTRAPOLATION" in sname:
            print("    Discovered Sparse G (rows=target, cols=regulator):")
            print("      alpha =", np.round(a_s, 3), "| beta =", np.round(b_s, 3))
            for r_i in range(len(mod_names)):
                print(f"      {mod_names[r_i]:16s} <- {np.round(g_s[r_i], 3)}")


def run_emt_experiment():
    print("=" * 72)
    print("REAL DATA EXPERIMENT 1: Cook & Vanderhyden (2020) A549 TGF-b EMT")
    print("=" * 72)

    with zipfile.ZipFile(os.path.join(DATA_DIR, "emt", "AE_EMT_normalized.csv.zip")) as zf:
        with zf.open("AE_EMT_normalized.csv") as f:
            df = pd.read_csv(f, index_col=0)
    tdf = pd.read_csv(os.path.join(DATA_DIR, "emt", "AE_EMT_time.csv"), index_col=0)
    common = df.columns.intersection(tdf.index)
    expr_log = df[common].T  # [3133 cells x 3000 genes]
    expr_lin = pd.DataFrame(linearize_log1p(expr_log.values), index=expr_log.index, columns=expr_log.columns)
    tp_labels = tdf.loc[common, "x"]
    tp_order = [("0d", 0.0), ("8h", 1.0 / 3.0), ("1d", 1.0), ("3d", 3.0), ("7d", 7.0)]

    cc_genes = [g for g in ["MKI67", "CDK1", "PCNA", "TOP2A", "CCNB1"] if g in expr_log.columns]
    cc_raw = expr_log[cc_genes].values.mean(axis=1)
    cc_score = cc_raw - cc_raw.mean()

    epi_genes = [g for g in ["CDH1", "EPCAM", "KRT19", "KRT8", "CLDN4", "ELF3"] if g in expr_log.columns]
    early_genes = [g for g in ["SNAI1", "SERPINE1", "COL1A1", "CTGF", "TGFBI"] if g in expr_log.columns]
    mes_genes = [g for g in ["VIM", "FN1", "SPARC", "TGFB1", "ACTA2", "MMP2"] if g in expr_log.columns]
    cyc_genes = [g for g in ["MKI67", "CDK1", "PCNA", "TOP2A", "CCNB1", "UBE2C"] if g in expr_log.columns]

    tr_mask = tp_labels.isin(["0d", "8h", "1d", "3d"]).values
    names = ["Epithelial", "Early_TGFb", "Mesenchymal", "CellCycle"]

    # Compare Log1p vs Linear Abundance (expm1) on Canonical EMT Programs
    Z_log = np.column_stack([expr_log[g].values.mean(axis=1) for g in [epi_genes, early_genes, mes_genes, cyc_genes]])
    Z_log /= np.maximum(Z_log[tr_mask].mean(axis=0), 1e-6)[None, :]
    eval_suite("Canonical EMT Programs (Log1p Input)", tp_order, Z_log, tp_labels, cc_score, names)

    Z_lin = np.column_stack([expr_lin[g].values.mean(axis=1) for g in [epi_genes, early_genes, mes_genes, cyc_genes]])
    Z_lin /= np.maximum(Z_lin[tr_mask].mean(axis=0), 1e-6)[None, :]
    eval_suite("Canonical EMT Programs (Linear expm1 Abundance)", tp_order, Z_lin, tp_labels, cc_score, names)

    # Data-driven Temporally-Varying Gene Programs selected ONLY on training timepoints (0d..3d)
    from sklearn.cluster import KMeans
    X_tr_log = expr_log.values[tr_mask]
    tp_tr = tp_labels.values[tr_mask]
    groups = [X_tr_log[tp_tr == l] for l in ["0d", "8h", "1d", "3d"]]
    g_mean = X_tr_log.mean(axis=0)
    ss_between = sum(len(g) * (g.mean(axis=0) - g_mean) ** 2 for g in groups)
    ss_within = np.maximum(sum(((g - g.mean(axis=0)) ** 2).sum(axis=0) for g in groups), 1e-6)
    f_stat = ss_between / ss_within
    top_idx = np.argsort(f_stat)[-120:]
    X_top_tr = X_tr_log[:, top_idx].T
    X_top_norm = (X_top_tr - X_top_tr.mean(1, keepdims=True)) / np.maximum(X_top_tr.std(1, keepdims=True), 1e-6)
    cl_lbls = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(X_top_norm)
    Z_anova = np.column_stack([expr_log.values[:, top_idx[cl_lbls == k]].mean(axis=1) for k in range(4)])
    Z_anova /= np.maximum(Z_anova[tr_mask].mean(axis=0), 1e-6)[None, :]
    eval_suite("Unsupervised Temporal ANOVA Programs (Log1p, 0d..3d Fit)", tp_order, Z_anova, tp_labels, cc_score, [f"TempProg_{k}" for k in range(4)])


def run_pancreas_velocity_experiment():
    import anndata as ad
    print("\n" + "=" * 72)
    print("REAL DATA EXPERIMENT 2: Pancreatic Endocrinogenesis (Static M=1 RNA Velocity)")
    print("=" * 72)

    adata = ad.read_h5ad(os.path.join(DATA_DIR, "endocrinogenesis_day15.h5ad"))
    stages = {
        "Ductal": ["Sox9", "Hes1", "Krt19", "Spp1"],
        "Ngn3_EP": ["Neurog3", "Btbd17", "Gadd45a", "Ppp1r14a"],
        "PreEndo": ["Fev", "Neurod1", "Pax4", "Isl1"],
        "Endocrine": ["Ins1", "Ins2", "Gcg", "Pdx1"],
    }
    var_names = set(adata.var_names)
    used_genes = []
    stage_idx = {}
    for st, gl in stages.items():
        present = [g for g in gl if g in var_names]
        stage_idx[st] = present
        used_genes.extend(present)

    S_raw = adata[:, used_genes].layers["spliced"]
    U_raw = adata[:, used_genes].layers["unspliced"]
    S = S_raw.toarray() if hasattr(S_raw, "toarray") else np.asarray(S_raw)
    U = U_raw.toarray() if hasattr(U_raw, "toarray") else np.asarray(U_raw)

    tot_s = np.maximum(np.asarray(adata.layers["spliced"].sum(axis=1)).ravel(), 1.0)
    tot_u = np.maximum(np.asarray(adata.layers["unspliced"].sum(axis=1)).ravel(), 1.0)
    S = np.log1p(1e4 * S / tot_s[:, None])
    U = np.log1p(1e4 * U / tot_u[:, None])

    nn = NearestNeighbors(n_neighbors=30).fit(adata.obsm["X_pca"][:, :20])
    _, idx = nn.kneighbors(adata.obsm["X_pca"][:, :20])
    S_sm = np.mean(S[idx], axis=1)
    U_sm = np.mean(U[idx], axis=1)

    Z_mod = np.zeros((adata.n_obs, 4), dtype=np.float64)
    U_mod = np.zeros((adata.n_obs, 4), dtype=np.float64)
    gene_pos = {g: i for i, g in enumerate(used_genes)}
    for j, (st, gl) in enumerate(stages.items()):
        cols = [gene_pos[g] for g in stage_idx[st]]
        z_j = S_sm[:, cols].mean(axis=1)
        u_j = U_sm[:, cols].mean(axis=1)
        Z_mod[:, j] = z_j / max(z_j.mean(), 1e-4)
        U_mod[:, j] = u_j / max(u_j.mean(), 1e-4)

    V_mod = np.zeros_like(Z_mod)
    for j in range(4):
        q_lo = np.percentile(Z_mod[:, j], 10)
        q_hi = np.percentile(Z_mod[:, j], 90)
        mask = (Z_mod[:, j] <= q_lo) | (Z_mod[:, j] >= q_hi)
        gamma_j = np.dot(Z_mod[mask, j], U_mod[mask, j]) / max(np.dot(Z_mod[mask, j], Z_mod[mask, j]), 1e-8)
        V_mod[:, j] = U_mod[mask.shape[0] * 0 + slice(None), j] if False else (U_mod[:, j] - gamma_j * Z_mod[:, j])

    rng = np.random.default_rng(42)
    perm = rng.permutation(adata.n_obs)
    split = int(0.8 * adata.n_obs)
    tr_idx, te_idx = perm[:split], perm[split:]

    eng_v = SSystemEngine(4, 0, reg_floor=0.1)
    t0 = time.perf_counter()
    _ = eng_v.discover_from_velocity(Z_mod[tr_idx], V_mod[tr_idx], kappa=1.0, lambda_reg=0.01)
    ms = (time.perf_counter() - t0) * 1000.0
    v_pred_ss_te = eng_v.evaluate_batch(Z_mod[te_idx])
    ss_te_rmse = float(np.sqrt(np.mean((v_pred_ss_te - V_mod[te_idx]) ** 2)))

    X_tr = np.hstack([Z_mod[tr_idx], np.ones((len(tr_idx), 1))])
    coef_lin = np.linalg.solve(X_tr.T @ X_tr + 1.0 * np.eye(5), X_tr.T @ V_mod[tr_idx])
    v_pred_lin_te = Z_mod[te_idx] @ coef_lin[:-1] + coef_lin[-1]
    lin_te_rmse = float(np.sqrt(np.mean((v_pred_lin_te - V_mod[te_idx]) ** 2)))
    null_te_rmse = float(np.sqrt(np.mean(V_mod[te_idx] ** 2)))

    a_v, b_v, g_v, _ = eng_v.get_parameters()
    print(f"  Static M=1 Velocity Fit ({ms:.2f} ms, Elastic-Net + max_self_order=0.65):")
    print(f"    Test Velocity RMSE -> Zero Null: {null_te_rmse:.4f} | Linear Ridge: {lin_te_rmse:.4f} | S-System SR3: {ss_te_rmse:.4f}")
    print("  Recovered Pancreatic Cascade Kinetic Orders G:")
    print("    alpha =", np.round(a_v, 3), "| beta =", np.round(b_v, 3))
    st_names = list(stages.keys())
    for i in range(4):
        print(f"    {st_names[i]:10s} <- {np.round(g_v[i], 3)}")


def run_larry_clonal_experiment():
    import anndata as ad
    print("\n" + "=" * 72)
    print("REAL DATA EXPERIMENT 3: Weinreb et al. (2020) LARRY Clonal Hematopoiesis")
    print("=" * 72)

    adata = ad.read_h5ad(os.path.join(DATA_DIR, "larry_subsampled.h5ad"))
    Xc = adata.obsm["X_clone"].toarray()
    t = adata.obs["time_info"].astype(int).values
    c_idx = Xc.argmax(axis=1)

    mods = {
        "HSPC": ["Cd34", "Procr", "Meis1", "Hlf", "Flt3"],
        "Neutro": ["Mpo", "Elane", "S100a8", "S100a9", "Ngp"],
        "Mono": ["Csf1r", "Irf8", "Klf4", "Ccr2", "Ly6c2"],
        "Baso_Mast": ["Gata2", "Ms4a2", "Cpa3", "Mcpt8", "Prss34"],
    }
    var_idx = {g: i for i, g in enumerate(adata.var_names)}
    X_raw = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    X_log = np.log1p(X_raw)
    mod_names = list(mods.keys())
    Z_all = np.column_stack([X_log[:, [var_idx[g] for g in gl]].mean(axis=1) for gl in mods.values()])
    Z_all /= np.maximum(Z_all[t <= 4].mean(axis=0), 1e-6)[None, :]

    for tp in [2, 4, 6]:
        print(f"  Day {tp} (N={(t==tp).sum():4d}): means={np.round(Z_all[t==tp].mean(0), 3)} | stds={np.round(Z_all[t==tp].std(0), 3)}")

    # Part A: Population-level Temporal Holdouts (t=2,4 -> t=6 & t=2,6 -> t=4)
    rng = np.random.default_rng(2026)
    for sname, tr_tps, ic_tp, dt_fwd, tg_tp in [
        ("POP EXTRAPOLATION (Day 2,4 -> Day 6)", [2, 4], 4, 2.0, 6),
        ("POP INTERPOLATION (Day 2,6 -> Day 4)", [2, 6], 2, 2.0, 4),
    ]:
        tr_t = np.array(tr_tps, dtype=np.float64)
        tr_s = [Z_all[t == tp] for tp in tr_tps]
        z_ic, z_tg = Z_all[t == ic_tp], Z_all[t == tg_tp]
        eng = SSystemEngine(4, 0, reg_floor=0.15)
        t0 = time.perf_counter()
        rmse, _ = eng.discover_weak_form(
            tr_t, tr_s, n_1d_per_dim=8, n_manifold=12, lambda_l1=0.001, lambda_l2=1e-4, max_self_order=0.65, learn_diffusion=True
        )
        t_ms = (time.perf_counter() - t0) * 1000.0
        d_vec = eng.last_diffusion_per_module
        pred_ss = eng.propagate_ensemble(z_ic, t_span=dt_fwd, dt=0.02, diff_diag=d_vec, seed=42)
        A_lin, b_lin = fit_weak_form_linear_ode(tr_t, tr_s, ridge=0.5)
        pred_lin = integrate_linear_ode(z_ic, A_lin, b_lin, dt_fwd, dt=0.02, D_diff=d_vec, rng=rng)
        A_pt, b_pt = fit_pseudotime_linear_baseline(tr_t, tr_s, ridge=1.0)
        pred_pt = integrate_linear_ode(z_ic, A_pt, b_pt, dt_fwd, dt=0.02, D_diff=0.0, rng=rng)
        print(f"\n  [{sname}] Weak RMSE={rmse:.5f} ({t_ms:.1f} ms), D_diag={np.round(d_vec, 4)}")
        for bname, pc in [
            ("Persistence Null", z_ic),
            ("Pseudotime Ridge", pred_pt),
            ("Weak Linear Ridge", pred_lin),
            ("S-System Weak   ", pred_ss),
        ]:
            met = evaluate_cloud_forecast(pc, z_tg)
            print(f"    {bname:18s}: MeanRMSE={met['mean_rmse']:.4f} | StdRMSE={met['std_rmse']:.4f} | W1={met['w1']:.4f} | MMD={met['mmd']:.4f}")

    # Part B: Non-Markovian Held-Out Clone CV (Day 4 -> Day 6) with strictly causal Day-2 clonal anchors (P=2)
    valid_clones = np.where((Xc[t == 2].sum(0) > 0) & (Xc[t == 4].sum(0) >= 2) & (Xc[t == 6].sum(0) >= 2))[0]
    perm_c = np.random.default_rng(42).permutation(valid_clones)
    half = len(perm_c) // 2
    tr_clones, te_clones = perm_c[:half], perm_c[half:]

    # Build positive causal Day-2 PCA ancestry anchors u = [u_PC2, u_PC3] from t=2 ONLY (zero t=4/t=6 leakage)
    pca23 = adata.obsm["X_pca"][:, 1:3]
    pc23_std = np.maximum(pca23[t == 2].std(axis=0), 1e-6)
    u_clone = np.zeros((500, 2), dtype=np.float64)
    for c in valid_clones:
        raw_u = (pca23[(t == 2) & (c_idx == c)].mean(axis=0) - pca23[t == 2].mean(axis=0)) / pc23_std
        u_clone[c] = np.clip(1.5 + 0.5 * raw_u, 0.25, 4.0)
    U_cell = u_clone[c_idx]

    tr_mask = np.isin(c_idx, tr_clones)
    te_mask = np.isin(c_idx, te_clones)
    tr_t = np.array([2.0, 4.0, 6.0], dtype=np.float64)
    tr_s_p0 = [Z_all[(t == tp) & tr_mask] for tp in [2, 4, 6]]
    tr_s_p2 = [np.hstack([Z_all[(t == tp) & tr_mask], U_cell[(t == tp) & tr_mask]]) for tp in [2, 4, 6]]

    eng_p0 = SSystemEngine(4, 0, reg_floor=0.15)
    rmse_p0, _ = eng_p0.discover_weak_form(
        tr_t, tr_s_p0, n_1d_per_dim=8, n_manifold=12, lambda_l1=0.001, lambda_l2=1e-4, max_self_order=0.65, learn_diffusion=True
    )
    eng_p2 = SSystemEngine(4, 2, reg_floor=0.15)
    rmse_p2, _ = eng_p2.discover_weak_form(
        tr_t, tr_s_p2, n_1d_per_dim=8, n_manifold=12, lambda_l1=0.001, lambda_l2=1e-4, max_self_order=0.65, learn_diffusion=True
    )

    z4_te = Z_all[(t == 4) & te_mask]
    z6_te = Z_all[(t == 6) & te_mask]
    c4_te = c_idx[(t == 4) & te_mask]
    c6_te = c_idx[(t == 6) & te_mask]
    zu4_te = np.hstack([z4_te, U_cell[(t == 4) & te_mask]])

    pred_p0 = eng_p0.propagate_ensemble(z4_te, t_span=2.0, dt=0.02, diff_diag=eng_p0.last_diffusion_per_module, seed=42)
    pred_p2 = eng_p2.propagate_ensemble(zu4_te, t_span=2.0, dt=0.02, diff_diag=eng_p2.last_diffusion_per_module, seed=42)[:, :4]

    # Evaluate global test-clone cloud AND per-clone Day-6 mean lineage fate prediction
    print(f"\n  [HELD-OUT CLONES Day 4 -> Day 6 | Train clones={len(tr_clones)}, Test clones={len(te_clones)}]")
    print(f"    Weak RMSE -> Markovian P=0: {rmse_p0:.5f} | Day-2 Clonal-Anchor P=2: {rmse_p2:.5f}")
    _, _, g_p2, _ = eng_p2.get_parameters()
    print(f"    Learned Clonal-Anchor Kinetic Orders G[:, 4:6] (columns=[t2_PC2, t2_PC3]):")
    for r_i, nm in enumerate(mod_names):
        print(f"      {nm:12s} <- anc={np.round(g_p2[r_i, 4:], 3)}")

    obs_c6 = np.array([z6_te[c6_te == c].mean(0) for c in te_clones])
    for bname, pc in [
        ("Persistence Null (t4)", z4_te),
        ("Markovian S-Sys (P=0)", pred_p0),
        ("Clonal S-System (P=2)", pred_p2),
    ]:
        met = evaluate_cloud_forecast(pc, z6_te)
        pred_c6 = np.array([pc[c4_te == c].mean(0) for c in te_clones])
        r_neu = float(np.corrcoef(pred_c6[:, 1], obs_c6[:, 1])[0, 1])
        r_mon = float(np.corrcoef(pred_c6[:, 2], obs_c6[:, 2])[0, 1])
        r_bas = float(np.corrcoef(pred_c6[:, 3], obs_c6[:, 3])[0, 1])
        c_rmse = float(np.sqrt(np.mean((pred_c6 - obs_c6) ** 2)))
        print(
            f"    {bname:22s}: W1={met['w1']:.4f} | MMD={met['mmd']:.4f} | CloneMeanRMSE={c_rmse:.4f} | "
            f"Clone r(Neu={r_neu:.3f}, Mono={r_mon:.3f}, Baso={r_bas:.3f})"
        )


def run_nb_umi_stress_suite():
    print("\n" + "=" * 72)
    print("STRESS TEST 4: Synthetic K=6 Stochastic Negative-Binomial UMI Suite")
    print("=" * 72)

    k_dim = 6
    true_sys = SSystemEngine(k_dim, 0, reg_floor=0.15)
    alpha_true = np.array([1.4, 0.9, 1.2, 0.9, 1.3, 0.9], dtype=np.float64)
    beta_true = np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.8], dtype=np.float64)
    g_true = np.array([
        [ 0.00,  0.00,  0.00,  0.00,  0.00, -0.65],
        [ 0.75,  0.00,  0.00,  0.00,  0.00,  0.00],
        [ 0.00,  0.55,  0.00,  0.00, -0.50,  0.00],
        [ 0.00,  0.00,  0.70,  0.00,  0.00,  0.00],
        [ 0.00,  0.00,  0.00, -0.60,  0.00,  0.00],
        [ 0.00,  0.00,  0.00,  0.00,  0.75,  0.00],
    ], dtype=np.float64)
    true_edges = (np.abs(g_true) > 1e-6)
    true_sys.set_parameters(alpha_true, beta_true, g_true, np.eye(k_dim))

    tr_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    all_times = np.append(tr_times, 2.5)
    n_cells = 450
    d_true = 0.025
    r_nb = 4.0

    def edge_metrics(score_mat, thr=None, top_k=None):
        mask = np.zeros_like(true_edges, dtype=bool)
        if top_k is not None:
            flat = np.abs(score_mat).ravel()
            idx_top = np.argsort(flat)[-top_k:]
            mask.ravel()[idx_top] = True
        else:
            mask = np.abs(score_mat) >= thr
        tp = int((mask & true_edges).sum())
        fp = int((mask & ~true_edges).sum())
        fn = int((~mask & true_edges).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        return prec, rec, f1

    ss_f1s, lin_f1s, pt_f1s = [], [], []
    ss_w1s, lin_w1s, null_w1s = [], [], []

    for seed in [10, 20, 30]:
        rng = np.random.default_rng(seed)
        snaps_obs = []
        for t_m in all_times:
            x0 = rng.uniform(0.35, 2.2, size=(n_cells, k_dim))
            xt = true_sys.propagate_ensemble(x0, t_span=max(t_m, 1e-6), dt=0.02, diff_diag=d_true, seed=seed + int(t_m * 100)) if t_m > 0 else x0
            lib = rng.lognormal(mean=np.log(18.0), sigma=0.30, size=(n_cells, 1))
            mu = np.maximum(xt * lib, 1e-4)
            lam_gamma = rng.gamma(shape=r_nb, scale=mu / r_nb)
            umi = rng.poisson(lam_gamma).astype(np.float64)
            snaps_obs.append(umi)

        # Normalize identically across training (0..2.0) and test (2.5) without target leakage
        tr_cat = np.vstack(snaps_obs[:-1])
        log_tr = np.log1p(90.0 * tr_cat / np.maximum(tr_cat.sum(1, keepdims=True), 1.0))
        scale_vec = np.maximum(log_tr.mean(axis=0), 1e-6)
        snaps_norm = [
            np.log1p(90.0 * s / np.maximum(s.sum(1, keepdims=True), 1.0)) / scale_vec[None, :]
            for s in snaps_obs
        ]
        tr_snaps = snaps_norm[:-1]
        z_ic, z_tg = tr_snaps[-1], snaps_norm[-1]

        eng = SSystemEngine(k_dim, 0, reg_floor=0.15)
        rmse, _ = eng.discover_weak_form(
            tr_times, tr_snaps, n_1d_per_dim=6, n_manifold=10, lambda_l1=0.0015, lambda_l2=1e-4, max_self_order=0.65, learn_diffusion=True
        )
        _, _, g_est, _ = eng.get_parameters()
        pred_ss = eng.propagate_ensemble(z_ic, t_span=0.5, dt=0.02, diff_diag=eng.last_diffusion_per_module, seed=seed + 9)

        A_lin, b_lin = fit_weak_form_linear_ode(tr_times, tr_snaps, ridge=0.5)
        pred_lin = integrate_linear_ode(z_ic, A_lin, b_lin, 0.5, dt=0.02, D_diff=eng.last_diffusion_per_module, rng=rng)
        A_pt, _ = fit_pseudotime_linear_baseline(tr_times, tr_snaps, ridge=1.0)

        p_s, r_s, f_s = edge_metrics(g_est, thr=0.20)
        A_off = A_lin.copy(); np.fill_diagonal(A_off, 0.0)
        p_l, r_l, f_l = edge_metrics(A_off, top_k=int(true_edges.sum()))
        Ap_off = A_pt.copy(); np.fill_diagonal(Ap_off, 0.0)
        _, _, f_p = edge_metrics(Ap_off, top_k=int(true_edges.sum()))

        w1_ss = evaluate_cloud_forecast(pred_ss, z_tg)["w1"]
        w1_lin = evaluate_cloud_forecast(pred_lin, z_tg)["w1"]
        w1_null = evaluate_cloud_forecast(z_ic, z_tg)["w1"]

        ss_f1s.append(f_s); lin_f1s.append(f_l); pt_f1s.append(f_p)
        ss_w1s.append(w1_ss); lin_w1s.append(w1_lin); null_w1s.append(w1_null)
        print(
            f"  Seed {seed}: WeakRMSE={rmse:.4f} | Edge F1 (S-Sys={f_s:.3f} [P={p_s:.2f},R={r_s:.2f}], "
            f"LinODE={f_l:.3f}, PT={f_p:.3f}) | W1 (Null={w1_null:.4f}, Lin={w1_lin:.4f}, S-Sys={w1_ss:.4f})"
        )
    print(
        f"  MEAN (3 seeds): Edge F1 -> S-System={np.mean(ss_f1s):.3f} vs WeakLinear={np.mean(lin_f1s):.3f} "
        f"vs Pseudotime={np.mean(pt_f1s):.3f} | t=2.5 W1 -> Null={np.mean(null_w1s):.4f}, Lin={np.mean(lin_w1s):.4f}, S-Sys={np.mean(ss_w1s):.4f}"
    )


if __name__ == "__main__":
    run_emt_experiment()
    run_pancreas_velocity_experiment()
    run_larry_clonal_experiment()
    run_nb_umi_stress_suite()
