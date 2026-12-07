import time
import numpy as np
from s_system import SSystemEngine


def verify_batch_and_dropout_equivalence() -> None:
    rng = np.random.default_rng(12345)
    k_dim, p_dim, n_cells = 4, 2, 100_000
    reg_floor = 0.05

    eng = SSystemEngine(k_dim, p_dim, reg_floor=reg_floor)
    alpha = np.array([1.2, 0.8, 1.5, 0.5], dtype=np.float64)
    beta = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    g_mat = rng.uniform(-0.5, 0.5, size=(k_dim, k_dim + p_dim))
    h_mat = np.zeros((k_dim, k_dim + p_dim), dtype=np.float64)
    np.fill_diagonal(h_mat[:, :k_dim], 1.0)
    eng.set_parameters(alpha, beta, g_mat, h_mat)

    z = rng.uniform(0.2, 2.5, size=(n_cells, k_dim + p_dim))
    z[rng.random(z.shape) < 0.2] = 0.0  # 20% single-cell technical dropouts

    t0 = time.perf_counter()
    zig_out = eng.evaluate_batch(z)
    t1 = time.perf_counter()

    z_eff = np.maximum(z, 0.0) + reg_floor
    ln_z = np.log(z_eff)
    py_out = (
        alpha[None, :] * np.exp(ln_z @ g_mat.T)
        - beta[None, :] * np.exp(ln_z @ h_mat.T)
    )
    max_err = np.max(np.abs(zig_out - py_out))
    assert np.isfinite(zig_out).all(), "NaN/Inf encountered under dropout zeros"
    assert max_err < 1e-11, f"Batch evaluation mismatch: max_err={max_err}"
    print(f"[PASS] Dropout batch equivalence: {n_cells} cells in {(t1 - t0)*1000:.2f} ms, max_err={max_err:.2e}")


def verify_trajectory_roundtrip_and_discovery() -> None:
    true_sys = SSystemEngine(3, 0, reg_floor=0.0)
    alpha = np.array([3.0, 2.0, 1.5], dtype=np.float64)
    beta = np.array([1.2, 1.0, 0.9], dtype=np.float64)
    g_mat = np.array([
        [0.0, 0.0, -2.8],
        [1.8, 0.0, 0.0],
        [0.0, 1.8, 0.0],
    ], dtype=np.float64)
    h_mat = np.eye(3, dtype=np.float64)
    true_sys.set_parameters(alpha, beta, g_mat, h_mat)

    times, traj = true_sys.integrate_rk4(np.array([0.5, 1.8, 0.7]), t0=0.0, dt=0.01, n_steps=900)

    disc = SSystemEngine(3, 0, reg_floor=0.0)
    rmse = disc.discover_from_trajectory(times, traj, kappa=1.0, lambda_reg=0.01)
    a_est, b_est, g_est, _ = disc.get_parameters()
    assert rmse < 1e-2, f"Trajectory discovery RMSE too high: {rmse}"
    assert np.max(np.abs(g_est - g_mat)) < 0.05, f"Kinetic order error: {g_est} vs {g_mat}"
    assert np.max(np.abs(a_est - alpha)) < 0.08, f"Alpha error: {a_est} vs {alpha}"
    assert np.max(np.abs(b_est - beta)) < 0.08, f"Beta error: {b_est} vs {beta}"
    print(f"[PASS] Trajectory RK4 + SR3 discovery: RMSE={rmse:.2e}, g=\n{np.round(g_est, 4)}")


def verify_weak_form_unpaired_sde() -> None:
    rng = np.random.default_rng(202612)
    true_sys = SSystemEngine(2, 0, reg_floor=0.05)
    alpha = np.array([2.5, 1.8], dtype=np.float64)
    beta = np.array([1.2, 0.9], dtype=np.float64)
    g_mat = np.array([[0.0, -0.6], [0.8, 0.0]], dtype=np.float64)
    h_mat = np.eye(2, dtype=np.float64)
    true_sys.set_parameters(alpha, beta, g_mat, h_mat)

    m_tp = 9
    n_cells = 500
    dt_sim = 0.01
    steps_per_snap = 20
    d_true = 0.02
    noise_scale = np.sqrt(2.0 * d_true * dt_sim)

    times = np.arange(m_tp, dtype=np.float64) * (steps_per_snap * dt_sim)
    snapshots = []
    for m in range(m_tp):
        x = rng.uniform(0.4, 2.6, size=(n_cells, 2))
        for _ in range(m * steps_per_snap):
            dxdt = true_sys.evaluate_batch(x)
            x = np.maximum(x + dt_sim * dxdt + noise_scale * rng.standard_normal(x.shape), 0.0)
        snapshots.append(x)

    disc = SSystemEngine(2, 0, reg_floor=0.05)
    t0 = time.perf_counter()
    weak_rmse, d_est = disc.discover_weak_form(times, snapshots, lambda_l1=0.0015, learn_diffusion=True)
    t1 = time.perf_counter()
    a_est, b_est, g_est, _ = disc.get_parameters()

    assert weak_rmse < 0.05, f"Weak RMSE too large: {weak_rmse}"
    assert abs(g_est[0, 0]) < 1e-6 and abs(g_est[1, 1]) < 1e-6, f"Self-edges not pruned: {g_est}"
    assert abs(g_est[0, 1] - (-0.6)) < 0.15, f"g[0,1]={g_est[0,1]} not near -0.6"
    assert abs(g_est[1, 0] - 0.8) < 0.15, f"g[1,0]={g_est[1,0]} not near 0.8"
    d_vec = disc.last_diffusion_per_module
    assert d_vec.shape == (2,) and np.all(np.isfinite(d_vec)), f"Invalid per-module diff: {d_vec}"

    # Verify Zig propagate_ensemble with anisotropic diffusion + fixed P=1 anchor preservation
    ens_sys = SSystemEngine(2, 1, reg_floor=0.05)
    g_ens = np.array([[0.0, -0.6, 0.25], [0.8, 0.0, -0.15]], dtype=np.float64)
    h_ens = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    ens_sys.set_parameters(alpha, beta, g_ens, h_ens)
    z0_ens = np.hstack([snapshots[0], rng.uniform(0.5, 1.5, size=(n_cells, 1))])
    t_e0 = time.perf_counter()
    z1_ens = ens_sys.propagate_ensemble(z0_ens, t_span=0.4, dt=0.02, diff_diag=np.array([0.02, 0.04]), seed=123)
    t_e1 = time.perf_counter()
    assert z1_ens.shape == z0_ens.shape and np.isfinite(z1_ens).all()
    assert np.all(z1_ens[:, :2] >= 0.0)
    assert np.max(np.abs(z1_ens[:, 2] - z0_ens[:, 2])) == 0.0, "Clonal anchor was mutated by SDE propagator!"
    print(
        f"[PASS] Python weak-form unpaired SDE discovery ({(t1 - t0)*1000:.1f} ms) & Zig SDE cloud ({(t_e1 - t_e0)*1000:.2f} ms): "
        f"RMSE={weak_rmse:.5f}, D={d_est:.4f}, D_vec={np.round(d_vec, 4)}, g=\n{np.round(g_est, 3)}"
    )


def verify_static_velocity_and_growth_modes() -> None:
    rng = np.random.default_rng(7788)

    # 1. Static M=1 RNA-velocity / metabolic-labeling mode
    true_sys = SSystemEngine(2, 0, reg_floor=0.05)
    alpha = np.array([2.4, 1.6], dtype=np.float64)
    beta = np.array([1.1, 0.8], dtype=np.float64)
    g_mat = np.array([[0.0, -0.7], [0.9, 0.0]], dtype=np.float64)
    true_sys.set_parameters(alpha, beta, g_mat, np.eye(2))

    n_cells = 600
    x_v = rng.uniform(0.3, 2.7, size=(n_cells, 2))
    x_v[rng.random(x_v.shape) < 0.15] = 0.0
    v_obs = true_sys.evaluate_batch(x_v) + 0.05 * rng.standard_normal((n_cells, 2))

    disc_v = SSystemEngine(2, 0, reg_floor=0.05)
    v_rmse = disc_v.discover_from_velocity(x_v, v_obs, kappa=1.0, lambda_reg=0.02)
    a_v, b_v, g_v, _ = disc_v.get_parameters()
    assert v_rmse < 0.08, f"Velocity RMSE too high: {v_rmse}"
    assert abs(g_v[0, 0]) < 1e-6 and abs(g_v[1, 1]) < 1e-6
    assert abs(g_v[0, 1] - (-0.7)) < 0.08 and abs(g_v[1, 0] - 0.9) < 0.08
    print(f"[PASS] Static M=1 RNA-velocity SR3 recovery: RMSE={v_rmse:.4f}, g=\n{np.round(g_v, 3)}")

    # 2. Asymmetric proliferation birth-death growth correction
    m_tp, cells_per_tp, n_pop = 7, 500, 2000
    dt_sim, steps = 0.01, 15
    d_true = 0.02
    noise_scale = np.sqrt(2.0 * d_true * dt_sim)
    pop_x = rng.uniform(0.4, 2.6, size=n_pop)
    pop_w = np.ones(n_pop)

    times = np.arange(m_tp, dtype=np.float64) * (steps * dt_sim)
    snaps, scores = [], []
    for m in range(m_tp):
        if m > 0:
            for _ in range(steps):
                pop_x = np.maximum(pop_x + noise_scale * rng.standard_normal(n_pop), 0.1)
                pop_w *= np.exp(dt_sim * 1.5 * pop_x)
        probs = pop_w / np.sum(pop_w)
        idx = rng.choice(n_pop, size=cells_per_tp, p=probs)
        snaps.append(pop_x[idx][:, None])
        scores.append(0.75 * pop_x[idx])  # Uncalibrated => true scale gamma = 2.0

    mod_blind = SSystemEngine(1, 0, reg_floor=0.05)
    mod_blind.discover_weak_form(times, snaps, n_1d_per_dim=10, n_manifold=0, lambda_l1=0.002)
    a_blind, _, _, _ = mod_blind.get_parameters()
    assert a_blind[0] > 0.4, f"Expected blind model to hallucinate drift, got alpha={a_blind[0]}"

    mod_growth = SSystemEngine(1, 0, reg_floor=0.05)
    g_rmse, d_g = mod_growth.discover_weak_form(
        times, snaps, growth_rates=scores, n_1d_per_dim=10, n_manifold=0, lambda_l1=0.002, learn_growth_scale=True
    )
    a_g, b_g, _, _ = mod_growth.get_parameters()
    assert abs(mod_growth.last_growth_scale - 2.0) < 0.35, f"Growth scale {mod_growth.last_growth_scale} != 2.0"
    assert a_g[0] < 0.25 and b_g[0] < 0.25, f"Spurious drift not suppressed: alpha={a_g[0]}, beta={b_g[0]}"
    print(
        f"[PASS] Birth-death growth covariance correction: gamma={mod_growth.last_growth_scale:.3f} (true 2.0), "
        f"D={d_g:.4f}, alpha={a_g[0]:.3f} (vs blind {a_blind[0]:.3f}), RMSE={g_rmse:.4f}"
    )


if __name__ == "__main__":
    verify_batch_and_dropout_equivalence()
    verify_trajectory_roundtrip_and_discovery()
    verify_weak_form_unpaired_sde()
    verify_static_velocity_and_growth_modes()
    print("ALL PYTHON BRIDGE CHECKS PASSED!")
