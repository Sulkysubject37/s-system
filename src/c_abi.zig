const std = @import("std");
const SSystem = @import("s_system.zig").SSystem;
const PortHamiltonian = @import("port_hamiltonian.zig").PortHamiltonian;
const DynamicalEngine = @import("dynamical_engine.zig").DynamicalEngine;
const integrator = @import("integrator.zig");
const weak_form = @import("weak_form.zig");
const sr3_mod = @import("sr3.zig");
const SR3Optimizer = sr3_mod.SR3Optimizer;
const SR3Workspace = sr3_mod.SR3Workspace;
const RegularizerType = sr3_mod.RegularizerType;

const c_alloc = std.heap.c_allocator;

// Lightweight adapter allowing `integrator.zig` to step a standalone SSystem (keeping anchors constant).
const SSystemODEAdapter = struct {
    sys: *const SSystem,

    pub fn evaluateDerivative(self: *const SSystemODEAdapter, t: f64, state: []const f64, out_deriv: []f64) void {
        _ = t;
        self.sys.evaluateDerivatives(state, out_deriv[0..self.sys.num_modules]);
        @memset(out_deriv[self.sys.num_modules..self.sys.total_dim], 0.0);
    }
};

// ============================================================================
// C-ABI EXPORTS: S-SYSTEM EVALUATION, INTEGRATION & MEMORY MANAGEMENT
// ============================================================================

export fn ssystem_create(num_modules: usize, num_anchors: usize) ?*SSystem {
    return ssystem_create_regularized(num_modules, num_anchors, 0.0);
}

export fn ssystem_create_regularized(num_modules: usize, num_anchors: usize, reg_floor: f64) ?*SSystem {
    const ptr = c_alloc.create(SSystem) catch return null;
    ptr.* = SSystem.initRegularized(c_alloc, num_modules, num_anchors, reg_floor) catch {
        c_alloc.destroy(ptr);
        return null;
    };
    return ptr;
}

export fn ssystem_destroy(handle: ?*SSystem) void {
    if (handle) |sys| {
        sys.deinit();
        c_alloc.destroy(sys);
    }
}

export fn ssystem_set_regularization_floor(handle: ?*SSystem, reg_floor: f64) c_int {
    if (handle) |sys| {
        sys.setRegularizationFloor(reg_floor) catch return -1;
        return 0;
    }
    return -1;
}

export fn ssystem_set_rates(handle: ?*SSystem, alpha_ptr: [*]const f64, beta_ptr: [*]const f64) void {
    if (handle) |sys| {
        @memcpy(sys.alpha, alpha_ptr[0..sys.num_modules]);
        @memcpy(sys.beta, beta_ptr[0..sys.num_modules]);
    }
}

export fn ssystem_set_kinetic_orders(handle: ?*SSystem, g_ptr: [*]const f64, h_ptr: [*]const f64) void {
    if (handle) |sys| {
        const mat_size = sys.num_modules * sys.total_dim;
        @memcpy(sys.g_matrix, g_ptr[0..mat_size]);
        @memcpy(sys.h_matrix, h_ptr[0..mat_size]);
    }
}

export fn ssystem_get_rates(handle: ?*const SSystem, out_alpha_ptr: [*]f64, out_beta_ptr: [*]f64) void {
    if (handle) |sys| {
        @memcpy(out_alpha_ptr[0..sys.num_modules], sys.alpha);
        @memcpy(out_beta_ptr[0..sys.num_modules], sys.beta);
    }
}

export fn ssystem_get_kinetic_orders(handle: ?*const SSystem, out_g_ptr: [*]f64, out_h_ptr: [*]f64) void {
    if (handle) |sys| {
        const mat_size = sys.num_modules * sys.total_dim;
        @memcpy(out_g_ptr[0..mat_size], sys.g_matrix);
        @memcpy(out_h_ptr[0..mat_size], sys.h_matrix);
    }
}

export fn ssystem_evaluate(handle: ?*SSystem, z_ptr: [*]const f64, out_dxdt_ptr: [*]f64) void {
    if (handle) |sys| {
        sys.evaluateDerivatives(z_ptr[0..sys.total_dim], out_dxdt_ptr[0..sys.num_modules]);
    }
}

export fn ssystem_evaluate_batch(
    handle: ?*SSystem,
    z_batch_ptr: [*]const f64,
    n_cells: usize,
    out_dxdt_ptr: [*]f64,
) void {
    if (handle) |sys| {
        sys.evaluateBatch(
            z_batch_ptr[0 .. n_cells * sys.total_dim],
            n_cells,
            out_dxdt_ptr[0 .. n_cells * sys.num_modules],
        );
    }
}

/// Integrates a standalone S-System forward via RK4 over `n_steps`.
/// `out_trajectory_ptr` must hold `(n_steps + 1) * total_dim` f64 elements.
export fn ssystem_integrate_rk4(
    handle: ?*SSystem,
    z0_ptr: [*]const f64,
    t0: f64,
    dt: f64,
    n_steps: usize,
    enforce_non_negative: c_int,
    out_times_ptr: ?[*]f64,
    out_trajectory_ptr: [*]f64,
) c_int {
    const sys = handle orelse return -1;
    var ws = integrator.IntegratorWorkspace.init(c_alloc, sys.total_dim) catch return -1;
    defer ws.deinit();

    const adapter = SSystemODEAdapter{ .sys = sys };
    const times_opt: ?[]f64 = if (out_times_ptr) |tp| tp[0 .. n_steps + 1] else null;
    integrator.integrateRK4(
        SSystemODEAdapter,
        &adapter,
        &ws,
        z0_ptr[0..sys.total_dim],
        t0,
        dt,
        n_steps,
        enforce_non_negative != 0,
        times_opt,
        out_trajectory_ptr[0 .. (n_steps + 1) * sys.total_dim],
    );
    return 0;
}

/// Propagates an ensemble of `n_cells` initial states in-place over `n_steps` of RK4 + optional
/// anisotropic diffusion `diff_diag_ptr` (`[0..num_modules]`) with zero Python FFI loop overhead.
export fn ssystem_propagate_ensemble_sde(
    handle: ?*SSystem,
    states_ptr: [*]f64,
    n_cells: usize,
    t0: f64,
    dt: f64,
    n_steps: usize,
    diff_diag_ptr: ?[*]const f64,
    seed: u64,
    enforce_non_negative: c_int,
) c_int {
    const sys = handle orelse return -1;
    var ws = integrator.IntegratorWorkspace.init(c_alloc, sys.total_dim) catch return -1;
    defer ws.deinit();

    const adapter = SSystemODEAdapter{ .sys = sys };
    const dd_opt: ?[]const f64 = if (diff_diag_ptr) |dp| dp[0..sys.num_modules] else null;
    integrator.propagateEnsembleSDE(
        SSystemODEAdapter,
        &adapter,
        &ws,
        states_ptr[0 .. n_cells * sys.total_dim],
        n_cells,
        sys.num_modules,
        t0,
        dt,
        n_steps,
        dd_opt,
        seed,
        enforce_non_negative != 0,
    );
    return 0;
}

// ============================================================================
// C-ABI EXPORTS: PORT-HAMILTONIAN DYNAMICS
// ============================================================================

export fn ssystem_porthamiltonian_create(dim: usize) ?*PortHamiltonian {
    const ptr = c_alloc.create(PortHamiltonian) catch return null;
    ptr.* = PortHamiltonian.init(c_alloc, dim) catch {
        c_alloc.destroy(ptr);
        return null;
    };
    return ptr;
}

export fn ssystem_porthamiltonian_destroy(handle: ?*PortHamiltonian) void {
    if (handle) |ph| {
        ph.deinit();
        c_alloc.destroy(ph);
    }
}

export fn ssystem_porthamiltonian_set_circulation(handle: ?*PortHamiltonian, a_mat_ptr: [*]const f64) void {
    if (handle) |ph| {
        ph.setCirculationFromMatrix(a_mat_ptr[0 .. ph.dim * ph.dim]);
    }
}

export fn ssystem_porthamiltonian_set_dissipation_factor(handle: ?*PortHamiltonian, l_mat_ptr: [*]const f64) void {
    if (handle) |ph| {
        ph.setDissipationFromFactor(l_mat_ptr[0 .. ph.dim * ph.dim]);
    }
}

export fn ssystem_porthamiltonian_evaluate(
    handle: ?*PortHamiltonian,
    grad_v_ptr: [*]const f64,
    out_vel_ptr: [*]f64,
) void {
    if (handle) |ph| {
        ph.evaluateVelocity(grad_v_ptr[0..ph.dim], out_vel_ptr[0..ph.dim]);
    }
}

export fn ssystem_porthamiltonian_dissipation_rate(handle: ?*PortHamiltonian, grad_v_ptr: [*]const f64) f64 {
    if (handle) |ph| {
        return ph.computeDissipationRate(grad_v_ptr[0..ph.dim]);
    }
    return 0.0;
}

// ============================================================================
// C-ABI EXPORTS: UNIFIED NON-MARKOVIAN DYNAMICAL ENGINE
// ============================================================================

export fn ssystem_engine_create(
    num_modules: usize,
    num_anchors: usize,
    memory_dim: usize,
    reg_floor: f64,
) ?*DynamicalEngine {
    const ptr = c_alloc.create(DynamicalEngine) catch return null;
    ptr.* = DynamicalEngine.init(c_alloc, num_modules, num_anchors, memory_dim, reg_floor) catch {
        c_alloc.destroy(ptr);
        return null;
    };
    return ptr;
}

export fn ssystem_engine_destroy(handle: ?*DynamicalEngine) void {
    if (handle) |eng| {
        eng.deinit();
        c_alloc.destroy(eng);
    }
}

export fn ssystem_engine_integrate_rk4(
    handle: ?*DynamicalEngine,
    s0_ptr: [*]const f64,
    t0: f64,
    dt: f64,
    n_steps: usize,
    enforce_non_negative: c_int,
    out_times_ptr: ?[*]f64,
    out_trajectory_ptr: [*]f64,
) c_int {
    const eng = handle orelse return -1;
    const dim = eng.stateDim();
    var ws = integrator.IntegratorWorkspace.init(c_alloc, dim) catch return -1;
    defer ws.deinit();

    const times_opt: ?[]f64 = if (out_times_ptr) |tp| tp[0 .. n_steps + 1] else null;
    integrator.integrateRK4(
        DynamicalEngine,
        eng,
        &ws,
        s0_ptr[0..dim],
        t0,
        dt,
        n_steps,
        enforce_non_negative != 0,
        times_opt,
        out_trajectory_ptr[0 .. (n_steps + 1) * dim],
    );
    return 0;
}

// ============================================================================
// C-ABI EXPORTS: SR3 PROXIMAL OPTIMIZER & TRAJECTORY DISCOVERY
// ============================================================================

/// Runs full SR3 optimization loop in native Zig using pre-allocated workspaces.
export fn ssystem_sr3_fit(
    num_samples: usize,
    num_features: usize,
    num_targets: usize,
    theta_t_theta_ptr: [*]const f64,
    theta_t_y_ptr: [*]const f64,
    kappa: f64,
    lambda: f64,
    use_l0: c_int,
    max_iter: usize,
    tol: f64,
    out_w_ptr: [*]f64,
    out_xi_ptr: [*]f64,
) c_int {
    const regularizer: RegularizerType = if (use_l0 != 0) .L0 else .L1;

    const optimizer = SR3Optimizer.init(
        c_alloc,
        num_samples,
        num_features,
        num_targets,
        kappa,
        lambda,
        regularizer,
    );

    var ws = SR3Workspace.init(c_alloc, num_features, num_targets) catch return -1;
    defer ws.deinit();

    const k_dim = num_features;
    const n_dim = num_targets;

    const theta_t_theta = theta_t_theta_ptr[0 .. k_dim * k_dim];
    const theta_t_y = theta_t_y_ptr[0 .. k_dim * n_dim];
    const w_mat = out_w_ptr[0 .. k_dim * n_dim];
    const xi_mat = out_xi_ptr[0 .. k_dim * n_dim];

    const res = optimizer.fitWithWorkspace(&ws, theta_t_theta, theta_t_y, w_mat, xi_mat, null, max_iter, tol) catch {
        return -1;
    };

    return if (res.converged) 0 else 1;
}

/// Discovers sparse S-system kinetic orders `g_matrix` and rate constants `alpha, beta`
/// directly from trajectory snapshots `(times, z_traj)` using finite differences + SR3.
export fn ssystem_discover_from_trajectory(
    handle: ?*SSystem,
    times_ptr: [*]const f64,
    z_traj_ptr: [*]const f64,
    num_samples: usize,
    kappa: f64,
    lambda: f64,
    use_l0: c_int,
    out_rmse_ptr: ?*f64,
) c_int {
    const sys = handle orelse return -1;
    if (num_samples < 3) return -1;

    const d_dim = sys.total_dim;
    const dzdt = c_alloc.alloc(f64, num_samples * d_dim) catch return -1;
    defer c_alloc.free(dzdt);

    sr3_mod.estimateTrajectoryDerivatives(
        times_ptr[0..num_samples],
        z_traj_ptr[0 .. num_samples * d_dim],
        num_samples,
        d_dim,
        dzdt,
    ) catch return -1;

    const cfg = sr3_mod.DiscoveryConfig{
        .kappa = kappa,
        .lambda = lambda,
        .regularizer = if (use_l0 != 0) .L0 else .L1,
    };

    const metrics = sr3_mod.discoverSSystemFirstOrderClearance(
        c_alloc,
        sys,
        z_traj_ptr[0 .. num_samples * d_dim],
        dzdt,
        num_samples,
        d_dim,
        cfg,
    ) catch return -1;

    if (out_rmse_ptr) |rmse_out| {
        rmse_out.* = metrics.derivative_rmse;
    }
    return 0;
}

/// Discovers sparse S-system parameters directly from single-cell velocity snapshots
/// (e.g. RNA velocity / metabolic labeling on a static M=1 cohort).
/// `states_ptr` is [num_cells x total_dim], `velocities_ptr` is [num_cells x num_modules].
export fn ssystem_discover_from_velocity(
    handle: ?*SSystem,
    states_ptr: [*]const f64,
    velocities_ptr: [*]const f64,
    num_cells: usize,
    kappa: f64,
    lambda: f64,
    use_l0: c_int,
    out_rmse_ptr: ?*f64,
) c_int {
    const sys = handle orelse return -1;
    if (num_cells < sys.total_dim + 3) return -1;

    const cfg = sr3_mod.DiscoveryConfig{
        .kappa = kappa,
        .lambda = lambda,
        .regularizer = if (use_l0 != 0) .L0 else .L1,
    };

    const metrics = sr3_mod.discoverSSystemFirstOrderClearance(
        c_alloc,
        sys,
        states_ptr[0 .. num_cells * sys.total_dim],
        velocities_ptr[0 .. num_cells * sys.num_modules],
        num_cells,
        sys.num_modules,
        cfg,
    ) catch return -1;

    if (out_rmse_ptr) |rmse_out| {
        rmse_out.* = metrics.derivative_rmse;
    }
    return 0;
}

fn runWeakFormCABI(
    sys: *SSystem,
    times_ptr: [*]const f64,
    cell_counts_ptr: [*]const usize,
    num_timepoints: usize,
    states_ptr: [*]const f64,
    growth_rates_ptr: ?[*]const f64,
    total_cells: usize,
    n_1d_per_dim: usize,
    n_manifold: usize,
    lambda_l1: f64,
    lambda_l2: f64,
    max_self_order: f64,
    learn_diffusion: bool,
    learn_h_orders: bool,
    learn_growth_scale: bool,
    out_rmse_ptr: ?*f64,
    out_diffusion_ptr: ?*f64,
    out_diff_vec_ptr: ?[*]f64,
    out_growth_scale_ptr: ?*f64,
) c_int {
    if (num_timepoints < 2) return -1;

    const gr_opt: ?[]const f64 = if (growth_rates_ptr) |gp| gp[0..total_cells] else null;
    var ds = weak_form.SnapshotDataset.initWithGrowth(
        c_alloc,
        times_ptr[0..num_timepoints],
        cell_counts_ptr[0..num_timepoints],
        states_ptr[0 .. total_cells * sys.total_dim],
        gr_opt,
        sys.total_dim,
    ) catch return -1;
    defer ds.deinit();

    var bank = weak_form.TestFunctionBank.buildFromDataset(
        c_alloc,
        &ds,
        sys.num_modules,
        n_1d_per_dim,
        n_manifold,
    ) catch return -1;
    defer bank.deinit();

    const metrics = weak_form.discoverWeakFormSSystem(
        c_alloc,
        sys,
        &ds,
        &bank,
        .{
            .lambda_l1 = lambda_l1,
            .lambda_l2 = lambda_l2,
            .max_self_order = max_self_order,
            .learn_diffusion = learn_diffusion,
            .learn_h_orders = learn_h_orders,
            .learn_growth_scale = learn_growth_scale,
        },
    ) catch return -1;

    if (out_rmse_ptr) |r| r.* = metrics.weak_residual_rmse;
    if (out_diffusion_ptr) |d| d.* = metrics.estimated_diffusion;
    if (out_diff_vec_ptr) |dv| {
        const count = @min(sys.num_modules, metrics.num_diff_modules);
        for (0..count) |i| dv[i] = metrics.diffusion_per_module[i];
    }
    if (out_growth_scale_ptr) |g| g.* = metrics.estimated_growth_scale;
    return 0;
}

/// Discovers sparse S-system parameters directly from unpaired single-cell snapshots
/// via Manifold Weak-Form Fokker-Planck / Continuity equations (no trajectories required).
export fn ssystem_discover_weak_form(
    handle: ?*SSystem,
    times_ptr: [*]const f64,
    cell_counts_ptr: [*]const usize,
    num_timepoints: usize,
    states_ptr: [*]const f64,
    total_cells: usize,
    n_1d_per_dim: usize,
    n_manifold: usize,
    lambda_l1: f64,
    learn_diffusion: c_int,
    learn_h_orders: c_int,
    out_rmse_ptr: ?*f64,
    out_diffusion_ptr: ?*f64,
) c_int {
    const sys = handle orelse return -1;
    return runWeakFormCABI(
        sys,
        times_ptr,
        cell_counts_ptr,
        num_timepoints,
        states_ptr,
        null,
        total_cells,
        n_1d_per_dim,
        n_manifold,
        lambda_l1,
        1e-4,
        0.65,
        learn_diffusion != 0,
        learn_h_orders != 0,
        false,
        out_rmse_ptr,
        out_diffusion_ptr,
        null,
        null,
    );
}

/// Discovers sparse S-system parameters from unpaired snapshots while explicitly
/// accounting for differential cell proliferation / death (`growth_rates_ptr`).
export fn ssystem_discover_weak_form_with_growth(
    handle: ?*SSystem,
    times_ptr: [*]const f64,
    cell_counts_ptr: [*]const usize,
    num_timepoints: usize,
    states_ptr: [*]const f64,
    growth_rates_ptr: ?[*]const f64,
    total_cells: usize,
    n_1d_per_dim: usize,
    n_manifold: usize,
    lambda_l1: f64,
    learn_diffusion: c_int,
    learn_h_orders: c_int,
    learn_growth_scale: c_int,
    out_rmse_ptr: ?*f64,
    out_diffusion_ptr: ?*f64,
    out_growth_scale_ptr: ?*f64,
) c_int {
    const sys = handle orelse return -1;
    return runWeakFormCABI(
        sys,
        times_ptr,
        cell_counts_ptr,
        num_timepoints,
        states_ptr,
        growth_rates_ptr,
        total_cells,
        n_1d_per_dim,
        n_manifold,
        lambda_l1,
        1e-4,
        0.65,
        learn_diffusion != 0,
        learn_h_orders != 0,
        learn_growth_scale != 0,
        out_rmse_ptr,
        out_diffusion_ptr,
        null,
        out_growth_scale_ptr,
    );
}

/// Full weak-form discovery endpoint exposing Elastic-Net L2, self-order cap, and per-module diffusivity vector.
export fn ssystem_discover_weak_form_full(
    handle: ?*SSystem,
    times_ptr: [*]const f64,
    cell_counts_ptr: [*]const usize,
    num_timepoints: usize,
    states_ptr: [*]const f64,
    growth_rates_ptr: ?[*]const f64,
    total_cells: usize,
    n_1d_per_dim: usize,
    n_manifold: usize,
    lambda_l1: f64,
    lambda_l2: f64,
    max_self_order: f64,
    learn_diffusion: c_int,
    learn_h_orders: c_int,
    learn_growth_scale: c_int,
    out_rmse_ptr: ?*f64,
    out_diffusion_ptr: ?*f64,
    out_diff_vec_ptr: ?[*]f64,
    out_growth_scale_ptr: ?*f64,
) c_int {
    const sys = handle orelse return -1;
    return runWeakFormCABI(
        sys,
        times_ptr,
        cell_counts_ptr,
        num_timepoints,
        states_ptr,
        growth_rates_ptr,
        total_cells,
        n_1d_per_dim,
        n_manifold,
        lambda_l1,
        lambda_l2,
        max_self_order,
        learn_diffusion != 0,
        learn_h_orders != 0,
        learn_growth_scale != 0,
        out_rmse_ptr,
        out_diffusion_ptr,
        out_diff_vec_ptr,
        out_growth_scale_ptr,
    );
}
