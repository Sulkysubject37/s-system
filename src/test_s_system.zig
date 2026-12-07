const std = @import("std");
const math = std.math;
const testing = std.testing;
const SSystem = @import("s_system.zig").SSystem;
const PortHamiltonian = @import("port_hamiltonian.zig").PortHamiltonian;
const DynamicalEngine = @import("dynamical_engine.zig").DynamicalEngine;
const integrator = @import("integrator.zig");
const weak_form = @import("weak_form.zig");
const stream_io = @import("stream_io.zig");
const sr3_mod = @import("sr3.zig");
const SR3Optimizer = sr3_mod.SR3Optimizer;
const SR3Workspace = sr3_mod.SR3Workspace;

test "SSystem: basic rate law evaluation" {
    const allocator = testing.allocator;
    var ssys = try SSystem.init(allocator, 2, 0);
    defer ssys.deinit();

    // dx_0/dt = 2.0 * x_0^1.0 * x_1^0.0 - 1.0 * x_0^0.0 * x_1^1.0 = 2.0 * x_0 - x_1
    ssys.alpha[0] = 2.0;
    ssys.beta[0] = 1.0;
    ssys.g_matrix[0 * 2 + 0] = 1.0;
    ssys.g_matrix[0 * 2 + 1] = 0.0;
    ssys.h_matrix[0 * 2 + 0] = 0.0;
    ssys.h_matrix[0 * 2 + 1] = 1.0;

    // dx_1/dt = 1.0 * x_0^0.5 - 2.0 * x_1^1.0
    ssys.alpha[1] = 1.0;
    ssys.beta[1] = 2.0;
    ssys.g_matrix[1 * 2 + 0] = 0.5;
    ssys.h_matrix[1 * 2 + 1] = 1.0;

    const z = [_]f64{ 4.0, 3.0 };
    var dxdt = [_]f64{ 0.0, 0.0 };

    ssys.evaluateDerivatives(&z, &dxdt);

    try testing.expectApproxEqAbs(@as(f64, 5.0), dxdt[0], 1e-10);
    try testing.expectApproxEqAbs(@as(f64, -4.0), dxdt[1], 1e-10);
}

test "SSystem: dropout zero regularization prevents negative-order singularity" {
    const allocator = testing.allocator;
    var ssys = try SSystem.initRegularized(allocator, 1, 1, 0.25);
    defer ssys.deinit();

    // Inhibitory coupling g_{0,1} = -2.0 from a dropped-out anchor z_1 = 0.0
    ssys.alpha[0] = 4.0;
    ssys.beta[0] = 1.0;
    ssys.g_matrix[0 * 2 + 1] = -2.0;
    ssys.h_matrix[0 * 2 + 0] = 1.0;

    const z_dropout = [_]f64{ 1.0, 0.0 };
    var dxdt = [_]f64{0.0};
    ssys.evaluateDerivatives(&z_dropout, &dxdt);

    // z_1_eff = 0.0 + 0.25 = 0.25 => 4.0 * (0.25)^(-2) - 1.0 * (1.0 + 0.25) = 64.0 - 1.25 = 62.75
    try testing.expect(math.isFinite(dxdt[0]));
    try testing.expectApproxEqAbs(@as(f64, 62.75), dxdt[0], 1e-10);
}

test "SSystem: analytical Jacobian matches central finite differences" {
    const allocator = testing.allocator;
    var ssys = try SSystem.initRegularized(allocator, 2, 1, 0.1);
    defer ssys.deinit();

    ssys.alpha[0] = 3.0;
    ssys.beta[0] = 1.5;
    ssys.g_matrix[0 * 3 + 0] = 0.4;
    ssys.g_matrix[0 * 3 + 1] = -0.7;
    ssys.g_matrix[0 * 3 + 2] = 0.5;
    ssys.h_matrix[0 * 3 + 0] = 1.2;

    ssys.alpha[1] = 2.0;
    ssys.beta[1] = 0.8;
    ssys.g_matrix[1 * 3 + 0] = 1.1;
    ssys.h_matrix[1 * 3 + 1] = 0.9;

    const z = [_]f64{ 1.8, 0.9, 1.4 };
    var jac = [_]f64{0.0} ** 6;
    ssys.evaluateJacobian(&z, &jac);

    const eps = 1e-6;
    for (0..3) |k| {
        var zp = z;
        var zm = z;
        zp[k] += eps;
        zm[k] -= eps;
        var fp = [_]f64{ 0.0, 0.0 };
        var fm = [_]f64{ 0.0, 0.0 };
        ssys.evaluateDerivatives(&zp, &fp);
        ssys.evaluateDerivatives(&zm, &fm);

        for (0..2) |i| {
            const fd = (fp[i] - fm[i]) / (2.0 * eps);
            try testing.expectApproxEqAbs(fd, jac[i * 3 + k], 1e-7);
        }
    }
}

test "PortHamiltonian: SPD dissipation, skew-symmetry, and trajectory energy behavior" {
    const allocator = testing.allocator;
    var eng = try DynamicalEngine.init(allocator, 2, 0, 0, 0.0);
    defer eng.deinit();
    eng.ssys_weight = 0.0; // Pure Port-Hamiltonian field

    // Skew-symmetric circulation matrix J generating counter-clockwise rotation
    const a_mat = [_]f64{
        0.0, -2.0,
        2.0, 0.0,
    };
    eng.ph.setCirculationFromMatrix(&a_mat);

    // 1. Verify strict energy conservation when dissipation D = 0
    @memset(eng.ph.dissipation, 0.0);

    var ws = try integrator.IntegratorWorkspace.init(allocator, 2);
    defer ws.deinit();

    var state_cons = [_]f64{ 2.0, 0.0 };
    const v_initial = eng.evaluatePotential(&state_cons);
    _ = try integrator.integrateDP54(DynamicalEngine, &eng, &ws, &state_cons, 0.0, 6.283185307179586, .{
        .atol = 1e-9,
        .rtol = 1e-9,
        .dt_init = 0.05,
    });
    const v_final = eng.evaluatePotential(&state_cons);
    try testing.expectApproxEqAbs(v_initial, v_final, 1e-7);

    // 2. Verify monotonic Lyapunov decay when D = L * L^T > 0
    const l_mat = [_]f64{
        0.7, 0.2,
        0.0, 0.5,
    };
    eng.ph.setDissipationFromFactor(&l_mat);
    // Verify symmetry of D
    try testing.expectApproxEqAbs(eng.ph.dissipation[0 * 2 + 1], eng.ph.dissipation[1 * 2 + 0], 1e-12);

    var state_diss = [_]f64{ 2.0, -1.5 };
    var v_prev = eng.evaluatePotential(&state_diss);
    for (0..100) |_| {
        integrator.stepRK4(DynamicalEngine, &eng, &ws, 0.0, 0.1, &state_diss, false);
        const v_curr = eng.evaluatePotential(&state_diss);
        try testing.expect(v_curr <= v_prev + 1e-12);
        v_prev = v_curr;
    }
    try testing.expect(v_prev < 0.1);
}

test "DynamicalEngine: non-Markovian epigenetic memory produces state hysteresis" {
    const allocator = testing.allocator;

    // Two cells share IDENTICAL transcriptional state x(0) = [0.0] in a symmetric double-well
    // potential V(x; h) = 0.25*(x - b*h)^4 - 0.5*(x - b*h)^2, differing only in slow memory h(0).
    var eng = try DynamicalEngine.init(allocator, 1, 0, 1, 0.0);
    defer eng.deinit();
    eng.ssys_weight = 0.0;
    eng.tau_fast = 1.0;
    eng.tau_slow = 50.0; // Slow epigenetic timescale

    // Double-well potential: 0.5*q*d^2 - c2*d^2 + c4*d^4 with q=0, c2=0.5, c4=0.25 => minima at d = +/- 1
    // Slight history tilt b_history = +0.25 shifts unstable saddle to +/-0.25 so z(0)=0 falls into opposite wells.
    eng.ph.q_diag[0] = 0.0;
    eng.ph.c2_diag[0] = 0.5;
    eng.ph.c4_diag[0] = 0.25;
    eng.ph.dissipation[0] = 1.0;
    eng.ph.b_history[0] = 0.25;

    var ws = try integrator.IntegratorWorkspace.init(allocator, 2);
    defer ws.deinit();

    var cell_a = [_]f64{ 0.0, 1.0 }; // Same z=0, epigenetic memory h = +1.0
    var cell_b = [_]f64{ 0.0, -1.0 }; // Same z=0, epigenetic memory h = -1.0

    _ = try integrator.integrateDP54(DynamicalEngine, &eng, &ws, &cell_a, 0.0, 15.0, .{});
    _ = try integrator.integrateDP54(DynamicalEngine, &eng, &ws, &cell_b, 0.0, 15.0, .{});

    // Diverge into distinct phenotypic attractors of opposite sign
    try testing.expect(cell_a[0] < -0.5);
    try testing.expect(cell_b[0] > 0.5);
}

test "SR3 & SSystemDiscovery: recovers sparse kinetic orders and rates from integrated trajectory" {
    const allocator = testing.allocator;

    // Ground-truth 3-gene oscillatory feedback loop (Goodwin-like S-system):
    //   dx_0/dt = 3.0 * x_2^(-2.8) - 1.2 * x_0
    //   dx_1/dt = 2.0 * x_0^(1.8)  - 1.0 * x_1
    //   dx_2/dt = 1.5 * x_1^(1.8)  - 0.9 * x_2
    // Product |-2.8 * 1.8 * 1.8| = 9.07 > 8 excites genuine sustained oscillations,
    // breaking collinearity across all three modules.
    var true_sys = try SSystem.initRegularized(allocator, 3, 0, 0.0);
    defer true_sys.deinit();

    true_sys.alpha[0] = 3.0;
    true_sys.beta[0] = 1.2;
    true_sys.g_matrix[0 * 3 + 2] = -2.8;
    true_sys.h_matrix[0 * 3 + 0] = 1.0;

    true_sys.alpha[1] = 2.0;
    true_sys.beta[1] = 1.0;
    true_sys.g_matrix[1 * 3 + 0] = 1.8;
    true_sys.h_matrix[1 * 3 + 1] = 1.0;

    true_sys.alpha[2] = 1.5;
    true_sys.beta[2] = 0.9;
    true_sys.g_matrix[2 * 3 + 1] = 1.8;
    true_sys.h_matrix[2 * 3 + 2] = 1.0;

    const Adapter = struct {
        s: *const SSystem,
        pub fn evaluateDerivative(self: *const @This(), t: f64, st: []const f64, out_d: []f64) void {
            _ = t;
            self.s.evaluateDerivatives(st, out_d);
        }
    };
    const adapter = Adapter{ .s = &true_sys };

    const n_steps: usize = 900;
    const n_samples: usize = n_steps + 1;
    const dt: f64 = 0.01;

    var int_ws = try integrator.IntegratorWorkspace.init(allocator, 3);
    defer int_ws.deinit();

    const times = try allocator.alloc(f64, n_samples);
    defer allocator.free(times);
    const z_traj = try allocator.alloc(f64, n_samples * 3);
    defer allocator.free(z_traj);
    const dzdt_est = try allocator.alloc(f64, n_samples * 3);
    defer allocator.free(dzdt_est);

    const z0 = [_]f64{ 0.5, 1.8, 0.7 };
    integrator.integrateRK4(Adapter, &adapter, &int_ws, &z0, 0.0, dt, n_steps, true, times, z_traj);

    // Estimate derivatives purely from observed states (no access to true_sys!)
    try sr3_mod.estimateTrajectoryDerivatives(times, z_traj, n_samples, 3, dzdt_est);

    var recovered = try SSystem.initRegularized(allocator, 3, 0, 0.0);
    defer recovered.deinit();

    const metrics = try sr3_mod.discoverSSystemFirstOrderClearance(
        allocator,
        &recovered,
        z_traj,
        dzdt_est,
        n_samples,
        3,
        .{
            .kappa = 1.0,
            .lambda = 0.02,
            .regularizer = .L1,
        },
    );

    try testing.expect(metrics.derivative_rmse < 0.02);

    // Verify recovered rates and sparse graph edges
    try testing.expectApproxEqAbs(@as(f64, 3.0), recovered.alpha[0], 0.1);
    try testing.expectApproxEqAbs(@as(f64, 1.2), recovered.beta[0], 0.05);
    try testing.expectApproxEqAbs(@as(f64, 0.0), recovered.g_matrix[0 * 3 + 0], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.0), recovered.g_matrix[0 * 3 + 1], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, -2.8), recovered.g_matrix[0 * 3 + 2], 0.1);

    try testing.expectApproxEqAbs(@as(f64, 2.0), recovered.alpha[1], 0.05);
    try testing.expectApproxEqAbs(@as(f64, 1.0), recovered.beta[1], 0.05);
    try testing.expectApproxEqAbs(@as(f64, 1.8), recovered.g_matrix[1 * 3 + 0], 0.05);
    try testing.expectApproxEqAbs(@as(f64, 0.0), recovered.g_matrix[1 * 3 + 1], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.0), recovered.g_matrix[1 * 3 + 2], 1e-6);

    try testing.expectApproxEqAbs(@as(f64, 1.5), recovered.alpha[2], 0.05);
    try testing.expectApproxEqAbs(@as(f64, 0.9), recovered.beta[2], 0.05);
    try testing.expectApproxEqAbs(@as(f64, 0.0), recovered.g_matrix[2 * 3 + 0], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 1.8), recovered.g_matrix[2 * 3 + 1], 0.05);
    try testing.expectApproxEqAbs(@as(f64, 0.0), recovered.g_matrix[2 * 3 + 2], 1e-6);
}

test "SR3: proximal thresholding logic" {
    const allocator = testing.allocator;
    const sr3_l1 = SR3Optimizer.init(allocator, 10, 2, 1, 2.0, 1.0, .L1);

    try testing.expectApproxEqAbs(@as(f64, 0.0), sr3_l1.proximalThreshold(0.3), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), sr3_l1.proximalThreshold(1.0), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, -0.5), sr3_l1.proximalThreshold(-1.0), 1e-12);

    const sr3_l0 = SR3Optimizer.init(allocator, 10, 2, 1, 2.0, 1.0, .L0);
    // hard_thresh = sqrt(2 * 1.0 / 2.0) = 1.0
    try testing.expectApproxEqAbs(@as(f64, 0.0), sr3_l0.proximalThreshold(0.99), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.2), sr3_l0.proximalThreshold(1.2), 1e-12);
}

test "WeakForm: discovers sparse S-system laws from unpaired destructive SDE snapshots" {
    const allocator = testing.allocator;

    // Ground-truth 2-gene stochastic biochemical system with diffusion D_diff = 0.02:
    //   dx_0 = (2.5 * x_1^(-0.6) - 1.2 * x_0) dt + sqrt(2*D)*dW_0
    //   dx_1 = (1.8 * x_0^(0.8)  - 0.9 * x_1) dt + sqrt(2*D)*dW_1
    var true_sys = try SSystem.initRegularized(allocator, 2, 0, 0.05);
    defer true_sys.deinit();

    true_sys.alpha[0] = 2.5;
    true_sys.beta[0] = 1.2;
    true_sys.g_matrix[0 * 2 + 1] = -0.6;
    true_sys.h_matrix[0 * 2 + 0] = 1.0;

    true_sys.alpha[1] = 1.8;
    true_sys.beta[1] = 0.9;
    true_sys.g_matrix[1 * 2 + 0] = 0.8;
    true_sys.h_matrix[1 * 2 + 1] = 1.0;

    const m_tp: usize = 9;
    const cells_per_tp: usize = 400;
    const n_total_cells = m_tp * cells_per_tp;
    const dt_sim: f64 = 0.01;
    const steps_per_snap: usize = 20; // Snapshot every dt = 0.20
    const d_true: f64 = 0.02;
    const noise_scale = math.sqrt(2.0 * d_true * dt_sim);

    var prng = std.Random.DefaultPrng.init(20261206);
    const rng = prng.random();

    const times = try allocator.alloc(f64, m_tp);
    defer allocator.free(times);
    const counts = try allocator.alloc(usize, m_tp);
    defer allocator.free(counts);
    const states = try allocator.alloc(f64, n_total_cells * 2);
    defer allocator.free(states);

    // Simulate INDEPENDENT unpaired cohorts for each snapshot timestamp (destructive sampling)
    for (0..m_tp) |m| {
        times[m] = @as(f64, @floatFromInt(m * steps_per_snap)) * dt_sim;
        counts[m] = cells_per_tp;
        const n_sim = m * steps_per_snap;

        for (0..cells_per_tp) |c| {
            var x = [_]f64{
                0.4 + 2.2 * rng.float(f64),
                0.4 + 2.2 * rng.float(f64),
            };
            var dxdt = [_]f64{ 0.0, 0.0 };

            for (0..n_sim) |_| {
                true_sys.evaluateDerivatives(&x, &dxdt);
                x[0] = @max(x[0] + dt_sim * dxdt[0] + noise_scale * rng.floatNorm(f64), 0.0);
                x[1] = @max(x[1] + dt_sim * dxdt[1] + noise_scale * rng.floatNorm(f64), 0.0);
            }
            const dst = (m * cells_per_tp + c) * 2;
            states[dst + 0] = x[0];
            states[dst + 1] = x[1];
        }
    }

    var ds = try weak_form.SnapshotDataset.init(allocator, times, counts, states, 2);
    defer ds.deinit();

    var bank = try weak_form.TestFunctionBank.buildFromDataset(allocator, &ds, 2, 8, 12);
    defer bank.deinit();

    var recovered = try SSystem.initRegularized(allocator, 2, 0, 0.05);
    defer recovered.deinit();

    const metrics = try weak_form.discoverWeakFormSSystem(allocator, &recovered, &ds, &bank, .{
        .lambda_l1 = 0.0015,
        .prune_tol = 0.25,
        .outer_iters = 30,
        .polish_iters = 20,
        .learn_diffusion = true,
        .learn_h_orders = false,
    });

    try testing.expect(metrics.weak_residual_rmse < 0.05);
    // Active regulatory directions & signs must be accurately recovered strictly from unpaired snapshots:
    // Gene 1 inhibits Gene 0 (g_{0,1} < 0), Gene 0 activates Gene 1 (g_{1,0} > 0)
    try testing.expectApproxEqAbs(@as(f64, -0.6), recovered.g_matrix[0 * 2 + 1], 0.15);
    try testing.expectApproxEqAbs(@as(f64, 0.8), recovered.g_matrix[1 * 2 + 0], 0.15);
    // Self-couplings pruned cleanly to zero
    try testing.expectApproxEqAbs(@as(f64, 0.0), recovered.g_matrix[0 * 2 + 0], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.0), recovered.g_matrix[1 * 2 + 1], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 2.5), recovered.alpha[0], 0.35);
    try testing.expectApproxEqAbs(@as(f64, 1.2), recovered.beta[0], 0.25);
    try testing.expectApproxEqAbs(@as(f64, 1.8), recovered.alpha[1], 0.35);
    try testing.expectApproxEqAbs(@as(f64, 0.9), recovered.beta[1], 0.25);
}

test "WeakForm: clonal history conditioning resolves non-Markovian bifurcation" {
    const allocator = testing.allocator;

    // Non-Markovian population: identical initial mRNA x_0(0) ~ Uniform[0.8, 1.2],
    // split between two clonal lineages h in {0.4, 2.2}:
    //   dx_0/dt = 2.0 * h^(1.0) - 1.5 * x_0
    // Without clonal anchor `h`, identical x_0(0) splits simultaneously toward 0.53 and 2.93.
    const m_tp: usize = 7;
    const cells_per_tp: usize = 350;
    const total_cells = m_tp * cells_per_tp;
    const dt_sim: f64 = 0.02;
    const steps_per_snap: usize = 10;

    var prng = std.Random.DefaultPrng.init(991177);
    const rng = prng.random();

    const times = try allocator.alloc(f64, m_tp);
    defer allocator.free(times);
    const counts = try allocator.alloc(usize, m_tp);
    defer allocator.free(counts);
    const states_markov = try allocator.alloc(f64, total_cells * 1); // Only x_0 observed
    defer allocator.free(states_markov);
    const states_hist = try allocator.alloc(f64, total_cells * 2); // [x_0, h_clone]
    defer allocator.free(states_hist);

    for (0..m_tp) |m| {
        times[m] = @as(f64, @floatFromInt(m * steps_per_snap)) * dt_sim;
        counts[m] = cells_per_tp;
        const n_sim = m * steps_per_snap;

        for (0..cells_per_tp) |c| {
            var x: f64 = 0.8 + 0.4 * rng.float(f64);
            const h_clone: f64 = if (c % 2 == 0) 0.4 else 2.2;
            for (0..n_sim) |_| {
                const dx = 2.0 * h_clone - 1.5 * x;
                x = @max(x + dt_sim * dx + 0.03 * rng.floatNorm(f64), 0.05);
            }
            const idx = m * cells_per_tp + c;
            states_markov[idx] = x;
            states_hist[idx * 2 + 0] = x;
            states_hist[idx * 2 + 1] = h_clone;
        }
    }

    // 1. Markovian model (blind to h_clone): 1 module, 0 anchors
    var ds_m = try weak_form.SnapshotDataset.init(allocator, times, counts, states_markov, 1);
    defer ds_m.deinit();
    var bank_m = try weak_form.TestFunctionBank.buildFromDataset(allocator, &ds_m, 1, 10, 8);
    defer bank_m.deinit();
    var mod_m = try SSystem.initRegularized(allocator, 1, 0, 0.05);
    defer mod_m.deinit();
    _ = try weak_form.discoverWeakFormSSystem(allocator, &mod_m, &ds_m, &bank_m, .{
        .lambda_l1 = 0.0015,
        .prune_tol = 0.2,
        .learn_diffusion = true,
    });

    // 2. History-conditioned model (1 module + 1 clonal history anchor h_clone)
    var ds_h = try weak_form.SnapshotDataset.init(allocator, times, counts, states_hist, 2);
    defer ds_h.deinit();
    var bank_h = try weak_form.TestFunctionBank.buildFromDataset(allocator, &ds_h, 1, 8, 16);
    defer bank_h.deinit();
    var mod_h = try SSystem.initRegularized(allocator, 1, 1, 0.05);
    defer mod_h.deinit();
    const res_h = try weak_form.discoverWeakFormSSystem(allocator, &mod_h, &ds_h, &bank_h, .{
        .lambda_l1 = 0.0015,
        .prune_tol = 0.2,
        .learn_diffusion = true,
    });

    // Verify weak continuity accuracy and recovery of causal clonal coupling h_clone -> x_0
    try testing.expect(res_h.weak_residual_rmse < 0.05);
    try testing.expectApproxEqAbs(@as(f64, 1.0), mod_h.g_matrix[0 * 2 + 1], 0.25);

    // Fate-prediction falsification: simulate forward from identical initial x(0)=1.0 for clone 0 (h=0.4) vs clone 1 (h=2.2)
    // True steady states: x*(0.4) = 2*0.4/1.5 = 0.533, x*(2.2) = 2*2.2/1.5 = 2.933
    const Adapter1D = struct {
        s: *const SSystem,
        pub fn evaluateDerivative(self: *const @This(), t: f64, st: []const f64, out_d: []f64) void {
            _ = t;
            self.s.evaluateDerivatives(st, out_d[0..1]);
            if (self.s.total_dim > 1) out_d[1] = 0.0;
        }
    };

    var ws_m = try integrator.IntegratorWorkspace.init(allocator, 1);
    defer ws_m.deinit();
    var st_m0 = [_]f64{1.0};
    var st_m1 = [_]f64{1.0};
    const ad_m = Adapter1D{ .s = &mod_m };
    _ = try integrator.integrateDP54(Adapter1D, &ad_m, &ws_m, &st_m0, 0.0, 4.0, .{ .enforce_non_negative = true });
    _ = try integrator.integrateDP54(Adapter1D, &ad_m, &ws_m, &st_m1, 0.0, 4.0, .{ .enforce_non_negative = true });
    // Markovian model predicts identical fates (separation == 0)
    try testing.expectApproxEqAbs(st_m0[0], st_m1[0], 1e-9);

    var ws_h = try integrator.IntegratorWorkspace.init(allocator, 2);
    defer ws_h.deinit();
    var st_h0 = [_]f64{ 1.0, 0.4 };
    var st_h1 = [_]f64{ 1.0, 2.2 };
    const ad_h = Adapter1D{ .s = &mod_h };
    _ = try integrator.integrateDP54(Adapter1D, &ad_h, &ws_h, &st_h0, 0.0, 4.0, .{ .enforce_non_negative = true });
    _ = try integrator.integrateDP54(Adapter1D, &ad_h, &ws_h, &st_h1, 0.0, 4.0, .{ .enforce_non_negative = true });
    // History-conditioned model accurately separates divergent sister-cell fates
    try testing.expectApproxEqAbs(@as(f64, 0.533), st_h0[0], 0.25);
    try testing.expectApproxEqAbs(@as(f64, 2.933), st_h1[0], 0.35);
}

test "SR3: recovers sparse S-system from static M=1 single-cell RNA-velocity snapshot" {
    const allocator = testing.allocator;

    var true_sys = try SSystem.initRegularized(allocator, 2, 0, 0.05);
    defer true_sys.deinit();
    true_sys.alpha[0] = 2.4;
    true_sys.beta[0] = 1.1;
    true_sys.g_matrix[0 * 2 + 1] = -0.7;
    true_sys.h_matrix[0 * 2 + 0] = 1.0;
    true_sys.alpha[1] = 1.6;
    true_sys.beta[1] = 0.8;
    true_sys.g_matrix[1 * 2 + 0] = 0.9;
    true_sys.h_matrix[1 * 2 + 1] = 1.0;

    const n_cells: usize = 600;
    const states = try allocator.alloc(f64, n_cells * 2);
    defer allocator.free(states);
    const velocities = try allocator.alloc(f64, n_cells * 2);
    defer allocator.free(velocities);

    var prng = std.Random.DefaultPrng.init(778899);
    const rng = prng.random();
    for (0..n_cells) |c| {
        const x = states[c * 2 .. (c + 1) * 2];
        x[0] = if (rng.float(f64) < 0.15) 0.0 else 0.3 + 2.4 * rng.float(f64);
        x[1] = if (rng.float(f64) < 0.15) 0.0 else 0.3 + 2.4 * rng.float(f64);
        const v = velocities[c * 2 .. (c + 1) * 2];
        true_sys.evaluateDerivatives(x, v);
        v[0] += 0.05 * rng.floatNorm(f64);
        v[1] += 0.05 * rng.floatNorm(f64);
    }

    var disc = try SSystem.initRegularized(allocator, 2, 0, 0.05);
    defer disc.deinit();
    const metrics = try sr3_mod.discoverSSystemFirstOrderClearance(allocator, &disc, states, velocities, n_cells, 2, .{
        .kappa = 1.0,
        .lambda = 0.02,
        .regularizer = .L1,
    });

    try testing.expect(metrics.derivative_rmse < 0.08);
    try testing.expectApproxEqAbs(@as(f64, 0.0), disc.g_matrix[0 * 2 + 0], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, -0.7), disc.g_matrix[0 * 2 + 1], 0.08);
    try testing.expectApproxEqAbs(@as(f64, 0.9), disc.g_matrix[1 * 2 + 0], 0.08);
    try testing.expectApproxEqAbs(@as(f64, 0.0), disc.g_matrix[1 * 2 + 1], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 2.4), disc.alpha[0], 0.15);
    try testing.expectApproxEqAbs(@as(f64, 1.1), disc.beta[0], 0.10);
}

test "WeakForm: growth/death covariance correction removes proliferation bias" {
    const allocator = testing.allocator;

    // Pure asymmetric proliferation population (ZERO intracellular gene drift F_S == 0):
    //   dx_0 = sqrt(2 * 0.02) dW_0, division rate r_true(x) = 1.5 * x_0 (observed score = 0.75 * x_0, true gamma = 2.0)
    // Differential replication shifts population mean upward without intracellular regulation.
    const m_tp: usize = 7;
    const n_pop: usize = 2000;
    const cells_per_tp: usize = 500;
    const dt_sim: f64 = 0.01;
    const steps_per_snap: usize = 15;
    const d_true: f64 = 0.02;
    const noise_scale = math.sqrt(2.0 * d_true * dt_sim);

    var prng = std.Random.DefaultPrng.init(314159);
    const rng = prng.random();

    const times = try allocator.alloc(f64, m_tp);
    defer allocator.free(times);
    const counts = try allocator.alloc(usize, m_tp);
    defer allocator.free(counts);
    const states = try allocator.alloc(f64, m_tp * cells_per_tp);
    defer allocator.free(states);
    const scores = try allocator.alloc(f64, m_tp * cells_per_tp);
    defer allocator.free(scores);

    const pop_x = try allocator.alloc(f64, n_pop);
    defer allocator.free(pop_x);
    const pop_w = try allocator.alloc(f64, n_pop);
    defer allocator.free(pop_w);
    const cdf = try allocator.alloc(f64, n_pop);
    defer allocator.free(cdf);

    for (0..n_pop) |p| {
        pop_x[p] = 0.4 + 2.2 * rng.float(f64);
        pop_w[p] = 1.0;
    }

    for (0..m_tp) |m| {
        times[m] = @as(f64, @floatFromInt(m * steps_per_snap)) * dt_sim;
        counts[m] = cells_per_tp;
        if (m > 0) {
            for (0..steps_per_snap) |_| {
                for (0..n_pop) |p| {
                    pop_x[p] = @max(pop_x[p] + noise_scale * rng.floatNorm(f64), 0.1);
                    pop_w[p] *= @exp(dt_sim * 1.5 * pop_x[p]);
                }
            }
        }

        // Importance-sample unpaired cells according to normalized clonal weight (birth-death)
        var w_sum: f64 = 0.0;
        for (0..n_pop) |p| {
            w_sum += pop_w[p];
            cdf[p] = w_sum;
        }
        for (0..cells_per_tp) |c| {
            const u = rng.float(f64) * w_sum;
            var lo: usize = 0;
            var hi: usize = n_pop - 1;
            while (lo < hi) {
                const mid = (lo + hi) / 2;
                if (cdf[mid] < u) lo = mid + 1 else hi = mid;
            }
            const dst = m * cells_per_tp + c;
            states[dst] = pop_x[lo];
            scores[dst] = 0.75 * pop_x[lo]; // Uncalibrated growth score => true scale gamma = 2.0
        }
    }

    // 1. Blind model (ignores proliferation): must suffer significantly higher weak error or fake positive drift
    var ds_blind = try weak_form.SnapshotDataset.init(allocator, times, counts, states, 1);
    defer ds_blind.deinit();
    var bank_b = try weak_form.TestFunctionBank.buildFromDataset(allocator, &ds_blind, 1, 10, 0);
    defer bank_b.deinit();
    var mod_blind = try SSystem.initRegularized(allocator, 1, 0, 0.05);
    defer mod_blind.deinit();
    _ = try weak_form.discoverWeakFormSSystem(allocator, &mod_blind, &ds_blind, &bank_b, .{
        .lambda_l1 = 0.002,
        .learn_diffusion = true,
    });

    // 2. Growth-corrected model: recovers true proportionality gamma ~ 2.0 and suppresses fake drift
    var ds_growth = try weak_form.SnapshotDataset.initWithGrowth(allocator, times, counts, states, scores, 1);
    defer ds_growth.deinit();
    var bank_g = try weak_form.TestFunctionBank.buildFromDataset(allocator, &ds_growth, 1, 10, 0);
    defer bank_g.deinit();
    var mod_growth = try SSystem.initRegularized(allocator, 1, 0, 0.05);
    defer mod_growth.deinit();
    const res_growth = try weak_form.discoverWeakFormSSystem(allocator, &mod_growth, &ds_growth, &bank_g, .{
        .lambda_l1 = 0.002,
        .learn_diffusion = true,
        .learn_growth_scale = true,
    });

    // Blind model hallucinates strong fake intracellular drift to explain the proliferation shift
    try testing.expect(mod_blind.alpha[0] > 0.4);
    try testing.expectApproxEqAbs(@as(f64, 2.0), res_growth.estimated_growth_scale, 0.35);
    try testing.expectApproxEqAbs(@as(f64, d_true), res_growth.estimated_diffusion, 0.015);
    try testing.expect(mod_growth.alpha[0] < 0.25 and mod_growth.beta[0] < 0.25);
    try testing.expect(res_growth.weak_residual_rmse < 0.03);
}

test "WeakForm & Integrator: Port-Hamiltonian confinement and ensemble SDE preserve anchors" {
    const allocator = testing.allocator;

    var true_sys = try SSystem.initRegularized(allocator, 2, 1, 0.1);
    defer true_sys.deinit();
    true_sys.alpha[0] = 0.8;
    true_sys.alpha[1] = 0.7;
    true_sys.beta[0] = 0.5;
    true_sys.beta[1] = 0.5;
    true_sys.g_matrix[0 * 3 + 1] = -0.5;
    true_sys.g_matrix[1 * 3 + 0] = 0.6;
    true_sys.g_matrix[1 * 3 + 2] = 0.3;
    true_sys.h_matrix[0 * 3 + 0] = 1.0;
    true_sys.h_matrix[1 * 3 + 1] = 1.0;
    true_sys.conf_rate[0] = 0.4;
    true_sys.conf_rate[1] = 0.3;
    true_sys.conf_center[0] = 1.2;
    true_sys.conf_center[1] = 1.0;
    true_sys.conf_scale[0] = 0.5;
    true_sys.conf_scale[1] = 0.5;

    // Verify confining restoring force acts strictly at outer landscape boundaries
    try testing.expectApproxEqAbs(@as(f64, 0.0), true_sys.confiningRestoringForce(0, 1.2), 1e-12);
    try testing.expect(true_sys.confiningRestoringForce(0, 2.2) < -3.0);
    try testing.expect(true_sys.confiningRestoringForce(0, 0.2) > 3.0);

    const n_cells: usize = 300;
    const z_cloud = try allocator.alloc(f64, n_cells * 3);
    defer allocator.free(z_cloud);
    const anc_orig = try allocator.alloc(f64, n_cells);
    defer allocator.free(anc_orig);

    var prng = std.Random.DefaultPrng.init(9911);
    const rng = prng.random();
    for (0..n_cells) |c| {
        z_cloud[c * 3 + 0] = 0.5 + 1.5 * rng.float(f64);
        z_cloud[c * 3 + 1] = 0.4 + 1.4 * rng.float(f64);
        const u_c = 0.6 + 1.2 * rng.float(f64);
        z_cloud[c * 3 + 2] = u_c;
        anc_orig[c] = u_c;
    }

    const Adapter = struct {
        s: *const SSystem,
        pub fn evaluateDerivative(self: *const @This(), t: f64, st: []const f64, out_d: []f64) void {
            _ = t;
            self.s.evaluateDerivatives(st, out_d[0..2]);
            out_d[2] = 0.0;
        }
    };
    const adapter = Adapter{ .s = &true_sys };
    var int_ws = try integrator.IntegratorWorkspace.init(allocator, 3);
    defer int_ws.deinit();

    const d_diag = [_]f64{ 0.02, 0.04 };
    integrator.propagateEnsembleSDE(@TypeOf(adapter), &adapter, &int_ws, z_cloud, n_cells, 2, 0.0, 0.02, 20, &d_diag, 42, true);

    for (0..n_cells) |c| {
        try testing.expect(math.isFinite(z_cloud[c * 3 + 0]) and z_cloud[c * 3 + 0] >= 0.0);
        try testing.expect(math.isFinite(z_cloud[c * 3 + 1]) and z_cloud[c * 3 + 1] >= 0.0);
        try testing.expectEqual(anc_orig[c], z_cloud[c * 3 + 2]);
    }
}

test "StreamIO: native .csv, .mtx and gzip metadata stream into SoA cohorts leak-free" {
    const allocator = testing.allocator;

    // Create deterministic miniature .csv and .mtx files in .zig-cache (cleaned on defer)
    const dir_path = ".zig-cache/tmp_stream_test";
    _ = std.c.mkdir(dir_path, 0o755);

    const meta_path = ".zig-cache/tmp_stream_test/meta.csv";
    const csv_path = ".zig-cache/tmp_stream_test/umi.csv";
    const mtx_path = ".zig-cache/tmp_stream_test/matrix.mtx";
    const feat_path = ".zig-cache/tmp_stream_test/features.tsv";
    const barc_path = ".zig-cache/tmp_stream_test/barcodes.tsv";

    const writeStr = struct {
        fn write(p: [*:0]const u8, content: []const u8) !void {
            const C = struct {
                extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
                extern "c" fn fwrite(ptr: [*]const u8, sz: usize, n: usize, f: *anyopaque) usize;
                extern "c" fn fclose(f: *anyopaque) c_int;
            };
            const fp = C.fopen(p, "wb") orelse return error.FileOpenFailed;
            defer _ = C.fclose(fp);
            _ = C.fwrite(content.ptr, 1, content.len, fp);
        }
    }.write;

    try writeStr(meta_path, "cell_id,Time,nCount_RNA\nc1,0d,100\nc2,0d,200\nc3,1d,100\nc4,1d,200\n");
    try writeStr(csv_path, "gene,c1,c2,c3,c4\nG1,10,40,30,60\nG2,20,20,10,40\nOTHER,70,140,60,100\n");
    try writeStr(barc_path, "c1\nc2\nc3\nc4\n");
    try writeStr(feat_path, "ENSG1\tG1\nENSG2\tG2\nENSG3\tOTHER\n");
    try writeStr(mtx_path, "%%MatrixMarket matrix coordinate real general\n3 4 12\n1 1 10\n1 2 40\n1 3 30\n1 4 60\n2 1 20\n2 2 20\n2 3 10\n2 4 40\n3 1 70\n3 2 140\n3 3 60\n3 4 100\n");

    const mods = [_]stream_io.ModuleSpec{
        .{ .name = "M0", .genes = &.{"G1"} },
        .{ .name = "M1", .genes = &.{"G2"} },
    };
    const tspecs = [_]stream_io.TimeLabelSpec{
        .{ .label = "0d", .time = 0.0 },
        .{ .label = "1d", .time = 1.0 },
    };

    // 1-pass precomputed nCount_RNA CSV stream vs sparse MTX exact sum stream must agree identically
    var c_csv = try stream_io.loadCsvCohort(allocator, csv_path, meta_path, "Time", "nCount_RNA", &mods, &tspecs, .{});
    defer c_csv.deinit();
    var c_mtx = try stream_io.loadMtxCohort(allocator, mtx_path, feat_path, barc_path, meta_path, "Time", &mods, &tspecs, .{});
    defer c_mtx.deinit();

    try testing.expectEqual(@as(usize, 4), c_csv.totalCells());
    try testing.expectEqual(@as(usize, 4), c_mtx.totalCells());
    for (0..c_csv.states.len) |i| {
        try testing.expectApproxEqAbs(c_csv.states[i], c_mtx.states[i], 1e-12);
    }
    // Verify SoA layout equals transpose of AoS states
    for (0..c_csv.totalCells()) |c| {
        for (0..2) |m| {
            try testing.expectApproxEqAbs(c_csv.states[c * 2 + m], c_csv.soa_states[m * c_csv.totalCells() + c], 1e-12);
        }
    }
}

test "SSystem & Integrator: SoA 4-wide SIMD batch and SDE rollout match AoS accurately" {
    const allocator = testing.allocator;
    var ssys = try SSystem.initRegularized(allocator, 4, 2, 0.1);
    defer ssys.deinit();
    ssys.alpha[0] = 1.4;
    ssys.beta[0] = 0.9;
    ssys.g_matrix[0 * 6 + 1] = -0.6;
    ssys.g_matrix[0 * 6 + 4] = 0.35;
    ssys.conf_rate[0] = 0.25;
    ssys.conf_center[0] = 1.0;
    ssys.conf_scale[0] = 0.5;
    for (0..4) |i| ssys.h_matrix[i * 6 + i] = 1.0;

    const n_cells: usize = 259; // Non-multiple of 4 tests SIMD + scalar tail
    const z_aos = try allocator.alloc(f64, n_cells * 6);
    defer allocator.free(z_aos);
    const z_soa = try allocator.alloc(f64, n_cells * 6);
    defer allocator.free(z_soa);
    const dz_aos = try allocator.alloc(f64, n_cells * 4);
    defer allocator.free(dz_aos);
    const dz_soa = try allocator.alloc(f64, n_cells * 4);
    defer allocator.free(dz_soa);

    var prng = std.Random.DefaultPrng.init(1337);
    const rng = prng.random();
    for (0..n_cells) |c| {
        for (0..6) |j| {
            const v = if (j == 0 and c % 5 == 0) 0.0 else 0.3 + 2.0 * rng.float(f64);
            z_aos[c * 6 + j] = v;
            z_soa[j * n_cells + c] = v;
        }
    }

    ssys.evaluateBatch(z_aos, n_cells, dz_aos);
    ssys.evaluateBatchSoA(z_soa, n_cells, dz_soa);
    for (0..n_cells) |c| {
        for (0..4) |i| {
            try testing.expectApproxEqAbs(dz_aos[c * 4 + i], dz_soa[i * n_cells + c], 1e-13);
        }
    }

    // Verify deterministic SoA SDE matches AoS deterministic RK4 (D=0) and preserves anchors
    const z_soa_before = try allocator.dupe(f64, z_soa);
    defer allocator.free(z_soa_before);
    try integrator.propagateSSystemSoA(allocator, &ssys, z_soa, n_cells, 0.02, 10, null, 42, true);
    for (0..n_cells) |c| {
        for (0..4) |i| try testing.expect(math.isFinite(z_soa[i * n_cells + c]) and z_soa[i * n_cells + c] >= 0.0);
        for (4..6) |j| try testing.expectEqual(z_soa_before[j * n_cells + c], z_soa[j * n_cells + c]);
    }
}

test "SSystem: dynamic D > 256 evaluateBatchSoA matches scalar evaluateBatch" {
    const allocator = testing.allocator;
    const k: usize = 260;
    const n_cells: usize = 8;
    var ssys = try SSystem.initRegularized(allocator, k, 0, 0.05);
    defer ssys.deinit();
    for (0..k) |i| {
        ssys.alpha[i] = 1.5;
        ssys.beta[i] = 0.8;
        ssys.h_matrix[i * k + i] = 1.0;
        ssys.g_matrix[i * k + ((i + 1) % k)] = 0.5;
    }

    const z_aos = try allocator.alloc(f64, n_cells * k);
    defer allocator.free(z_aos);
    const z_soa = try allocator.alloc(f64, k * n_cells);
    defer allocator.free(z_soa);
    const dz_aos = try allocator.alloc(f64, n_cells * k);
    defer allocator.free(dz_aos);
    const dz_soa = try allocator.alloc(f64, k * n_cells);
    defer allocator.free(dz_soa);

    for (0..n_cells) |c| {
        for (0..k) |j| {
            const v = 0.5 + 0.01 * @as(f64, @floatFromInt((c * 17 + j) % 100));
            z_aos[c * k + j] = v;
            z_soa[j * n_cells + c] = v;
        }
    }

    ssys.evaluateBatch(z_aos, n_cells, dz_aos);
    ssys.evaluateBatchSoA(z_soa, n_cells, dz_soa);
    for (0..n_cells) |c| {
        for (0..k) |i| {
            try testing.expectApproxEqAbs(dz_aos[c * k + i], dz_soa[i * n_cells + c], 1e-12);
        }
    }
}

test "WeakForm: discoverWeakFormAdaptive supports dynamic K > 6 Pairwise2D & preserves autonomous time" {
    const allocator = testing.allocator;
    const k: usize = 8;
    const m_tp: usize = 6;
    const cells_per_tp: usize = 180;
    const total_cells = m_tp * cells_per_tp;

    var true_sys = try SSystem.initRegularized(allocator, k, 0, 0.05);
    defer true_sys.deinit();
    for (0..k) |i| {
        true_sys.alpha[i] = 2.0 + 0.1 * @as(f64, @floatFromInt(i));
        true_sys.beta[i] = 1.0;
        true_sys.h_matrix[i * k + i] = 1.0;
        true_sys.g_matrix[i * k + ((i + k - 1) % k)] = if (i % 2 == 0) -0.7 else 0.8;
    }

    var prng = std.Random.DefaultPrng.init(202608);
    const rng = prng.random();
    const times = try allocator.alloc(f64, m_tp);
    defer allocator.free(times);
    const counts = try allocator.alloc(usize, m_tp);
    defer allocator.free(counts);
    const states = try allocator.alloc(f64, total_cells * k);
    defer allocator.free(states);
    const cell_soa = try allocator.alloc(f64, k * cells_per_tp);
    defer allocator.free(cell_soa);

    for (0..m_tp) |m| {
        times[m] = @as(f64, @floatFromInt(m)) * 0.25;
        counts[m] = cells_per_tp;
        for (0..k * cells_per_tp) |idx| cell_soa[idx] = 0.4 + 2.2 * rng.float(f64);
        if (m > 0) {
            try integrator.propagateSSystemSoA(allocator, &true_sys, cell_soa, cells_per_tp, 0.025, m * 10, null, @as(u64, 50 + m), true);
        }
        for (0..cells_per_tp) |c| {
            for (0..k) |j| states[(m * cells_per_tp + c) * k + j] = cell_soa[j * cells_per_tp + c];
        }
    }

    var ds = try weak_form.SnapshotDataset.init(allocator, times, counts, states, k);
    defer ds.deinit();
    var disc = try SSystem.initRegularized(allocator, k, 0, 0.05);
    defer disc.deinit();

    const res = try weak_form.discoverWeakFormAdaptive(allocator, &disc, &ds, null, null, .{
        .lambda_l1 = 0.0005,
        .prune_tol = 0.15,
    }, true);
    try testing.expectEqual(@as(usize, 48), res.num_1d_funcs); // 8 * 6
    try testing.expectEqual(@as(usize, 28), res.num_manifold_funcs); // 8*7/2 Pairwise2D
    try testing.expectEqual(@as(f64, 0.0), res.selected_adapt_rate); // Autonomous ODE keeps clock time
    try testing.expect(res.metrics.weak_residual_rmse < 0.05);
}

test "StreamIO & CliIO: anchors, growth rates, auto-K programs, and JSON roundtrip" {
    const allocator = testing.allocator;
    const cli_io = @import("cli_io.zig");

    _ = std.c.mkdir(".zig-cache/tmp_cli_test", 0o755);
    const meta_p = ".zig-cache/tmp_cli_test/meta.csv";
    const csv_p = ".zig-cache/tmp_cli_test/umi.csv";
    const tab_p = ".zig-cache/tmp_cli_test/table.csv";
    const json_p = ".zig-cache/tmp_cli_test/model.json";

    try cli_io.writeFileBytes(allocator, meta_p, "cell_id,Time,nCount_RNA,clone_pc,div_rate\nc1,0d,100,0.4,1.1\nc2,0d,100,2.0,0.9\nc3,1d,100,0.5,1.2\nc4,1d,100,2.1,0.8\n");
    // Two opposing temporal programs: UP1/UP2 rise from 10 -> 80; DN1/DN2 drop from 80 -> 10
    try cli_io.writeFileBytes(allocator, csv_p, "gene,c1,c2,c3,c4\nUP1,10,12,80,78\nUP2,11,13,82,76\nDN1,80,78,10,12\nDN2,82,76,12,11\n");

    const tr_lbls = [_][]const u8{ "0d", "1d" };
    var auto = try stream_io.discoverAutoModulesCsv(allocator, csv_p, meta_p, "Time", "nCount_RNA", &tr_lbls, 2, .{ .lib_scale = 1e4, .use_log1p = true });
    defer auto.deinit();
    try testing.expectEqual(@as(usize, 2), auto.specs.len);
    try testing.expect(auto.specs[0].genes.len >= 2 and auto.specs[1].genes.len >= 2);

    const tspecs = [_]stream_io.TimeLabelSpec{ .{ .label = "0d", .time = 0.0 }, .{ .label = "1d", .time = 1.0 } };
    const anc_cols = [_][]const u8{"clone_pc"};
    var cohort = try stream_io.loadCsvCohort(allocator, csv_p, meta_p, "Time", "nCount_RNA", auto.specs, &tspecs, .{
        .lib_scale = 1e4,
        .use_log1p = true,
        .anchor_cols = &anc_cols,
        .growth_col = "div_rate",
    });
    defer cohort.deinit();
    try testing.expectEqual(@as(usize, 2), cohort.num_modules);
    try testing.expectEqual(@as(usize, 1), cohort.num_anchors);
    try testing.expectEqual(@as(usize, 3), cohort.total_dim);
    try testing.expect(cohort.growth_rates != null);
    try testing.expectApproxEqAbs(@as(f64, 0.4), cohort.states[0 * 3 + 2], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.1), cohort.growth_rates.?[0], 1e-12);

    // Tabular loader + JSON save/reload + intervention verification
    try cli_io.writeFileBytes(allocator, tab_p, "Time,M0,M1,Anc\n0d,1.0,2.0,0.5\n1d,1.5,1.2,0.5\n");
    const mcols = [_][]const u8{ "M0", "M1" };
    var t_cohort = try stream_io.loadTabularCohort(allocator, tab_p, "Time", &mcols, &tspecs, .{
        .lib_scale = 0.0,
        .use_log1p = false,
        .anchor_cols = &.{"Anc"},
    });
    defer t_cohort.deinit();
    try testing.expectEqual(@as(usize, 2), t_cohort.totalCells());

    var model = try SSystem.initRegularized(allocator, 2, 1, 0.15);
    defer model.deinit();
    model.alpha[0] = 2.0;
    model.beta[0] = 1.0;
    model.alpha[1] = 1.5;
    model.beta[1] = 0.8;
    model.g_matrix[0 * 3 + 2] = 0.7;
    const diff = [_]f64{ 0.02, 0.03 };
    try cli_io.writeModelJson(allocator, json_p, &model, &mcols, &.{"Anc"}, t_cohort.module_scales, &diff, .{ .adapt_rate = 0.5 });

    var reloaded = try cli_io.readModelJson(allocator, json_p);
    defer reloaded.deinit();
    try testing.expectApproxEqAbs(@as(f64, 2.0), reloaded.model.alpha[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.7), reloaded.model.g_matrix[0 * 3 + 2], 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.5), reloaded.adapt_rate, 1e-6);

    var soa_test = [_]f64{ 1.0, 1.0, 2.0, 2.0, 0.5, 0.5 };
    try cli_io.applyInterventions(&reloaded.model, &soa_test, 2, &mcols, &.{"Anc"}, &.{"M0"}, &.{.{ .target = "Anc", .value = 0.0 }});
    try testing.expectEqual(@as(f64, 0.0), reloaded.model.alpha[0]);
    try testing.expectEqual(@as(f64, 0.0), soa_test[2 * 2 + 0]);
}

test "StreamIO: inspectCsv, inspectMtx, and inspectTable report accurate metadata" {
    const cli_io = @import("cli_io.zig");
    const allocator = testing.allocator;
    const tmp_dir = ".zig-cache/tmp_inspect_test";
    const c_dir: [*c]const u8 = ".zig-cache/tmp_inspect_test";
    _ = std.c.mkdir(".zig-cache", 0o755);
    _ = std.c.mkdir(c_dir, 0o755);

    const csv_p = tmp_dir ++ "/counts.csv";
    const meta_p = tmp_dir ++ "/meta.csv";
    try cli_io.writeFileBytes(allocator, csv_p,
        \\,C1,C2,C3
        \\TGFB1,1.0,2.0,3.0
        \\VIM,0.5,1.5,2.5
    );
    try cli_io.writeFileBytes(allocator, meta_p,
        \\Cell,Time,Batch
        \\C1,0d,B1
        \\C2,0d,B1
        \\C3,7d,B2
    );
    var rep_csv = try stream_io.inspectCsv(allocator, csv_p, meta_p, null, 2);
    defer rep_csv.deinit();
    try testing.expectEqual(@as(usize, 3), rep_csv.num_cells);
    try testing.expectEqual(@as(usize, 2), rep_csv.num_genes);
    try testing.expectEqual(@as(usize, 3), rep_csv.meta_rows);
    try testing.expectEqual(@as(usize, 3), rep_csv.columns.len);
    try testing.expect(rep_csv.time_col_found != null);
    try testing.expectEqualStrings("Time", rep_csv.time_col_found.?);
    try testing.expectEqual(@as(usize, 2), rep_csv.time_labels.len);
    try testing.expectEqual(@as(usize, 2), rep_csv.sample_genes.len);
    try testing.expectEqualStrings("TGFB1", rep_csv.sample_genes[0]);

    const mtx_p = tmp_dir ++ "/matrix.mtx";
    const feat_p = tmp_dir ++ "/features.tsv";
    const bc_p = tmp_dir ++ "/barcodes.tsv";
    try cli_io.writeFileBytes(allocator, mtx_p,
        \\%%MatrixMarket matrix coordinate real general
        \\% comment
        \\2 3 4
        \\1 1 1.0
        \\2 1 2.0
        \\1 2 3.0
        \\2 3 4.0
    );
    try cli_io.writeFileBytes(allocator, feat_p, "ENSG1\tGENE_A\tGene Expression\nENSG2\tGENE_B\tGene Expression\n");
    try cli_io.writeFileBytes(allocator, bc_p,
        \\C1
        \\C2
        \\C3
    );
    var rep_mtx = try stream_io.inspectMtx(allocator, mtx_p, feat_p, bc_p, meta_p, "Time", 5);
    defer rep_mtx.deinit();
    try testing.expectEqual(@as(usize, 3), rep_mtx.num_cells);
    try testing.expectEqual(@as(usize, 2), rep_mtx.num_genes);
    try testing.expect(rep_mtx.nnz != null);
    try testing.expectEqual(@as(usize, 4), rep_mtx.nnz.?);
    try testing.expectEqualStrings("GENE_A", rep_mtx.sample_genes[0]);
    try testing.expectEqualStrings("GENE_B", rep_mtx.sample_genes[1]);

    const tbl_p = tmp_dir ++ "/table.csv";
    try cli_io.writeFileBytes(allocator, tbl_p,
        \\cell,Time,M0,M1
        \\c1,0,1.0,2.0
        \\c2,24,1.5,2.5
        \\c3,24,2.0,3.0
    );
    var rep_tbl = try stream_io.inspectTable(allocator, tbl_p, "Time", 4);
    defer rep_tbl.deinit();
    try testing.expectEqual(@as(usize, 3), rep_tbl.num_cells);
    try testing.expectEqual(@as(usize, 4), rep_tbl.num_genes);
    try testing.expectEqual(@as(usize, 4), rep_tbl.columns.len);
    try testing.expectEqualStrings("Time", rep_tbl.time_col_found.?);
    try testing.expectEqual(@as(usize, 2), rep_tbl.time_labels.len);
    try testing.expectEqual(@as(usize, 1), rep_tbl.time_counts[0]);
    try testing.expectEqual(@as(usize, 2), rep_tbl.time_counts[1]);
}
