const std = @import("std");
const math = std.math;
const SSystem = @import("s_system.zig").SSystem;

/// Pre-allocated workspace for zero-allocation numerical ODE integration.
pub const IntegratorWorkspace = struct {
    dim: usize,
    k1: []f64,
    k2: []f64,
    k3: []f64,
    k4: []f64,
    k5: []f64,
    k6: []f64,
    k7: []f64,
    stage: []f64,
    err_buf: []f64,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, dim: usize) !IntegratorWorkspace {
        const buf = try allocator.alloc(f64, dim * 9);
        return IntegratorWorkspace{
            .dim = dim,
            .k1 = buf[0 * dim .. 1 * dim],
            .k2 = buf[1 * dim .. 2 * dim],
            .k3 = buf[2 * dim .. 3 * dim],
            .k4 = buf[3 * dim .. 4 * dim],
            .k5 = buf[4 * dim .. 5 * dim],
            .k6 = buf[5 * dim .. 6 * dim],
            .k7 = buf[6 * dim .. 7 * dim],
            .stage = buf[7 * dim .. 8 * dim],
            .err_buf = buf[8 * dim .. 9 * dim],
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *IntegratorWorkspace) void {
        const base_ptr: [*]f64 = self.k1.ptr;
        self.allocator.free(base_ptr[0 .. self.dim * 9]);
    }
};

pub const DP54Config = struct {
    atol: f64 = 1e-7,
    rtol: f64 = 1e-5,
    dt_init: f64 = 0.05,
    dt_min: f64 = 1e-9,
    dt_max: f64 = 1.0,
    max_steps: usize = 100_000,
    enforce_non_negative: bool = false,
};

pub const IntegrationStats = struct {
    steps_accepted: usize,
    steps_rejected: usize,
    final_t: f64,
};

/// Advances state by one classical 4th-order Runge-Kutta step of size `dt`.
/// `Context` must implement:
///   `evaluateDerivative(self: *const Context, t: f64, state: []const f64, out_deriv: []f64) void`
pub fn stepRK4(
    comptime Context: type,
    ctx: *const Context,
    ws: *IntegratorWorkspace,
    t: f64,
    dt: f64,
    state: []f64,
    enforce_non_negative: bool,
) void {
    const dim = ws.dim;
    std.debug.assert(state.len == dim);

    const half_dt = 0.5 * dt;
    const sixth_dt = dt / 6.0;

    // k1 = f(t, y)
    ctx.evaluateDerivative(t, state, ws.k1);

    // k2 = f(t + dt/2, y + (dt/2)*k1)
    for (0..dim) |i| ws.stage[i] = state[i] + half_dt * ws.k1[i];
    ctx.evaluateDerivative(t + half_dt, ws.stage, ws.k2);

    // k3 = f(t + dt/2, y + (dt/2)*k2)
    for (0..dim) |i| ws.stage[i] = state[i] + half_dt * ws.k2[i];
    ctx.evaluateDerivative(t + half_dt, ws.stage, ws.k3);

    // k4 = f(t + dt, y + dt*k3)
    for (0..dim) |i| ws.stage[i] = state[i] + dt * ws.k3[i];
    ctx.evaluateDerivative(t + dt, ws.stage, ws.k4);

    for (0..dim) |i| {
        const next_val = state[i] + sixth_dt * (ws.k1[i] + 2.0 * ws.k2[i] + 2.0 * ws.k3[i] + ws.k4[i]);
        state[i] = if (enforce_non_negative) @max(next_val, 0.0) else next_val;
    }
}

/// Integrates a trajectory across `n_steps` fixed RK4 steps, storing `[n_steps + 1 x dim]` states
/// into `out_trajectory` and timestamps into `out_times` (optional).
pub fn integrateRK4(
    comptime Context: type,
    ctx: *const Context,
    ws: *IntegratorWorkspace,
    initial_state: []const f64,
    t0: f64,
    dt: f64,
    n_steps: usize,
    enforce_non_negative: bool,
    out_times: ?[]f64,
    out_trajectory: []f64,
) void {
    const dim = ws.dim;
    std.debug.assert(initial_state.len == dim);
    std.debug.assert(out_trajectory.len == (n_steps + 1) * dim);
    if (out_times) |times| {
        std.debug.assert(times.len == n_steps + 1);
    }

    @memcpy(out_trajectory[0..dim], initial_state);
    if (out_times) |times| times[0] = t0;

    for (0..n_steps) |step_idx| {
        const cur_src = out_trajectory[step_idx * dim .. (step_idx + 1) * dim];
        const next_dst = out_trajectory[(step_idx + 1) * dim .. (step_idx + 2) * dim];
        @memcpy(next_dst, cur_src);

        const t_cur = t0 + @as(f64, @floatFromInt(step_idx)) * dt;
        stepRK4(Context, ctx, ws, t_cur, dt, next_dst, enforce_non_negative);

        if (out_times) |times| times[step_idx + 1] = t0 + @as(f64, @floatFromInt(step_idx + 1)) * dt;
    }
}

/// Propagates an ensemble of `n_cells` states in-place over `n_steps` of RK4 + optional
/// anisotropic Euler-Maruyama stochastic diffusion on dynamic modules `0..active_dim`.
pub fn propagateEnsembleSDE(
    comptime Context: type,
    ctx: *const Context,
    ws: *IntegratorWorkspace,
    states: []f64,
    n_cells: usize,
    active_dim: usize,
    t0: f64,
    dt: f64,
    n_steps: usize,
    diff_diag: ?[]const f64,
    seed: u64,
    enforce_non_negative: bool,
) void {
    const dim = ws.dim;
    std.debug.assert(states.len == n_cells * dim);
    std.debug.assert(active_dim <= dim);
    if (diff_diag) |dd| std.debug.assert(dd.len >= active_dim);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    for (0..n_cells) |c| {
        const cell_state = states[c * dim .. (c + 1) * dim];
        for (0..n_steps) |step_idx| {
            const t_cur = t0 + @as(f64, @floatFromInt(step_idx)) * dt;
            stepRK4(Context, ctx, ws, t_cur, dt, cell_state, enforce_non_negative);
            if (diff_diag) |dd| {
                for (0..active_dim) |i| {
                    if (dd[i] > 0.0) {
                        const next_v = cell_state[i] + math.sqrt(2.0 * dd[i] * dt) * rng.floatNorm(f64);
                        cell_state[i] = if (enforce_non_negative) @max(next_v, 0.0) else next_v;
                    }
                }
            }
        }
    }
}

fn rk4StageUpdateSoA(
    base_soa: []const f64,
    k_soa: []const f64,
    out_soa: []f64,
    k_mod: usize,
    n_cells: usize,
    step_scale: f64,
    enforce_non_negative: bool,
) void {
    const Vec4 = @Vector(4, f64);
    const zero_v: Vec4 = @splat(0.0);
    const scale_v: Vec4 = @splat(step_scale);
    for (0..k_mod) |i| {
        const off = i * n_cells;
        var c: usize = 0;
        while (c + 4 <= n_cells) : (c += 4) {
            const zv: Vec4 = base_soa[off + c ..][0..4].*;
            const kv: Vec4 = k_soa[off + c ..][0..4].*;
            const nv = zv + scale_v * kv;
            out_soa[off + c ..][0..4].* = if (enforce_non_negative) @max(nv, zero_v) else nv;
        }
        while (c < n_cells) : (c += 1) {
            const nv = base_soa[off + c] + step_scale * k_soa[off + c];
            out_soa[off + c] = if (enforce_non_negative) @max(nv, 0.0) else nv;
        }
    }
}

/// Structure-of-Arrays (SoA) ensemble SDE propagator using `SSystem.evaluateBatchSoA`.
/// `states_soa` is `[total_dim x n_cells]`, propagating dynamic modules `0..num_modules`
/// in 4-wide SIMD vectors while keeping clonal/exogenous anchors `num_modules..total_dim` constant.
pub fn propagateSSystemSoA(
    allocator: std.mem.Allocator,
    ssys: *const SSystem,
    states_soa: []f64,
    n_cells: usize,
    dt: f64,
    n_steps: usize,
    diff_diag: ?[]const f64,
    seed: u64,
    enforce_non_negative: bool,
) !void {
    const k_m = ssys.num_modules;
    const d_m = ssys.total_dim;
    std.debug.assert(states_soa.len == d_m * n_cells);
    if (n_cells == 0 or n_steps == 0) return;

    const z_tmp = try allocator.dupe(f64, states_soa);
    defer allocator.free(z_tmp);
    const k1 = try allocator.alloc(f64, k_m * n_cells);
    defer allocator.free(k1);
    const k2 = try allocator.alloc(f64, k_m * n_cells);
    defer allocator.free(k2);
    const k3 = try allocator.alloc(f64, k_m * n_cells);
    defer allocator.free(k3);
    const k4 = try allocator.alloc(f64, k_m * n_cells);
    defer allocator.free(k4);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const Vec4 = @Vector(4, f64);
    const zero_v: Vec4 = @splat(0.0);
    const sixth_dt_v: Vec4 = @splat(dt / 6.0);
    const two_v: Vec4 = @splat(2.0);

    for (0..n_steps) |_| {
        ssys.evaluateBatchSoA(states_soa, n_cells, k1);
        rk4StageUpdateSoA(states_soa, k1, z_tmp, k_m, n_cells, 0.5 * dt, enforce_non_negative);

        ssys.evaluateBatchSoA(z_tmp, n_cells, k2);
        rk4StageUpdateSoA(states_soa, k2, z_tmp, k_m, n_cells, 0.5 * dt, enforce_non_negative);

        ssys.evaluateBatchSoA(z_tmp, n_cells, k3);
        rk4StageUpdateSoA(states_soa, k3, z_tmp, k_m, n_cells, dt, enforce_non_negative);

        ssys.evaluateBatchSoA(z_tmp, n_cells, k4);
        for (0..k_m) |i| {
            const off = i * n_cells;
            const sigma = if (diff_diag) |dd| (if (dd[i] > 0.0) math.sqrt(2.0 * dd[i] * dt) else 0.0) else 0.0;
            var c: usize = 0;
            while (c + 4 <= n_cells) : (c += 4) {
                const zv: Vec4 = states_soa[off + c ..][0..4].*;
                const d1: Vec4 = k1[off + c ..][0..4].*;
                const d2: Vec4 = k2[off + c ..][0..4].*;
                const d3: Vec4 = k3[off + c ..][0..4].*;
                const d4: Vec4 = k4[off + c ..][0..4].*;
                var nv = zv + sixth_dt_v * (d1 + two_v * d2 + two_v * d3 + d4);
                if (sigma > 0.0) {
                    const noise_v: Vec4 = .{
                        sigma * rng.floatNorm(f64),
                        sigma * rng.floatNorm(f64),
                        sigma * rng.floatNorm(f64),
                        sigma * rng.floatNorm(f64),
                    };
                    nv += noise_v;
                }
                states_soa[off + c ..][0..4].* = if (enforce_non_negative) @max(nv, zero_v) else nv;
            }
            while (c < n_cells) : (c += 1) {
                var nv = states_soa[off + c] + (dt / 6.0) * (k1[off + c] + 2.0 * k2[off + c] + 2.0 * k3[off + c] + k4[off + c]);
                if (sigma > 0.0) nv += sigma * rng.floatNorm(f64);
                states_soa[off + c] = if (enforce_non_negative) @max(nv, 0.0) else nv;
            }
        }
    }
}

/// Adaptive Dormand-Prince 5(4) Runge-Kutta integrator with embedded error control and FSAL.
/// Evolves `state` in-place from `t0` to `t_end` with zero heap allocations.
pub fn integrateDP54(
    comptime Context: type,
    ctx: *const Context,
    ws: *IntegratorWorkspace,
    state: []f64,
    t0: f64,
    t_end: f64,
    config: DP54Config,
) !IntegrationStats {
    const dim = ws.dim;
    std.debug.assert(state.len == dim);
    if (t_end <= t0) return IntegrationStats{ .steps_accepted = 0, .steps_rejected = 0, .final_t = t0 };

    // Dormand-Prince 5(4) Butcher tableau exact coefficients
    const c2: f64 = 1.0 / 5.0;
    const c3: f64 = 3.0 / 10.0;
    const c4: f64 = 4.0 / 5.0;
    const c5: f64 = 8.0 / 9.0;

    const a21: f64 = 1.0 / 5.0;

    const a31: f64 = 3.0 / 40.0;
    const a32: f64 = 9.0 / 40.0;

    const a41: f64 = 44.0 / 45.0;
    const a42: f64 = -56.0 / 15.0;
    const a43: f64 = 32.0 / 9.0;

    const a51: f64 = 19372.0 / 6561.0;
    const a52: f64 = -25360.0 / 2187.0;
    const a53: f64 = 64448.0 / 6561.0;
    const a54: f64 = -212.0 / 729.0;

    const a61: f64 = 9017.0 / 3168.0;
    const a62: f64 = -355.0 / 33.0;
    const a63: f64 = 46732.0 / 5247.0;
    const a64: f64 = 49.0 / 176.0;
    const a65: f64 = -5103.0 / 18656.0;

    const b1: f64 = 35.0 / 384.0;
    const b3: f64 = 500.0 / 1113.0;
    const b4: f64 = 125.0 / 192.0;
    const b5: f64 = -2187.0 / 6784.0;
    const b6: f64 = 11.0 / 84.0;

    // Embedded 5th - 4th order error weights e_i = b5_i - b4_i
    const e1: f64 = 71.0 / 57600.0;
    const e3: f64 = -71.0 / 16695.0;
    const e4: f64 = 71.0 / 1920.0;
    const e5: f64 = -17253.0 / 339200.0;
    const e6: f64 = 22.0 / 525.0;
    const e7: f64 = -1.0 / 40.0;

    var t = t0;
    var dt = @min(config.dt_init, t_end - t0);
    var accepted: usize = 0;
    var rejected: usize = 0;

    ctx.evaluateDerivative(t, state, ws.k1);

    var total_iters: usize = 0;
    while (t < t_end and total_iters < config.max_steps) : (total_iters += 1) {
        if (t + dt > t_end) dt = t_end - t;
        if (dt < config.dt_min) return error.StepSizeUnderflow;

        // Stage 2
        for (0..dim) |i| ws.stage[i] = state[i] + dt * (a21 * ws.k1[i]);
        ctx.evaluateDerivative(t + c2 * dt, ws.stage, ws.k2);

        // Stage 3
        for (0..dim) |i| ws.stage[i] = state[i] + dt * (a31 * ws.k1[i] + a32 * ws.k2[i]);
        ctx.evaluateDerivative(t + c3 * dt, ws.stage, ws.k3);

        // Stage 4
        for (0..dim) |i| ws.stage[i] = state[i] + dt * (a41 * ws.k1[i] + a42 * ws.k2[i] + a43 * ws.k3[i]);
        ctx.evaluateDerivative(t + c4 * dt, ws.stage, ws.k4);

        // Stage 5
        for (0..dim) |i| ws.stage[i] = state[i] + dt * (a51 * ws.k1[i] + a52 * ws.k2[i] + a53 * ws.k3[i] + a54 * ws.k4[i]);
        ctx.evaluateDerivative(t + c5 * dt, ws.stage, ws.k5);

        // Stage 6
        for (0..dim) |i| ws.stage[i] = state[i] + dt * (a61 * ws.k1[i] + a62 * ws.k2[i] + a63 * ws.k3[i] + a64 * ws.k4[i] + a65 * ws.k5[i]);
        ctx.evaluateDerivative(t + dt, ws.stage, ws.k6);

        // Candidate 5th-order state stored in ws.stage
        for (0..dim) |i| {
            const next_val = state[i] + dt * (b1 * ws.k1[i] + b3 * ws.k3[i] + b4 * ws.k4[i] + b5 * ws.k5[i] + b6 * ws.k6[i]);
            ws.stage[i] = if (config.enforce_non_negative) @max(next_val, 0.0) else next_val;
        }

        // Stage 7 (FSAL: f(t + dt, y_next))
        ctx.evaluateDerivative(t + dt, ws.stage, ws.k7);

        // Normalized RMS error norm
        var err_sq_sum: f64 = 0.0;
        for (0..dim) |i| {
            const err_i = dt * (e1 * ws.k1[i] + e3 * ws.k3[i] + e4 * ws.k4[i] + e5 * ws.k5[i] + e6 * ws.k6[i] + e7 * ws.k7[i]);
            const scale = config.atol + config.rtol * @max(@abs(state[i]), @abs(ws.stage[i]));
            const ratio = err_i / scale;
            err_sq_sum += ratio * ratio;
        }
        const err_norm = math.sqrt(err_sq_sum / @as(f64, @floatFromInt(dim)));

        if (!math.isFinite(err_norm)) {
            rejected += 1;
            dt *= 0.25;
            continue;
        }

        if (err_norm <= 1.0) {
            // Accept step and reuse FSAL derivative k7 -> k1
            @memcpy(state, ws.stage);
            @memcpy(ws.k1, ws.k7);
            t += dt;
            accepted += 1;

            const factor = if (err_norm == 0.0)
                5.0
            else
                math.clamp(0.9 * math.pow(f64, err_norm, -0.2), 0.2, 5.0);
            dt = @min(config.dt_max, dt * factor);
        } else {
            // Reject step and shrink dt
            rejected += 1;
            const factor = math.clamp(0.9 * math.pow(f64, err_norm, -0.25), 0.1, 0.5);
            dt *= factor;
        }
    }

    if (t < t_end - 1e-12) return error.MaxStepsExceeded;

    return IntegrationStats{
        .steps_accepted = accepted,
        .steps_rejected = rejected,
        .final_t = t,
    };
}
