const std = @import("std");
const math = std.math;
const SSystem = @import("s_system.zig").SSystem;

const Vec4 = @Vector(4, f64);

/// Regularization penalty types for SR3
pub const RegularizerType = enum {
    L0, // Hard thresholding (exact cardinality sparsity)
    L1, // Soft thresholding (LASSO-style convex penalty)
};

pub const FitResult = struct {
    iterations: usize,
    max_delta: f64,
    converged: bool,
};

/// Pre-allocated workspace for zero-allocation SR3 optimization iterations.
pub const SR3Workspace = struct {
    num_features: usize,
    num_targets: usize,
    g_mat: []f64, // [K x K]
    l_mat: []f64, // [K x K]
    rhs: []f64, // [K]
    y_vec: []f64, // [K]
    w_col: []f64, // [K]
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, num_features: usize, num_targets: usize) !SR3Workspace {
        const kk = num_features * num_features;
        const g_mat = try allocator.alloc(f64, kk);
        errdefer allocator.free(g_mat);
        const l_mat = try allocator.alloc(f64, kk);
        errdefer allocator.free(l_mat);
        const rhs = try allocator.alloc(f64, num_features);
        errdefer allocator.free(rhs);
        const y_vec = try allocator.alloc(f64, num_features);
        errdefer allocator.free(y_vec);
        const w_col = try allocator.alloc(f64, num_features);
        errdefer allocator.free(w_col);

        return SR3Workspace{
            .num_features = num_features,
            .num_targets = num_targets,
            .g_mat = g_mat,
            .l_mat = l_mat,
            .rhs = rhs,
            .y_vec = y_vec,
            .w_col = w_col,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *SR3Workspace) void {
        self.allocator.free(self.g_mat);
        self.allocator.free(self.l_mat);
        self.allocator.free(self.rhs);
        self.allocator.free(self.y_vec);
        self.allocator.free(self.w_col);
    }
};

/// Sparse Relaxed Regularized Regression (SR3) Optimizer (Zheng et al. 2018).
/// Decouples smooth least-squares fitting from non-smooth sparsity penalties:
///   min_{Xi, W} 0.5 * || Y - Theta * W ||_F^2 + 0.5 * kappa * || W - Xi ||_F^2 + lambda * R(Xi)
pub const SR3Optimizer = struct {
    num_samples: usize, // M samples
    num_features: usize, // K candidate features
    num_targets: usize, // N target outputs

    kappa: f64, // Relaxation parameter
    lambda: f64, // Sparsity penalty hyperparameter
    regularizer: RegularizerType,

    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        num_samples: usize,
        num_features: usize,
        num_targets: usize,
        kappa: f64,
        lambda: f64,
        regularizer: RegularizerType,
    ) SR3Optimizer {
        return SR3Optimizer{
            .num_samples = num_samples,
            .num_features = num_features,
            .num_targets = num_targets,
            .kappa = kappa,
            .lambda = lambda,
            .regularizer = regularizer,
            .allocator = allocator,
        };
    }

    /// Evaluates elementwise proximal operator for Xi update given W.
    pub fn proximalThreshold(self: *const SR3Optimizer, w_val: f64) f64 {
        const threshold = self.lambda / self.kappa;

        switch (self.regularizer) {
            .L1 => {
                const abs_w = @abs(w_val);
                if (abs_w <= threshold) {
                    return 0.0;
                } else {
                    return math.sign(w_val) * (abs_w - threshold);
                }
            },
            .L0 => {
                const hard_thresh = math.sqrt(2.0 * threshold);
                if (@abs(w_val) >= hard_thresh) {
                    return w_val;
                } else {
                    return 0.0;
                }
            },
        }
    }

    /// Zero-allocation Cholesky factorization: A = L * L^T for SPD [n x n] matrix A.
    pub fn choleskyFactorize(n: usize, a_mat: []const f64, out_l: []f64) !void {
        std.debug.assert(a_mat.len == n * n);
        std.debug.assert(out_l.len == n * n);
        @memset(out_l, 0.0);

        for (0..n) |i| {
            for (0..i + 1) |j| {
                var sum: f64 = 0.0;
                for (0..j) |k| {
                    sum += out_l[i * n + k] * out_l[j * n + k];
                }

                if (i == j) {
                    const diag_val = a_mat[i * n + i] - sum;
                    if (diag_val <= 0.0) {
                        return error.MatrixNotPositiveDefinite;
                    }
                    out_l[i * n + j] = math.sqrt(diag_val);
                } else {
                    out_l[i * n + j] = (a_mat[i * n + j] - sum) / out_l[j * n + j];
                }
            }
        }
    }

    /// Zero-allocation forward + back substitution using precomputed Cholesky factor L.
    pub fn choleskySolveFactored(
        n: usize,
        l_mat: []const f64,
        b_vec: []const f64,
        y_scratch: []f64,
        out_x: []f64,
    ) void {
        std.debug.assert(l_mat.len == n * n);
        std.debug.assert(b_vec.len == n);
        std.debug.assert(y_scratch.len == n);
        std.debug.assert(out_x.len == n);

        // Forward substitution: L * y = b
        for (0..n) |i| {
            var sum: f64 = 0.0;
            for (0..i) |j| {
                sum += l_mat[i * n + j] * y_scratch[j];
            }
            y_scratch[i] = (b_vec[i] - sum) / l_mat[i * n + i];
        }

        // Back substitution: L^T * x = y
        var idx = n;
        while (idx > 0) {
            idx -= 1;
            const i = idx;
            var sum: f64 = 0.0;
            for (i + 1..n) |j| {
                sum += l_mat[j * n + i] * out_x[j];
            }
            out_x[i] = (y_scratch[i] - sum) / l_mat[i * n + i];
        }
    }

    /// Convenience Cholesky linear solve A * x = b (allocates temporaries).
    pub fn choleskySolve(allocator: std.mem.Allocator, n: usize, a_mat: []const f64, b_vec: []const f64, out_x: []f64) !void {
        const l_mat = try allocator.alloc(f64, n * n);
        defer allocator.free(l_mat);
        const y_vec = try allocator.alloc(f64, n);
        defer allocator.free(y_vec);

        try choleskyFactorize(n, a_mat, l_mat);
        choleskySolveFactored(n, l_mat, b_vec, y_vec, out_x);
    }

    /// Computes normal equations Gram matrix (Theta^T * Theta) [K x K] and correlation (Theta^T * Y) [K x N]
    /// from row-major matrices `theta [M x K]` and `y_dot [M x N]` using SIMD vector accumulation.
    pub fn computeNormalEquations(
        num_samples: usize,
        num_features: usize,
        num_targets: usize,
        theta: []const f64,
        y_dot: []const f64,
        out_theta_t_theta: []f64,
        out_theta_t_y: []f64,
    ) void {
        std.debug.assert(theta.len == num_samples * num_features);
        std.debug.assert(y_dot.len == num_samples * num_targets);
        std.debug.assert(out_theta_t_theta.len == num_features * num_features);
        std.debug.assert(out_theta_t_y.len == num_features * num_targets);

        @memset(out_theta_t_theta, 0.0);
        @memset(out_theta_t_y, 0.0);

        for (0..num_samples) |m| {
            const theta_row = theta[m * num_features .. (m + 1) * num_features];
            const y_row = y_dot[m * num_targets .. (m + 1) * num_targets];

            for (0..num_features) |a| {
                const ta = theta_row[a];
                const tta_row = out_theta_t_theta[a * num_features .. (a + 1) * num_features];

                // Accumulate upper triangle of symmetric Theta^T * Theta
                var b: usize = a;
                const va: Vec4 = @splat(ta);
                while (b + 4 <= num_features) : (b += 4) {
                    const tb: Vec4 = theta_row[b..][0..4].*;
                    const cur: Vec4 = tta_row[b..][0..4].*;
                    tta_row[b..][0..4].* = cur + va * tb;
                }
                while (b < num_features) : (b += 1) {
                    tta_row[b] += ta * theta_row[b];
                }

                // Accumulate Theta^T * Y
                const tty_row = out_theta_t_y[a * num_targets .. (a + 1) * num_targets];
                var c: usize = 0;
                while (c + 4 <= num_targets) : (c += 4) {
                    const yc: Vec4 = y_row[c..][0..4].*;
                    const cur: Vec4 = tty_row[c..][0..4].*;
                    tty_row[c..][0..4].* = cur + va * yc;
                }
                while (c < num_targets) : (c += 1) {
                    tty_row[c] += ta * y_row[c];
                }
            }
        }

        // Mirror upper triangle to lower triangle
        for (0..num_features) |a| {
            for (0..a) |b| {
                out_theta_t_theta[a * num_features + b] = out_theta_t_theta[b * num_features + a];
            }
        }
    }

    /// Runs full SR3 optimization from precomputed Gram matrices with **zero inner-loop allocations**,
    /// factorizing `G = Theta^T * Theta + kappa * I` exactly once for all iterations.
    pub fn fitWithWorkspace(
        self: *const SR3Optimizer,
        ws: *SR3Workspace,
        theta_t_theta: []const f64,
        theta_t_y: []const f64,
        w_mat: []f64,
        xi_mat: []f64,
        unpenalized_features: ?[]const bool,
        max_iter: usize,
        tol: f64,
    ) !FitResult {
        const k_dim = self.num_features;
        const n_dim = self.num_targets;
        std.debug.assert(ws.num_features >= k_dim and ws.num_targets >= n_dim);
        std.debug.assert(theta_t_theta.len == k_dim * k_dim);
        std.debug.assert(theta_t_y.len == k_dim * n_dim);
        std.debug.assert(w_mat.len == k_dim * n_dim);
        std.debug.assert(xi_mat.len == k_dim * n_dim);
        if (unpenalized_features) |mask| {
            std.debug.assert(mask.len == k_dim);
        }

        const g_sub = ws.g_mat[0 .. k_dim * k_dim];
        const l_sub = ws.l_mat[0 .. k_dim * k_dim];
        const rhs_sub = ws.rhs[0..k_dim];
        const y_sub = ws.y_vec[0..k_dim];
        const w_sub = ws.w_col[0..k_dim];

        // Factorize G = Theta^T * Theta + kappa * I ONCE
        @memcpy(g_sub, theta_t_theta);
        for (0..k_dim) |i| {
            g_sub[i * k_dim + i] += self.kappa;
        }
        try choleskyFactorize(k_dim, g_sub, l_sub);

        @memset(w_mat, 0.0);
        @memset(xi_mat, 0.0);

        var last_delta: f64 = 0.0;
        for (0..max_iter) |iter| {
            var max_delta: f64 = 0.0;

            for (0..n_dim) |col| {
                for (0..k_dim) |row| {
                    rhs_sub[row] = theta_t_y[row * n_dim + col] + self.kappa * xi_mat[row * n_dim + col];
                }

                choleskySolveFactored(k_dim, l_sub, rhs_sub, y_sub, w_sub);

                for (0..k_dim) |row| {
                    const target_idx = row * n_dim + col;
                    const new_w = w_sub[row];
                    w_mat[target_idx] = new_w;

                    const is_unpenalized = if (unpenalized_features) |mask| mask[row] else false;
                    const new_xi = if (is_unpenalized) new_w else self.proximalThreshold(new_w);

                    const diff = @abs(new_xi - xi_mat[target_idx]);
                    if (diff > max_delta) max_delta = diff;
                    xi_mat[target_idx] = new_xi;
                }
            }

            last_delta = max_delta;
            if (max_delta < tol) {
                return FitResult{ .iterations = iter + 1, .max_delta = max_delta, .converged = true };
            }
        }

        return FitResult{ .iterations = max_iter, .max_delta = last_delta, .converged = false };
    }

    /// Backwards-compatible single-step helper (creates a local workspace).
    pub fn step(
        self: *const SR3Optimizer,
        theta_t_theta: []const f64,
        theta_t_y: []const f64,
        w_mat: []f64,
        xi_mat: []f64,
    ) !f64 {
        var ws = try SR3Workspace.init(self.allocator, self.num_features, self.num_targets);
        defer ws.deinit();

        const k_dim = self.num_features;
        const n_dim = self.num_targets;
        @memcpy(ws.g_mat, theta_t_theta);
        for (0..k_dim) |i| ws.g_mat[i * k_dim + i] += self.kappa;
        try choleskyFactorize(k_dim, ws.g_mat, ws.l_mat);

        var max_delta: f64 = 0.0;
        for (0..n_dim) |col| {
            for (0..k_dim) |row| {
                ws.rhs[row] = theta_t_y[row * n_dim + col] + self.kappa * xi_mat[row * n_dim + col];
            }
            choleskySolveFactored(k_dim, ws.l_mat, ws.rhs, ws.y_vec, ws.w_col);
            for (0..k_dim) |row| {
                const idx = row * n_dim + col;
                w_mat[idx] = ws.w_col[row];
                const new_xi = self.proximalThreshold(ws.w_col[row]);
                const diff = @abs(new_xi - xi_mat[idx]);
                if (diff > max_delta) max_delta = diff;
                xi_mat[idx] = new_xi;
            }
        }
        return max_delta;
    }
};

/// Estimates time derivatives dZ/dt from trajectory snapshots `(times, z_traj [M x D])`
/// using 2nd-order accurate finite differences (3-point endpoint stencils + central differences).
pub fn estimateTrajectoryDerivatives(
    times: []const f64,
    z_traj: []const f64,
    num_samples: usize,
    total_dim: usize,
    out_dzdt: []f64,
) !void {
    if (num_samples < 3) return error.InsufficientSamples;
    std.debug.assert(times.len == num_samples);
    std.debug.assert(z_traj.len == num_samples * total_dim);
    std.debug.assert(out_dzdt.len == num_samples * total_dim);

    // Forward 3-point stencil at m = 0 (supports non-uniform time steps)
    {
        const dt0 = times[1] - times[0];
        const dt1 = times[2] - times[1];
        const denom = dt0 * dt1 * (dt0 + dt1);
        const c0 = -(2.0 * dt0 + dt1) * dt1 / denom;
        const c1 = (dt0 + dt1) * (dt0 + dt1) / denom;
        const c2 = -(dt0 * dt0) / denom;

        for (0..total_dim) |j| {
            out_dzdt[j] = c0 * z_traj[j] + c1 * z_traj[total_dim + j] + c2 * z_traj[2 * total_dim + j];
        }
    }

    // Interior 2nd-order central differences
    for (1..num_samples - 1) |m| {
        const dt_back = times[m] - times[m - 1];
        const dt_fwd = times[m + 1] - times[m];
        const inv_sum = 1.0 / (dt_back + dt_fwd);
        const w_fwd = dt_back / dt_fwd;
        const w_back = dt_fwd / dt_back;

        for (0..total_dim) |j| {
            const zm_prev = z_traj[(m - 1) * total_dim + j];
            const zm = z_traj[m * total_dim + j];
            const zm_next = z_traj[(m + 1) * total_dim + j];
            out_dzdt[m * total_dim + j] = inv_sum * (w_fwd * (zm_next - zm) + w_back * (zm - zm_prev));
        }
    }

    // Backward 3-point stencil at m = M - 1
    {
        const last = num_samples - 1;
        const dt0 = times[last - 1] - times[last - 2];
        const dt1 = times[last] - times[last - 1];
        const denom = dt0 * dt1 * (dt0 + dt1);
        const c_prev2 = (dt1 * dt1) / denom;
        const c_prev1 = -((dt0 + dt1) * (dt0 + dt1)) / denom;
        const c_last = (dt0 + 2.0 * dt1) * dt0 / denom;

        for (0..total_dim) |j| {
            out_dzdt[last * total_dim + j] =
                c_prev2 * z_traj[(last - 2) * total_dim + j] +
                c_prev1 * z_traj[(last - 1) * total_dim + j] +
                c_last * z_traj[last * total_dim + j];
        }
    }
}

pub const DiscoveryConfig = struct {
    kappa: f64 = 1.0,
    lambda: f64 = 0.05,
    lambda_l2: f64 = 1e-4, // Elastic-Net Tikhonov ridge preventing diagonal collinearity
    regularizer: RegularizerType = .L1,
    max_sr3_iter: usize = 200,
    sr3_tol: f64 = 1e-8,
    beta_min: f64 = 0.05,
    beta_max: f64 = 15.0,
    beta_grid_steps: usize = 40,
    refine_iters: usize = 20,
    flux_floor: f64 = 1e-6,
    max_self_order: f64 = 0.65, // Strictly < 1.0 under first-order clearance h_ii=1 to prevent superlinear self-blowup
};

pub const DiscoveryMetrics = struct {
    derivative_rmse: f64,
    valid_flux_samples: usize,
};

/// Discovers sparse S-system parameters `(alpha_i, beta_i, g_{ij})` for first-order clearance modules:
///   dx_i/dt = alpha_i * prod_{j=1}^D z_{j,eff}^{g_{ij}} - beta_i * x_{i,eff}
///
/// Exploits exact flux log-linearization:
///   ln(dx_i/dt + beta_i * x_{i,eff}) = ln(alpha_i) + sum_j g_{ij} * ln(z_{j,eff})
/// using SR3 on the log-state dictionary while selecting `beta_i` by golden-section refinement
/// on actual non-linear time-domain velocity RMSE.
pub fn discoverSSystemFirstOrderClearance(
    allocator: std.mem.Allocator,
    model: *SSystem,
    z_traj: []const f64, // [M x D]
    dzdt_traj: []const f64, // [M x D] (or at least first K cols)
    num_samples: usize,
    dzdt_stride: usize,
    cfg: DiscoveryConfig,
) !DiscoveryMetrics {
    const k_mod = model.num_modules;
    const d_dim = model.total_dim;
    const k_feat = 1 + d_dim; // [1 (intercept ln alpha_i), ln z_0, ..., ln z_{D-1}]

    std.debug.assert(z_traj.len == num_samples * d_dim);
    std.debug.assert(dzdt_traj.len == num_samples * dzdt_stride);
    std.debug.assert(dzdt_stride >= k_mod);

    // Precompute shifted log-state matrix ln_z [M x D] once
    const ln_z = try allocator.alloc(f64, num_samples * d_dim);
    defer allocator.free(ln_z);
    for (0..num_samples) |m| {
        for (0..d_dim) |j| {
            const z_raw = z_traj[m * d_dim + j];
            const z_eff = if (model.reg_floor > 0.0)
                @max(z_raw, 0.0) + model.reg_floor
            else
                math.clamp(z_raw, 1e-12, 1e12);
            ln_z[m * d_dim + j] = @log(z_eff);
        }
    }

    // Reusable working buffers across all modules and candidate betas
    const theta_buf = try allocator.alloc(f64, num_samples * k_feat);
    defer allocator.free(theta_buf);
    const y_buf = try allocator.alloc(f64, num_samples);
    defer allocator.free(y_buf);
    const ttt = try allocator.alloc(f64, k_feat * k_feat);
    defer allocator.free(ttt);
    const tty = try allocator.alloc(f64, k_feat);
    defer allocator.free(tty);
    const w_vec = try allocator.alloc(f64, k_feat);
    defer allocator.free(w_vec);
    const xi_vec = try allocator.alloc(f64, k_feat);
    defer allocator.free(xi_vec);
    const unpenalized = try allocator.alloc(bool, k_feat);
    defer allocator.free(unpenalized);
    unpenalized[0] = true; // Keep intercept ln(alpha_i) unpenalized
    @memset(unpenalized[1..], false);

    var sr3_ws = try SR3Workspace.init(allocator, k_feat, 1);
    defer sr3_ws.deinit();

    const EvalHelper = struct {
        fn scoreBeta(
            mod_idx: usize,
            beta_cand: f64,
            m_samples: usize,
            dim_total: usize,
            dz_stride: usize,
            reg_floor: f64,
            z_data: []const f64,
            ln_z_data: []const f64,
            dz_data: []const f64,
            theta: []f64,
            y_target: []f64,
            gram: []f64,
            corr: []f64,
            w_out: []f64,
            xi_out: []f64,
            mask: []const bool,
            ws: *SR3Workspace,
            opt: *const SR3Optimizer,
            alloc: std.mem.Allocator,
            dcfg: DiscoveryConfig,
        ) !struct { mse: f64, raw_mse: f64, alpha: f64, valid_count: usize } {
            var n_valid: usize = 0;
            for (0..m_samples) |m| {
                const x_raw = z_data[m * dim_total + mod_idx];
                const x_eff = if (reg_floor > 0.0)
                    @max(x_raw, 0.0) + reg_floor
                else
                    math.clamp(x_raw, 1e-12, 1e12);
                const flux_pos = dz_data[m * dz_stride + mod_idx] + beta_cand * x_eff;
                if (flux_pos > dcfg.flux_floor) {
                    theta[n_valid * (1 + dim_total) + 0] = 1.0;
                    @memcpy(
                        theta[n_valid * (1 + dim_total) + 1 .. (n_valid + 1) * (1 + dim_total)],
                        ln_z_data[m * dim_total .. (m + 1) * dim_total],
                    );
                    y_target[n_valid] = @log(flux_pos);
                    n_valid += 1;
                }
            }

            // Reject candidate betas where too few samples yield positive production flux
            if (n_valid < @max(k_feat_of(dim_total) + 2, m_samples / 2)) {
                return .{ .mse = math.inf(f64), .raw_mse = math.inf(f64), .alpha = 1.0, .valid_count = n_valid };
            }

            const theta_sub = theta[0 .. n_valid * (1 + dim_total)];
            const y_sub = y_target[0..n_valid];

            SR3Optimizer.computeNormalEquations(
                n_valid,
                1 + dim_total,
                1,
                theta_sub,
                y_sub,
                gram,
                corr,
            );

            // Normalize normal equations by sample count M so kappa, lambda, lambda_l2 are scale-invariant wrt M
            const inv_n = 1.0 / @as(f64, @floatFromInt(n_valid));
            for (gram) |*val| val.* *= inv_n;
            for (corr) |*val| val.* *= inv_n;
            for (1..1 + dim_total) |f_idx| {
                gram[f_idx * (1 + dim_total) + f_idx] += dcfg.lambda_l2;
            }

            const unscaled_opt = SR3Optimizer.init(
                alloc,
                n_valid,
                1 + dim_total,
                1,
                opt.kappa,
                opt.lambda,
                opt.regularizer,
            );

            _ = try unscaled_opt.fitWithWorkspace(
                ws,
                gram,
                corr,
                w_out,
                xi_out,
                mask,
                dcfg.max_sr3_iter,
                dcfg.sr3_tol,
            );

            // Debias active support via unpenalized ridge-stabilized least squares
            // while locking zeroed coefficients strictly to 0.0.
            var active_count: usize = 0;
            const k_all = 1 + dim_total;
            for (0..k_all) |f_idx| {
                if (f_idx == 0 or xi_out[f_idx] != 0.0) active_count += 1;
            }
            if (active_count > 0 and active_count <= k_all) {
                const sub_g = ws.g_mat[0 .. active_count * active_count];
                const sub_l = ws.l_mat[0 .. active_count * active_count];
                const sub_rhs = ws.rhs[0..active_count];
                const sub_y = ws.y_vec[0..active_count];
                const sub_sol = ws.w_col[0..active_count];

                var row_a: usize = 0;
                for (0..k_all) |r_orig| {
                    if (r_orig != 0 and xi_out[r_orig] == 0.0) continue;
                    sub_rhs[row_a] = corr[r_orig];
                    var col_a: usize = 0;
                    for (0..k_all) |c_orig| {
                        if (c_orig != 0 and xi_out[c_orig] == 0.0) continue;
                        const diag_reg: f64 = if (row_a == col_a) 1e-10 else 0.0;
                        sub_g[row_a * active_count + col_a] = gram[r_orig * k_all + c_orig] + diag_reg;
                        col_a += 1;
                    }
                    row_a += 1;
                }

                if (SR3Optimizer.choleskyFactorize(active_count, sub_g, sub_l)) |_| {
                    SR3Optimizer.choleskySolveFactored(active_count, sub_l, sub_rhs, sub_y, sub_sol);
                    var a_idx: usize = 0;
                    for (0..k_all) |f_orig| {
                        if (f_orig == 0 or xi_out[f_orig] != 0.0) {
                            xi_out[f_orig] = sub_sol[a_idx];
                            a_idx += 1;
                        }
                    }
                } else |_| {}
            }

            // Clamp diagonal self-synthesis order <= max_self_order (< 1.0) and refit intercept ln(alpha) if clamped
            const self_idx = 1 + mod_idx;
            if (xi_out[self_idx] > dcfg.max_self_order) {
                xi_out[self_idx] = dcfg.max_self_order;
                var sum_res: f64 = 0.0;
                for (0..n_valid) |m| {
                    var pred_rest: f64 = 0.0;
                    for (0..dim_total) |j| {
                        pred_rest += xi_out[1 + j] * ln_z_data[m * dim_total + j];
                    }
                    sum_res += y_target[m] - pred_rest;
                }
                xi_out[0] = sum_res / @as(f64, @floatFromInt(n_valid));
            }

            // Evaluate actual non-linear time-domain derivative MSE on ALL samples
            const alpha_cand = @exp(xi_out[0]);
            var mse_sum: f64 = 0.0;
            for (0..m_samples) |m| {
                var eta: f64 = 0.0;
                for (0..dim_total) |j| {
                    eta += xi_out[1 + j] * ln_z_data[m * dim_total + j];
                }
                const x_raw = z_data[m * dim_total + mod_idx];
                const x_eff = if (reg_floor > 0.0)
                    @max(x_raw, 0.0) + reg_floor
                else
                    math.clamp(x_raw, 1e-12, 1e12);
                const pred = alpha_cand * @exp(eta) - beta_cand * x_eff;
                const diff = pred - dz_data[m * dz_stride + mod_idx];
                mse_sum += diff * diff;
            }
            const raw_mse = mse_sum / @as(f64, @floatFromInt(m_samples));
            var nnz_g: usize = 0;
            for (0..dim_total) |j| {
                if (xi_out[1 + j] != 0.0) nnz_g += 1;
            }
            // Parsimony-regularized BIC-like score breaks collinear degeneracy between beta and redundant edges
            const score = raw_mse + 1e-4 * @as(f64, @floatFromInt(nnz_g));
            return .{
                .mse = score,
                .raw_mse = raw_mse,
                .alpha = alpha_cand,
                .valid_count = n_valid,
            };
        }

        fn k_feat_of(d: usize) usize {
            return 1 + d;
        }
    };

    const opt = SR3Optimizer.init(allocator, num_samples, k_feat, 1, cfg.kappa, cfg.lambda, cfg.regularizer);

    var total_mse: f64 = 0.0;
    var min_valid: usize = num_samples;

    // Reset H to first-order degradation identity: h_{ii} = 1, h_{ij} = 0
    @memset(model.h_matrix, 0.0);

    for (0..k_mod) |i| {
        model.h_matrix[i * d_dim + i] = 1.0;

        // 1. Coarse logarithmic grid scan over candidate beta_i in [beta_min, beta_max]
        var best_beta: f64 = 1.0;
        var best_mse: f64 = math.inf(f64);
        var best_grid_idx: usize = 0;

        const log_min = @log(cfg.beta_min);
        const log_max = @log(cfg.beta_max);
        const n_grid = @max(cfg.beta_grid_steps, 4);

        for (0..n_grid) |g| {
            const frac = @as(f64, @floatFromInt(g)) / @as(f64, @floatFromInt(n_grid - 1));
            const beta_cand = @exp(log_min + frac * (log_max - log_min));
            const res = try EvalHelper.scoreBeta(
                i,
                beta_cand,
                num_samples,
                d_dim,
                dzdt_stride,
                model.reg_floor,
                z_traj,
                ln_z,
                dzdt_traj,
                theta_buf,
                y_buf,
                ttt,
                tty,
                w_vec,
                xi_vec,
                unpenalized,
                &sr3_ws,
                &opt,
                allocator,
                cfg,
            );
            if (res.mse < best_mse) {
                best_mse = res.mse;
                best_beta = beta_cand;
                best_grid_idx = g;
            }
        }

        // 2. Golden-section refinement around best grid bracket
        const lo_idx = if (best_grid_idx > 0) best_grid_idx - 1 else 0;
        const hi_idx = if (best_grid_idx + 1 < n_grid) best_grid_idx + 1 else n_grid - 1;
        var a_b = @exp(log_min + (@as(f64, @floatFromInt(lo_idx)) / @as(f64, @floatFromInt(n_grid - 1))) * (log_max - log_min));
        var b_b = @exp(log_min + (@as(f64, @floatFromInt(hi_idx)) / @as(f64, @floatFromInt(n_grid - 1))) * (log_max - log_min));

        const inv_phi: f64 = 0.6180339887498949;
        var c_b = b_b - inv_phi * (b_b - a_b);
        var d_b = a_b + inv_phi * (b_b - a_b);

        var fc = (try EvalHelper.scoreBeta(i, c_b, num_samples, d_dim, dzdt_stride, model.reg_floor, z_traj, ln_z, dzdt_traj, theta_buf, y_buf, ttt, tty, w_vec, xi_vec, unpenalized, &sr3_ws, &opt, allocator, cfg)).mse;
        var fd = (try EvalHelper.scoreBeta(i, d_b, num_samples, d_dim, dzdt_stride, model.reg_floor, z_traj, ln_z, dzdt_traj, theta_buf, y_buf, ttt, tty, w_vec, xi_vec, unpenalized, &sr3_ws, &opt, allocator, cfg)).mse;

        for (0..cfg.refine_iters) |_| {
            if (fc < fd) {
                b_b = d_b;
                d_b = c_b;
                fd = fc;
                c_b = b_b - inv_phi * (b_b - a_b);
                fc = (try EvalHelper.scoreBeta(i, c_b, num_samples, d_dim, dzdt_stride, model.reg_floor, z_traj, ln_z, dzdt_traj, theta_buf, y_buf, ttt, tty, w_vec, xi_vec, unpenalized, &sr3_ws, &opt, allocator, cfg)).mse;
            } else {
                a_b = c_b;
                c_b = d_b;
                fc = fd;
                d_b = a_b + inv_phi * (b_b - a_b);
                fd = (try EvalHelper.scoreBeta(i, d_b, num_samples, d_dim, dzdt_stride, model.reg_floor, z_traj, ln_z, dzdt_traj, theta_buf, y_buf, ttt, tty, w_vec, xi_vec, unpenalized, &sr3_ws, &opt, allocator, cfg)).mse;
            }
        }

        const opt_beta = 0.5 * (a_b + b_b);
        const final_res = try EvalHelper.scoreBeta(
            i,
            opt_beta,
            num_samples,
            d_dim,
            dzdt_stride,
            model.reg_floor,
            z_traj,
            ln_z,
            dzdt_traj,
            theta_buf,
            y_buf,
            ttt,
            tty,
            w_vec,
            xi_vec,
            unpenalized,
            &sr3_ws,
            &opt,
            allocator,
            cfg,
        );

        // Fall back to best grid beta if golden-section bracket degraded
        const chosen_beta = if (final_res.mse <= best_mse) opt_beta else best_beta;
        const chosen_res = if (final_res.mse <= best_mse)
            final_res
        else
            try EvalHelper.scoreBeta(i, best_beta, num_samples, d_dim, dzdt_stride, model.reg_floor, z_traj, ln_z, dzdt_traj, theta_buf, y_buf, ttt, tty, w_vec, xi_vec, unpenalized, &sr3_ws, &opt, allocator, cfg);

        if (!math.isFinite(chosen_res.mse)) return error.DiscoveryFailedNoValidFlux;

        model.alpha[i] = chosen_res.alpha;
        model.beta[i] = chosen_beta;
        @memcpy(model.g_matrix[i * d_dim .. (i + 1) * d_dim], xi_vec[1 .. 1 + d_dim]);

        total_mse += chosen_res.raw_mse;
        if (chosen_res.valid_count < min_valid) min_valid = chosen_res.valid_count;
    }

    return DiscoveryMetrics{
        .derivative_rmse = math.sqrt(total_mse / @as(f64, @floatFromInt(k_mod))),
        .valid_flux_samples = min_valid,
    };
}
