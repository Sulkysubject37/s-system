const std = @import("std");
const math = std.math;
const SSystem = @import("s_system.zig").SSystem;
const integrator = @import("integrator.zig");
const sr3_mod = @import("sr3.zig");
const SR3Optimizer = sr3_mod.SR3Optimizer;
const SR3Workspace = sr3_mod.SR3Workspace;

/// Represents a collection of unpaired single-cell snapshot populations sampled at M timestamps.
/// Compatible with both destructive cross-sectional assays (scRNA-seq, CyTOF) and non-destructive
/// longitudinal cell imaging; zero cell-to-cell pairing across timestamps is assumed.
pub const SnapshotDataset = struct {
    num_timepoints: usize,
    total_dim: usize,
    times: []const f64, // Length M, strictly increasing
    cell_counts: []const usize, // Number of cells N_m at each timepoint m
    cell_offsets: []usize, // Cumulative offset into `states` (length M + 1)
    states: []const f64, // Contiguous row-major [total_cells x total_dim]
    growth_rates: ?[]const f64 = null, // Optional per-cell net proliferation rate r(z) = birth - death [total_cells]
    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        times: []const f64,
        cell_counts: []const usize,
        states: []const f64,
        total_dim: usize,
    ) !SnapshotDataset {
        return initWithGrowth(allocator, times, cell_counts, states, null, total_dim);
    }

    pub fn initWithGrowth(
        allocator: std.mem.Allocator,
        times: []const f64,
        cell_counts: []const usize,
        states: []const f64,
        growth_rates: ?[]const f64,
        total_dim: usize,
    ) !SnapshotDataset {
        const m_len = times.len;
        if (m_len < 2) return error.InsufficientTimepoints;
        if (cell_counts.len != m_len) return error.DimensionMismatch;

        for (1..m_len) |m| {
            if (times[m] <= times[m - 1]) return error.NonIncreasingTimestamps;
        }

        const offsets = try allocator.alloc(usize, m_len + 1);
        errdefer allocator.free(offsets);
        offsets[0] = 0;
        for (0..m_len) |m| {
            if (cell_counts[m] == 0) return error.EmptySnapshot;
            offsets[m + 1] = offsets[m] + cell_counts[m];
        }

        if (states.len != offsets[m_len] * total_dim) return error.DimensionMismatch;
        if (growth_rates) |gr| {
            if (gr.len != offsets[m_len]) return error.DimensionMismatch;
        }

        return SnapshotDataset{
            .num_timepoints = m_len,
            .total_dim = total_dim,
            .times = times,
            .cell_counts = cell_counts,
            .cell_offsets = offsets,
            .states = states,
            .growth_rates = growth_rates,
            .allocator = allocator,
            };
    }

    pub fn deinit(self: *SnapshotDataset) void {
        self.allocator.free(self.cell_offsets);
    }

    pub fn totalCells(self: *const SnapshotDataset) usize {
        return self.cell_offsets[self.num_timepoints];
    }
};

/// Smooth analytic test function centered on empirical cell-manifold geometry:
///   - `Coordinate1D`: phi(z) = exp(-(z_d - c)^2 / (2 * sigma^2)) for active dynamic module d < K.
///   - `Pairwise2D`: phi(z) = exp(-0.5 * ((z_a - c_a)^2/s_a^2 + (z_b - c_b)^2/s_b^2)) breaking high-D Gaussian dilution.
///   - `ManifoldD`: phi(z) = exp(-||z - c||^2 / (2 * sigma^2)) over full (K + P)-dim landmarks.
pub const TestFunctionKind = enum {
    Coordinate1D,
    Pairwise2D,
    ManifoldD,
};

pub const TestFunction = struct {
    kind: TestFunctionKind,
    coord_idx: usize,
    aux_coord_idx: usize = 0,
    center: []f64,
    inv_sigma2: f64,
    aux_inv_sigma2: f64 = 1.0,

    pub inline fn touchesModule(self: TestFunction, mod_i: usize) bool {
        return switch (self.kind) {
            .Coordinate1D => self.coord_idx == mod_i,
            .Pairwise2D => self.coord_idx == mod_i or self.aux_coord_idx == mod_i,
            .ManifoldD => true,
        };
    }
};

pub const TestFunctionBank = struct {
    total_dim: usize,
    items: []TestFunction,
    center_storage: []f64,
    allocator: std.mem.Allocator,

    /// Automatically scales 1D, Pairwise2D (when K > 6 avoids 1/D Gaussian dilution), and ManifoldD
    /// test functions to dynamic `(K, D)`, or uses explicit user counts when specified.
    pub fn buildAdaptiveFromDataset(
        allocator: std.mem.Allocator,
        ds: *const SnapshotDataset,
        num_modules: usize,
        n_1d_opt: ?usize,
        n_manifold_opt: ?usize,
    ) !TestFunctionBank {
        const k_mod = @min(num_modules, ds.total_dim);
        const total_cells = ds.totalCells();
        if (k_mod > 6 and n_manifold_opt == null) {
            const actual_1d = n_1d_opt orelse 6;
            // All dynamic-dynamic & dynamic-anchor pairs up to 512 keeps high-D cross-localization sharp & O(K) per row
            var total_pairs: usize = 0;
            for (0..k_mod) |ia| total_pairs += (ds.total_dim - 1 - ia);
            const actual_pw = @min(total_pairs, 512);
            return buildFromDatasetFull(allocator, ds, num_modules, actual_1d, actual_pw, 0);
        }
        const actual_1d = n_1d_opt orelse (if (k_mod <= 8) @as(usize, 8) else @max(@as(usize, 4), @as(usize, 48) / k_mod));
        const actual_man = n_manifold_opt orelse @min(total_cells / 4, @max(@as(usize, 12), 3 * k_mod + ds.total_dim));
        return buildFromDatasetFull(allocator, ds, num_modules, actual_1d, 0, actual_man);
    }

    /// Automatically constructs a manifold-adapted test function bank:
    ///   - `n_1d_per_dim` 1D Gaussians on each dynamically evolving module `0..num_modules`.
    ///   - `n_manifold` D-dimensional RBF landmarks placed via farthest-point sampling on the empirical cloud,
    ///     capturing joint couplings from anchors/history `P` onto dynamic modules `K`.
    pub fn buildFromDataset(
        allocator: std.mem.Allocator,
        ds: *const SnapshotDataset,
        num_modules: usize,
        n_1d_per_dim: usize,
        n_manifold: usize,
    ) !TestFunctionBank {
        return buildFromDatasetFull(allocator, ds, num_modules, n_1d_per_dim, 0, n_manifold);
    }

    fn buildFromDatasetFull(
        allocator: std.mem.Allocator,
        ds: *const SnapshotDataset,
        num_modules: usize,
        n_1d_per_dim: usize,
        n_pairwise: usize,
        n_manifold: usize,
    ) !TestFunctionBank {
        const d_dim = ds.total_dim;
        const k_mod = @min(num_modules, d_dim);
        const total_cells = ds.totalCells();
        var max_pairs: usize = 0;
        for (0..k_mod) |ia| max_pairs += (d_dim - 1 - ia);
        const actual_pairwise = @min(n_pairwise, max_pairs);
        const actual_manifold = @min(n_manifold, total_cells);
        const total_funcs = k_mod * n_1d_per_dim + actual_pairwise + actual_manifold;

        const items = try allocator.alloc(TestFunction, total_funcs);
        errdefer allocator.free(items);

        const storage_len = k_mod * n_1d_per_dim + actual_pairwise * 2 + actual_manifold * d_dim;
        const center_storage = try allocator.alloc(f64, storage_len);
        errdefer allocator.free(center_storage);

        const min_v = try allocator.alloc(f64, d_dim);
        defer allocator.free(min_v);
        const max_v = try allocator.alloc(f64, d_dim);
        defer allocator.free(max_v);
        const mean_v = try allocator.alloc(f64, d_dim);
        defer allocator.free(mean_v);
        const var_v = try allocator.alloc(f64, d_dim);
        defer allocator.free(var_v);

        for (0..d_dim) |j| {
            min_v[j] = ds.states[j];
            max_v[j] = ds.states[j];
            mean_v[j] = 0.0;
            var_v[j] = 0.0;
        }

        const n_f = @as(f64, @floatFromInt(total_cells));
        for (0..total_cells) |c| {
            const row = ds.states[c * d_dim .. (c + 1) * d_dim];
            for (0..d_dim) |j| {
                if (row[j] < min_v[j]) min_v[j] = row[j];
                if (row[j] > max_v[j]) max_v[j] = row[j];
                mean_v[j] += row[j];
            }
        }
        for (0..d_dim) |j| mean_v[j] /= n_f;

        for (0..total_cells) |c| {
            const row = ds.states[c * d_dim .. (c + 1) * d_dim];
            for (0..d_dim) |j| {
                const diff = row[j] - mean_v[j];
                var_v[j] += diff * diff;
            }
        }
        for (0..d_dim) |j| var_v[j] /= n_f;

        var func_idx: usize = 0;
        var stor_offset: usize = 0;

        // 1. Coordinate-isolated 1D Gaussians across dynamically evolving modules 0..k_mod
        for (0..k_mod) |j| {
            const span = @max(max_v[j] - min_v[j], 1e-3);
            const std_j = @max(math.sqrt(var_v[j]), 0.1 * span);
            const sigma = @max(0.90 * span / @as(f64, @floatFromInt(@max(n_1d_per_dim, 1))), 0.65 * std_j);
            const inv_sig2 = 1.0 / (sigma * sigma);

            for (0..n_1d_per_dim) |q| {
                const frac = (@as(f64, @floatFromInt(q)) + 0.5) / @as(f64, @floatFromInt(n_1d_per_dim));
                center_storage[stor_offset] = min_v[j] + (0.05 + 0.90 * frac) * span;
                items[func_idx] = TestFunction{
                    .kind = .Coordinate1D,
                    .coord_idx = j,
                    .center = center_storage[stor_offset .. stor_offset + 1],
                    .inv_sigma2 = inv_sig2,
                    };
                stor_offset += 1;
                func_idx += 1;
            }
        }

        // 2. Sharp 2D pairwise RBFs breaking high-D Gaussian variance dilution across pairs (ia, ib)
        if (actual_pairwise > 0) {
            const PairCand = struct { ia: usize, ib: usize, score: f64 };
            const all_pairs = try allocator.alloc(PairCand, max_pairs);
            defer allocator.free(all_pairs);
            var p_idx: usize = 0;
            for (0..k_mod) |ia| {
                const span_a = @max(max_v[ia] - min_v[ia], 1e-3);
                const std_a = @max(math.sqrt(var_v[ia]), 0.1 * span_a);
                for (ia + 1..d_dim) |ib| {
                    const span_b = @max(max_v[ib] - min_v[ib], 1e-3);
                    const std_b = @max(math.sqrt(var_v[ib]), 0.1 * span_b);
                    var cov: f64 = 0.0;
                    if (actual_pairwise < max_pairs) {
                        for (0..total_cells) |c| {
                            const row = ds.states[c * d_dim .. (c + 1) * d_dim];
                            cov += (row[ia] - mean_v[ia]) * (row[ib] - mean_v[ib]);
                        }
                        cov /= (n_f * std_a * std_b);
                    }
                    all_pairs[p_idx] = .{ .ia = ia, .ib = ib, .score = @abs(cov) };
                    p_idx += 1;
                }
            }
            if (actual_pairwise < max_pairs) {
                std.mem.sort(PairCand, all_pairs, {}, struct {
                    fn lessThan(_: void, lhs: PairCand, rhs: PairCand) bool {
                        return lhs.score > rhs.score;
                    }
                }.lessThan);
            }
            for (0..actual_pairwise) |q| {
                const pr = all_pairs[q];
                const span_a = @max(max_v[pr.ia] - min_v[pr.ia], 1e-3);
                const std_a = @max(math.sqrt(var_v[pr.ia]), 0.1 * span_a);
                const span_b = @max(max_v[pr.ib] - min_v[pr.ib], 1e-3);
                const std_b = @max(math.sqrt(var_v[pr.ib]), 0.1 * span_b);
                center_storage[stor_offset] = mean_v[pr.ia] + 0.55 * std_a;
                center_storage[stor_offset + 1] = mean_v[pr.ib] - 0.55 * std_b;
                const sig_a = 0.85 * std_a;
                const sig_b = 0.85 * std_b;
                items[func_idx] = TestFunction{
                    .kind = .Pairwise2D,
                    .coord_idx = pr.ia,
                    .aux_coord_idx = pr.ib,
                    .center = center_storage[stor_offset .. stor_offset + 2],
                    .inv_sigma2 = 1.0 / (sig_a * sig_a),
                    .aux_inv_sigma2 = 1.0 / (sig_b * sig_b),
                };
                stor_offset += 2;
                func_idx += 1;
            }
        }

        // 3. D-dimensional manifold landmarks via deterministic farthest-point sampling
        if (actual_manifold > 0) {
            const min_dist2 = try allocator.alloc(f64, total_cells);
            defer allocator.free(min_dist2);
            @memset(min_dist2, math.inf(f64));

            var total_var: f64 = 0.0;
            for (0..d_dim) |j| total_var += var_v[j];
            const global_sigma2 = @max(1.60 * total_var, 1e-2);

            var seed_idx: usize = 0;
            for (0..actual_manifold) |_| {
                const chosen_row = ds.states[seed_idx * d_dim .. (seed_idx + 1) * d_dim];
                const dst_center = center_storage[stor_offset .. stor_offset + d_dim];
                @memcpy(dst_center, chosen_row);

                var next_seed: usize = 0;
                var farthest_d2: f64 = -1.0;

                for (0..total_cells) |c| {
                    const row = ds.states[c * d_dim .. (c + 1) * d_dim];
                    var d2: f64 = 0.0;
                    for (0..d_dim) |j| {
                        const df = row[j] - dst_center[j];
                        d2 += df * df;
                    }
                    if (d2 < min_dist2[c]) min_dist2[c] = d2;
                    if (min_dist2[c] > farthest_d2) {
                        farthest_d2 = min_dist2[c];
                        next_seed = c;
                    }
                }

                const adaptive_sig2 = @max(
                    global_sigma2 / @max(math.pow(f64, @as(f64, @floatFromInt(actual_manifold)), 1.0 / @as(f64, @floatFromInt(d_dim))), 1.0),
                    1e-2,
                );
                items[func_idx] = TestFunction{
                    .kind = .ManifoldD,
                    .coord_idx = 0,
                    .center = dst_center,
                    .inv_sigma2 = 1.0 / adaptive_sig2,
                    };

                stor_offset += d_dim;
                func_idx += 1;
                seed_idx = next_seed;
            }
        }

        return TestFunctionBank{
            .total_dim = d_dim,
            .items = items,
            .center_storage = center_storage,
            .allocator = allocator,
            };
    }

    pub fn deinit(self: *TestFunctionBank) void {
        self.allocator.free(self.items);
        self.allocator.free(self.center_storage);
    }
};

pub const WeakSlab = struct {
    i0: usize,
    i1: usize,
    i2: usize,
    w0: f64,
    w1: f64,
    w2: f64,
};

pub const WeakDiscoveryConfig = struct {
    kappa: f64 = 1.0,
    lambda_l1: f64 = 0.0015, // L1 sparsity penalty on kinetic orders G, H during support selection
    lambda_l2: f64 = 1e-4, // Elastic-Net Tikhonov ridge preventing diagonal/power-law blowup
    prune_tol: f64 = 0.25, // Post-selection support pruning threshold for debiased polish
    lm_damping: f64 = 1e-4, // Initial Levenberg-Marquardt damping for joint Gauss-Newton step
    outer_iters: usize = 30,
    polish_iters: usize = 15, // Debiased Gauss-Newton polish on active support
    sr3_iters: usize = 80,
    sr3_tol: f64 = 1e-8,
    max_order: f64 = 2.0,
    max_self_order: f64 = 0.65, // Strictly < 1.0 under first-order clearance h_ii=1 to preserve dissipativity
    max_pos_row_sum: f64 = 0.85, // Sublinear total positive synergy bound sum_{j<K} g_ij^+ < 1 preventing blowup
    diff_reg: f64 = 1e-4, // Scale-normalized Tikhonov ridge preventing diffusion collinearity
    hom_reg: f64 = 0.0, // Optional late-state homeostatic boundary anchor (default 0 preserves unbiased growth/clonal CV)
    learn_diffusion: bool = true,
    learn_confinement: bool = true, // Jointly fit Port-Hamiltonian quartic well restoring force
    learn_h_orders: bool = false,
    learn_growth_scale: bool = true, // If growth_rates provided, jointly fit non-negative scale gamma >= 0
};

pub const WeakDiscoveryMetrics = struct {
    weak_residual_rmse: f64, // Unnormalized weak continuity residual RMSE (scale-comparable across models)
    normalized_rmse: f64,
    estimated_diffusion: f64, // Mean diagonal diffusivity across modules
    diffusion_per_module: [64]f64 = .{0.0} ** 64,
    num_diff_modules: usize = 0,
    estimated_growth_scale: f64,
    iterations: usize,
};

/// Discovers sparse, dropout-regularized S-System parameters directly from unpaired single-cell
/// snapshot distributions via Manifold Weak-Form Fokker-Planck / Continuity equations:
///
///   E_{rho(t_{k+1})}[phi_l] - E_{rho(t_k)}[phi_l]
///     = (dt_k / 2) * ( E_{rho(t_k)}[ grad phi_l . F_S + D_diff * laplacian phi_l ]
///                    + E_{rho(t_{k+1})}[ grad phi_l . F_S + D_diff * laplacian phi_l ] )
///
/// Uses Joint Variable-Projection Gauss-Newton + SR3:
///   Solves simultaneously for rate updates (Delta alpha, Delta beta, Delta D_diff) [unpenalized]
///   and kinetic order parameters (G, [H]) [L1-sparse via SR3], followed by active-set NNLS rate projection.
pub fn discoverWeakFormSSystem(
    allocator: std.mem.Allocator,
    model: *SSystem,
    ds: *const SnapshotDataset,
    bank: *const TestFunctionBank,
    cfg: WeakDiscoveryConfig,
) !WeakDiscoveryMetrics {
    const m_tp = ds.num_timepoints;
    const max_slabs = (m_tp - 1) + (if (m_tp >= 3) m_tp - 2 else @as(usize, 0));
    const slabs = try allocator.alloc(WeakSlab, max_slabs);
    defer allocator.free(slabs);

    var n_slabs: usize = 0;
    // Always include all adjacent 2-point Trapezoidal slabs (critical when intervals vary >2x)
    for (0..m_tp - 1) |s| {
        const dt = ds.times[s + 1] - ds.times[s];
        slabs[n_slabs] = WeakSlab{
            .i0 = s,
            .i1 = s + 1,
            .i2 = s + 1,
            .w0 = 0.5 * dt,
            .w1 = 0.5 * dt,
            .w2 = 0.0,
        };
        n_slabs += 1;
    }
    // Also add locally balanced 4th-order 3-point Simpson slabs (0.5 <= h2/h1 <= 2.0 => wa, wc >= 0)
    if (m_tp >= 3) {
        for (0..m_tp - 2) |s| {
            const h1 = ds.times[s + 1] - ds.times[s];
            const h2 = ds.times[s + 2] - ds.times[s + 1];
            const h_sum = h1 + h2;
            const wa = (h_sum / 6.0) * (2.0 - h2 / h1);
            const wb = (h_sum * h_sum * h_sum) / (6.0 * h1 * h2);
            const wc = (h_sum / 6.0) * (2.0 - h1 / h2);
            if (wa >= 0.0 and wc >= 0.0) {
                slabs[n_slabs] = WeakSlab{
                    .i0 = s,
                    .i1 = s + 1,
                    .i2 = s + 2,
                    .w0 = wa,
                    .w1 = wb,
                    .w2 = wc,
                };
                n_slabs += 1;
            }
        }
    }

    const slab_list = slabs[0..n_slabs];
    const n_funcs = bank.items.len;
    const n_eq = n_slabs * n_funcs;
    const k_mod = model.num_modules;
    const d_dim = model.total_dim;
    const total_cells = ds.totalCells();

    std.debug.assert(ds.total_dim == d_dim);
    std.debug.assert(bank.total_dim == d_dim);

    // Compute empirical Waddington landscape center/scale on the late observed training population
    // so confinement stabilizes forward extrapolation rather than pulling transitioning cells back to t=0.
    const tail_m = m_tp - 1;
    const tail_s = ds.cell_offsets[tail_m];
    const tail_e = ds.cell_offsets[tail_m + 1];
    const tail_n_f = @as(f64, @floatFromInt(ds.cell_counts[tail_m]));
    for (0..k_mod) |i| {
        var mean_i: f64 = 0.0;
        for (tail_s..tail_e) |c| mean_i += ds.states[c * d_dim + i];
        mean_i /= tail_n_f;
        var var_i: f64 = 0.0;
        for (tail_s..tail_e) |c| {
            const d_c = ds.states[c * d_dim + i] - mean_i;
            var_i += d_c * d_c;
        }
        var_i /= tail_n_f;
        model.conf_center[i] = mean_i;
        model.conf_scale[i] = @max(math.sqrt(var_i), 0.35);
        model.conf_rate[i] = 0.0;
    }

    // 1. Precompute shifted log states ln(z_{j,c,eff}) in Structure-of-Arrays [d_dim x total_cells]
    const ln_z_soa = try allocator.alloc(f64, d_dim * total_cells);
    defer allocator.free(ln_z_soa);
    for (0..total_cells) |c| {
        const row = ds.states[c * d_dim .. (c + 1) * d_dim];
        for (0..d_dim) |j| {
            const z_eff = if (model.reg_floor > 0.0)
                @max(row[j], 0.0) + model.reg_floor
            else
                math.clamp(row[j], 1e-12, 1e12);
            ln_z_soa[j * total_cells + c] = @log(z_eff);
        }
    }

    // Separate 1D vs Pairwise2D vs Manifold counts for sparse-derivative SoA storage
    var n_1d_funcs: usize = 0;
    var n_pw_funcs: usize = 0;
    for (bank.items) |tf| {
        switch (tf.kind) {
            .Coordinate1D => n_1d_funcs += 1,
            .Pairwise2D => n_pw_funcs += 1,
            .ManifoldD => {},
        }
    }
    const n_man_funcs = n_funcs - n_1d_funcs - n_pw_funcs;

    // 2. Precompute analytic test function values, SoA derivatives, and per-axis diagonal Hessians
    const phi_vals = try allocator.alloc(f64, total_cells * n_funcs);
    defer allocator.free(phi_vals);
    const dphi_1d_soa = try allocator.alloc(f64, n_1d_funcs * total_cells);
    defer allocator.free(dphi_1d_soa);
    const dphi_pw_soa = try allocator.alloc(f64, n_pw_funcs * 2 * total_cells);
    defer allocator.free(dphi_pw_soa);
    const dphi_man_soa = try allocator.alloc(f64, n_man_funcs * k_mod * total_cells);
    defer allocator.free(dphi_man_soa);
    const hess_diag_means = try allocator.alloc(f64, m_tp * n_funcs * k_mod);
    defer allocator.free(hess_diag_means);
    const conf_means = try allocator.alloc(f64, m_tp * n_funcs * k_mod);
    defer allocator.free(conf_means);
    const phi_means = try allocator.alloc(f64, m_tp * n_funcs);
    defer allocator.free(phi_means);
    const phi_vars = try allocator.alloc(f64, m_tp * n_funcs);
    defer allocator.free(phi_vars);
    const growth_cov_means = try allocator.alloc(f64, m_tp * n_funcs);
    defer allocator.free(growth_cov_means);

    @memset(hess_diag_means, 0.0);
    @memset(conf_means, 0.0);
    @memset(phi_means, 0.0);
    @memset(phi_vars, 0.0);
    @memset(growth_cov_means, 0.0);

    const cell_psi = try allocator.alloc(f64, k_mod);
    defer allocator.free(cell_psi);

    for (0..m_tp) |m| {
        const start_c = ds.cell_offsets[m];
        const end_c = ds.cell_offsets[m + 1];
        const inv_nm = 1.0 / @as(f64, @floatFromInt(ds.cell_counts[m]));

        for (start_c..end_c) |c| {
            const z_row = ds.states[c * d_dim .. (c + 1) * d_dim];
            for (0..k_mod) |i| {
                const u_i = math.clamp((z_row[i] - model.conf_center[i]) / model.conf_scale[i], -10.0, 10.0);
                cell_psi[i] = u_i * u_i * u_i;
            }
            for (0..n_funcs) |l| {
                const tf = bank.items[l];
                const hess_base = (m * n_funcs + l) * k_mod;

                switch (tf.kind) {
                    .Coordinate1D => {
                        const idx = tf.coord_idx;
                        const diff = z_row[idx] - tf.center[0];
                        const pval = @exp(-0.5 * diff * diff * tf.inv_sigma2);
                        phi_vals[c * n_funcs + l] = pval;
                        phi_means[m * n_funcs + l] += pval;
                        phi_vars[m * n_funcs + l] += pval * pval;

                        const dp_i = -diff * tf.inv_sigma2 * pval;
                        dphi_1d_soa[l * total_cells + c] = dp_i;
                        if (idx < k_mod) {
                            hess_diag_means[hess_base + idx] += (diff * diff * tf.inv_sigma2 * tf.inv_sigma2 - tf.inv_sigma2) * pval;
                            conf_means[hess_base + idx] += dp_i * cell_psi[idx];
                        }
                    },
                    .Pairwise2D => {
                        const pw_l = l - n_1d_funcs;
                        const ia = tf.coord_idx;
                        const ib = tf.aux_coord_idx;
                        const d_a = z_row[ia] - tf.center[0];
                        const d_b = z_row[ib] - tf.center[1];
                        const pval = @exp(-0.5 * (d_a * d_a * tf.inv_sigma2 + d_b * d_b * tf.aux_inv_sigma2));
                        phi_vals[c * n_funcs + l] = pval;
                        phi_means[m * n_funcs + l] += pval;
                        phi_vars[m * n_funcs + l] += pval * pval;

                        const dp_a = -d_a * tf.inv_sigma2 * pval;
                        dphi_pw_soa[(pw_l * 2 + 0) * total_cells + c] = dp_a;
                        if (ia < k_mod) {
                            hess_diag_means[hess_base + ia] += (d_a * d_a * tf.inv_sigma2 * tf.inv_sigma2 - tf.inv_sigma2) * pval;
                            conf_means[hess_base + ia] += dp_a * cell_psi[ia];
                        }
                        const dp_b = -d_b * tf.aux_inv_sigma2 * pval;
                        dphi_pw_soa[(pw_l * 2 + 1) * total_cells + c] = dp_b;
                        if (ib < k_mod) {
                            hess_diag_means[hess_base + ib] += (d_b * d_b * tf.aux_inv_sigma2 * tf.aux_inv_sigma2 - tf.aux_inv_sigma2) * pval;
                            conf_means[hess_base + ib] += dp_b * cell_psi[ib];
                        }
                    },
                    .ManifoldD => {
                        const man_l = l - n_1d_funcs - n_pw_funcs;
                        var dist2: f64 = 0.0;
                        for (0..d_dim) |j| {
                            const df = z_row[j] - tf.center[j];
                            dist2 += df * df;
                        }
                        const pval = @exp(-0.5 * dist2 * tf.inv_sigma2);
                        phi_vals[c * n_funcs + l] = pval;
                        phi_means[m * n_funcs + l] += pval;
                        phi_vars[m * n_funcs + l] += pval * pval;

                        for (0..k_mod) |i| {
                            const df = z_row[i] - tf.center[i];
                            const dp_i = -df * tf.inv_sigma2 * pval;
                            dphi_man_soa[(man_l * k_mod + i) * total_cells + c] = dp_i;
                            hess_diag_means[hess_base + i] += (df * df * tf.inv_sigma2 * tf.inv_sigma2 - tf.inv_sigma2) * pval;
                            conf_means[hess_base + i] += dp_i * cell_psi[i];
                        }
                    },
                }
            }
        }

        for (0..n_funcs) |l| {
            const mu = phi_means[m * n_funcs + l] * inv_nm;
            phi_means[m * n_funcs + l] = mu;
            // Empirical Monte Carlo standard error squared Var[phi_l] / N_m
            phi_vars[m * n_funcs + l] = @max(phi_vars[m * n_funcs + l] * inv_nm - mu * mu, 0.0) * inv_nm;
            const hess_base = (m * n_funcs + l) * k_mod;
            for (0..k_mod) |i| {
                hess_diag_means[hess_base + i] *= inv_nm;
                conf_means[hess_base + i] *= inv_nm;
            }
        }

        if (ds.growth_rates) |gr| {
            var r_mean: f64 = 0.0;
            for (start_c..end_c) |c| r_mean += gr[c];
            r_mean *= inv_nm;
            for (start_c..end_c) |c| {
                const rc_centered = gr[c] - r_mean;
                for (0..n_funcs) |l| {
                    growth_cov_means[m * n_funcs + l] += phi_vals[c * n_funcs + l] * rc_centered;
                }
            }
            for (0..n_funcs) |l| growth_cov_means[m * n_funcs + l] *= inv_nm;
        }
    }

    const has_growth = (ds.growth_rates != null);
    const learn_gscale = (has_growth and cfg.learn_growth_scale);

    // 3. Build slab RHS target vector b_weak and sample-size-invariant empirical CLT Gauss-Markov weights
    const b_weak = try allocator.alloc(f64, n_eq);
    defer allocator.free(b_weak);
    const growth_slab = try allocator.alloc(f64, n_eq);
    defer allocator.free(growth_slab);
    @memset(growth_slab, 0.0);
    const eq_weights = try allocator.alloc(f64, n_eq);
    defer allocator.free(eq_weights);

    var max_se: f64 = 1e-8;
    for (slab_list, 0..) |sl, s| {
        for (0..n_funcs) |l| {
            const r = s * n_funcs + l;
            var raw_diff = phi_means[sl.i2 * n_funcs + l] - phi_means[sl.i0 * n_funcs + l];
            if (has_growth) {
                const g_int = sl.w0 * growth_cov_means[sl.i0 * n_funcs + l] + sl.w1 * growth_cov_means[sl.i1 * n_funcs + l] + sl.w2 * growth_cov_means[sl.i2 * n_funcs + l];
                growth_slab[r] = g_int;
                if (!learn_gscale) raw_diff -= g_int;
            }
            b_weak[r] = raw_diff;
            const se = math.sqrt(phi_vars[sl.i0 * n_funcs + l] + phi_vars[sl.i2 * n_funcs + l]);
            eq_weights[r] = se;
            if (se > max_se) max_se = se;
        }
    }

    var b_weighted_sq: f64 = 0.0;
    const n_2pt = m_tp - 1;
    const total_span = @max(ds.times[m_tp - 1] - ds.times[0], 1e-12);
    const mean_2pt_dt = total_span / @as(f64, @floatFromInt(n_2pt));
    for (0..n_eq) |r| {
        const slab_idx = r / n_funcs;
        const sl = slab_list[slab_idx];
        const dt_sl = @max(ds.times[sl.i2] - ds.times[sl.i0], 1e-12);
        const dur_mult = math.sqrt(@max(dt_sl / mean_2pt_dt, 0.25));
        const slab_mult: f64 = if (slab_idx >= n_2pt) 0.5 * dur_mult else dur_mult;
        const w_rel = slab_mult / (eq_weights[r] + 0.10 * max_se);
        eq_weights[r] = w_rel;
        const bw = b_weak[r] * w_rel;
        b_weighted_sq += bw * bw;
    }
    const b_rms = math.sqrt(@max(b_weighted_sq / @as(f64, @floatFromInt(n_eq)), 1e-12));
    const scale_inv = 0.55 / b_rms;
    for (0..n_eq) |r| {
        eq_weights[r] *= scale_inv;
        b_weak[r] *= eq_weights[r];
    }

    if (!cfg.learn_h_orders) {
        @memset(model.h_matrix, 0.0);
        for (0..k_mod) |i| model.h_matrix[i * d_dim + i] = 1.0;
    }

    const n_diff_cols = if (cfg.learn_diffusion) k_mod else 0;
    const n_conf_cols = if (cfg.learn_confinement) k_mod else 0;
    const growth_col_idx = 2 * k_mod + n_diff_cols + n_conf_cols;
    const n_lin = growth_col_idx + (if (learn_gscale) @as(usize, 1) else @as(usize, 0));
    const n_exp_g = k_mod * d_dim;
    const n_joint = n_lin + (if (cfg.learn_h_orders) 2 * n_exp_g else n_exp_g);

    // Per-module row-decoupled Stage 2 dimensions: O(K * (4 + D)^3)
    const n_row_lin: usize = 2 + (if (cfg.learn_diffusion) @as(usize, 1) else @as(usize, 0)) + (if (cfg.learn_confinement) @as(usize, 1) else @as(usize, 0));
    const n_row_exp: usize = if (cfg.learn_h_orders) 2 * d_dim else d_dim;
    const n_row: usize = n_row_lin + n_row_exp;

    const a_lin = try allocator.alloc(f64, n_eq * n_lin);
    defer allocator.free(a_lin);
    const lin_gram = try allocator.alloc(f64, n_lin * n_lin);
    defer allocator.free(lin_gram);
    const lin_l = try allocator.alloc(f64, n_lin * n_lin);
    defer allocator.free(lin_l);
    const lin_rhs = try allocator.alloc(f64, n_lin);
    defer allocator.free(lin_rhs);
    const lin_y = try allocator.alloc(f64, n_lin);
    defer allocator.free(lin_y);
    const lin_sol = try allocator.alloc(f64, n_lin);
    defer allocator.free(lin_sol);
    const nnls_active = try allocator.alloc(bool, n_lin);
    defer allocator.free(nnls_active);
    const nnls_g_sub = try allocator.alloc(f64, n_lin * n_lin);
    defer allocator.free(nnls_g_sub);

    const cell_p_soa = try allocator.alloc(f64, k_mod * total_cells);
    defer allocator.free(cell_p_soa);
    const cell_q_soa = try allocator.alloc(f64, k_mod * total_cells);
    defer allocator.free(cell_q_soa);

    const mp_prod = try allocator.alloc(f64, m_tp * n_funcs * k_mod);
    defer allocator.free(mp_prod);
    const mp_deg = try allocator.alloc(f64, m_tp * n_funcs * k_mod);
    defer allocator.free(mp_deg);
    const mp_prod_ln = try allocator.alloc(f64, m_tp * n_funcs * k_mod * d_dim);
    defer allocator.free(mp_prod_ln);
    const mp_deg_ln = try allocator.alloc(f64, m_tp * n_funcs * k_mod * d_dim);
    defer allocator.free(mp_deg_ln);

    const res_vec = try allocator.alloc(f64, n_eq);
    defer allocator.free(res_vec);
    const use_joint_stage1 = (k_mod <= 6);
    const alloc_joint = if (use_joint_stage1) n_joint else 0;
    const j_t_j = try allocator.alloc(f64, alloc_joint * alloc_joint);
    defer allocator.free(j_t_j);
    const j_t_r = try allocator.alloc(f64, alloc_joint);
    defer allocator.free(j_t_r);
    const joint_w = try allocator.alloc(f64, alloc_joint);
    defer allocator.free(joint_w);
    const joint_xi = try allocator.alloc(f64, alloc_joint);
    defer allocator.free(joint_xi);
    const joint_j_row = try allocator.alloc(f64, alloc_joint);
    defer allocator.free(joint_j_row);
    const joint_cur_buf = try allocator.alloc(f64, alloc_joint);
    defer allocator.free(joint_cur_buf);
    const nz_cols = try allocator.alloc(usize, alloc_joint);
    defer allocator.free(nz_cols);
    const nz_vals = try allocator.alloc(f64, alloc_joint);
    defer allocator.free(nz_vals);
    const unpenalized = try allocator.alloc(bool, alloc_joint);
    defer allocator.free(unpenalized);
    if (use_joint_stage1) {
        @memset(unpenalized[0..n_lin], true);
        @memset(unpenalized[n_lin..n_joint], false);
    }

    const row_gram = try allocator.alloc(f64, n_row * n_row);
    defer allocator.free(row_gram);
    const row_rhs = try allocator.alloc(f64, n_row);
    defer allocator.free(row_rhs);
    const row_w = try allocator.alloc(f64, n_row);
    defer allocator.free(row_w);
    const row_xi = try allocator.alloc(f64, n_row);
    defer allocator.free(row_xi);
    const row_j_buf = try allocator.alloc(f64, n_row);
    defer allocator.free(row_j_buf);
    const row_cur_buf = try allocator.alloc(f64, n_row);
    defer allocator.free(row_cur_buf);
    const row_unpenalized = try allocator.alloc(bool, n_row);
    defer allocator.free(row_unpenalized);
    @memset(row_unpenalized[0..n_row_lin], true);
    @memset(row_unpenalized[n_row_lin..n_row], false);

    const g_cand = try allocator.alloc(f64, n_exp_g);
    defer allocator.free(g_cand);
    const h_cand = try allocator.alloc(f64, n_exp_g);
    defer allocator.free(h_cand);
    const alpha_cand = try allocator.alloc(f64, k_mod);
    defer allocator.free(alpha_cand);
    const beta_cand = try allocator.alloc(f64, k_mod);
    defer allocator.free(beta_cand);

    const g_best = try allocator.alloc(f64, n_exp_g);
    defer allocator.free(g_best);
    const h_best = try allocator.alloc(f64, n_exp_g);
    defer allocator.free(h_best);
    const alpha_best = try allocator.alloc(f64, k_mod);
    defer allocator.free(alpha_best);
    const beta_best = try allocator.alloc(f64, k_mod);
    defer allocator.free(beta_best);

    const diff_cand = try allocator.alloc(f64, k_mod);
    defer allocator.free(diff_cand);
    const est_diff_vec = try allocator.alloc(f64, k_mod);
    defer allocator.free(est_diff_vec);
    const best_diff_vec = try allocator.alloc(f64, k_mod);
    defer allocator.free(best_diff_vec);
    @memset(est_diff_vec, 0.0);
    @memset(best_diff_vec, 0.0);

    const conf_cand = try allocator.alloc(f64, k_mod);
    defer allocator.free(conf_cand);
    const best_conf_vec = try allocator.alloc(f64, k_mod);
    defer allocator.free(best_conf_vec);
    @memset(conf_cand, 0.0);
    @memset(best_conf_vec, 0.0);

    var sr3_joint_ws: ?SR3Workspace = if (use_joint_stage1) try SR3Workspace.init(allocator, n_joint, 1) else null;
    defer if (sr3_joint_ws) |*ws| ws.deinit();
    var sr3_row_ws = try SR3Workspace.init(allocator, n_row, 1);
    defer sr3_row_ws.deinit();

    const Helper = struct {
        fn clampGOrder(idx: usize, val: f64, d_m: usize, wcfg: WeakDiscoveryConfig) f64 {
            const i = idx / d_m;
            const j = idx % d_m;
            const upper = if (i == j) @min(wcfg.max_order, wcfg.max_self_order) else wcfg.max_order;
            return math.clamp(val, -wcfg.max_order, upper);
        }

        fn projectPosRowSum(g_slice: []f64, k_m: usize, d_m: usize, wcfg: WeakDiscoveryConfig) void {
            if (wcfg.max_pos_row_sum <= 0.0) return;
            for (0..k_m) |i| {
                var pos_sum: f64 = 0.0;
                for (0..k_m) |j| {
                    const v = g_slice[i * d_m + j];
                    if (v > 0.0) pos_sum += v;
                }
                if (pos_sum > wcfg.max_pos_row_sum) {
                    const scale = wcfg.max_pos_row_sum / pos_sum;
                    for (0..k_m) |j| {
                        if (g_slice[i * d_m + j] > 0.0) g_slice[i * d_m + j] *= scale;
                    }
                }
            }
        }

        /// Shared single-module SIMD SoA moment accumulator (eliminates Kx redundant work on row updates).
        fn accumulateModuleMoments(
            mod_i: usize,
            dset: *const SnapshotDataset,
            tf_bank: *const TestFunctionBank,
            slabs_slice: []const WeakSlab,
            k_m: usize,
            d_m: usize,
            n1d: usize,
            npw: usize,
            nlin: usize,
            g_cur: []const f64,
            h_cur: []const f64,
            lnz_soa: []const f64,
            dphi_1d: []const f64,
            dphi_pw: []const f64,
            dphi_man: []const f64,
            hess_m: []const f64,
            conf_m: []const f64,
            eq_w: []const f64,
            cp_soa: []f64,
            cq_soa: []f64,
            mpp: []f64,
            mpd: []f64,
            mppln: []f64,
            mpdln: []f64,
            alin: []f64,
            wcfg: WeakDiscoveryConfig,
            compute_ln_moments: bool,
        ) void {
            const mtp = dset.num_timepoints;
            const nf = tf_bank.items.len;
            const n_tot = dset.totalCells();
            const ndiff = if (wcfg.learn_diffusion) k_m else 0;
            const nconf = if (wcfg.learn_confinement) k_m else 0;

            const Vec4 = @Vector(4, f64);
            const lo_e: Vec4 = @splat(-25.0);
            const hi_e: Vec4 = @splat(25.0);
            const zero_v: Vec4 = @splat(0.0);

            const goff = mod_i * d_m;
            const cp_row = cp_soa[mod_i * n_tot .. (mod_i + 1) * n_tot];
            const cq_row = cq_soa[mod_i * n_tot .. (mod_i + 1) * n_tot];
            var c_all: usize = 0;
            while (c_all + 4 <= n_tot) : (c_all += 4) {
                var ep: Vec4 = zero_v;
                var eq: Vec4 = zero_v;
                for (0..d_m) |j| {
                    const lnv: Vec4 = lnz_soa[j * n_tot + c_all ..][0..4].*;
                    if (g_cur[goff + j] != 0.0) ep += @as(Vec4, @splat(g_cur[goff + j])) * lnv;
                    if (h_cur[goff + j] != 0.0) eq += @as(Vec4, @splat(h_cur[goff + j])) * lnv;
                }
                const cp_v: Vec4 = @exp(@min(@max(ep, lo_e), hi_e));
                const cq_v: Vec4 = @exp(@min(@max(eq, lo_e), hi_e));
                cp_row[c_all..][0..4].* = cp_v;
                cq_row[c_all..][0..4].* = cq_v;
            }
            while (c_all < n_tot) : (c_all += 1) {
                var ep: f64 = 0.0;
                var eq: f64 = 0.0;
                for (0..d_m) |j| {
                    const lv = lnz_soa[j * n_tot + c_all];
                    ep += g_cur[goff + j] * lv;
                    eq += h_cur[goff + j] * lv;
                }
                cp_row[c_all] = @exp(math.clamp(ep, -25.0, 25.0));
                cq_row[c_all] = @exp(math.clamp(eq, -25.0, 25.0));
            }

            for (0..mtp) |m| {
                const start_c = dset.cell_offsets[m];
                const end_c = dset.cell_offsets[m + 1];
                const inv_nm = 1.0 / @as(f64, @floatFromInt(dset.cell_counts[m]));

                for (0..nf) |l| {
                    const tf = tf_bank.items[l];
                    if (!tf.touchesModule(mod_i)) continue;
                    const dp_row = switch (tf.kind) {
                        .Coordinate1D => dphi_1d[l * n_tot ..],
                        .Pairwise2D => dphi_pw[((l - n1d) * 2 + (if (tf.coord_idx == mod_i) @as(usize, 0) else 1)) * n_tot ..],
                        .ManifoldD => dphi_man[((l - n1d - npw) * k_m + mod_i) * n_tot ..],
                    };
                    const m_l_k = (m * nf + l) * k_m + mod_i;

                    var sum_p_v: Vec4 = zero_v;
                    var sum_q_v: Vec4 = zero_v;
                    var c: usize = start_c;
                    while (c + 4 <= end_c) : (c += 4) {
                        const dpv: Vec4 = dp_row[c..][0..4].*;
                        sum_p_v += dpv * @as(Vec4, cp_row[c..][0..4].*);
                        sum_q_v += dpv * @as(Vec4, cq_row[c..][0..4].*);
                    }
                    var sp: f64 = @reduce(.Add, sum_p_v);
                    var sq: f64 = @reduce(.Add, sum_q_v);
                    while (c < end_c) : (c += 1) {
                        sp += dp_row[c] * cp_row[c];
                        sq += dp_row[c] * cq_row[c];
                    }
                    mpp[m_l_k] = sp * inv_nm;
                    mpd[m_l_k] = sq * inv_nm;

                    if (compute_ln_moments) {
                        const m_l_kd = m_l_k * d_m;
                        for (0..d_m) |j| {
                            const lnz_row = lnz_soa[j * n_tot ..];
                            var lp_v: Vec4 = zero_v;
                            var lq_v: Vec4 = zero_v;
                            var c2: usize = start_c;
                            while (c2 + 4 <= end_c) : (c2 += 4) {
                                const dpv: Vec4 = dp_row[c2..][0..4].*;
                                const lnv: Vec4 = lnz_row[c2..][0..4].*;
                                lp_v += dpv * @as(Vec4, cp_row[c2..][0..4].*) * lnv;
                                if (wcfg.learn_h_orders) lq_v += dpv * @as(Vec4, cq_row[c2..][0..4].*) * lnv;
                            }
                            var lp: f64 = @reduce(.Add, lp_v);
                            var lq: f64 = @reduce(.Add, lq_v);
                            while (c2 < end_c) : (c2 += 1) {
                                const dpl = dp_row[c2] * lnz_row[c2];
                                lp += dpl * cp_row[c2];
                                if (wcfg.learn_h_orders) lq += dpl * cq_row[c2];
                            }
                            mppln[m_l_kd + j] = lp * inv_nm;
                            if (wcfg.learn_h_orders) mpdln[m_l_kd + j] = lq * inv_nm;
                        }
                    }
                }
            }

            for (slabs_slice, 0..) |sl, s| {
                for (0..nf) |l| {
                    if (!tf_bank.items[l].touchesModule(mod_i)) continue;
                    const row_idx = s * nf + l;
                    const w_r = eq_w[row_idx];
                    const b0 = (sl.i0 * nf + l) * k_m;
                    const b1 = (sl.i1 * nf + l) * k_m;
                    const b2 = (sl.i2 * nf + l) * k_m;
                    alin[row_idx * nlin + mod_i] = w_r * (sl.w0 * mpp[b0 + mod_i] + sl.w1 * mpp[b1 + mod_i] + sl.w2 * mpp[b2 + mod_i]);
                    alin[row_idx * nlin + k_m + mod_i] = -w_r * (sl.w0 * mpd[b0 + mod_i] + sl.w1 * mpd[b1 + mod_i] + sl.w2 * mpd[b2 + mod_i]);
                    if (wcfg.learn_diffusion) {
                        alin[row_idx * nlin + 2 * k_m + mod_i] = w_r * (sl.w0 * hess_m[b0 + mod_i] + sl.w1 * hess_m[b1 + mod_i] + sl.w2 * hess_m[b2 + mod_i]);
                    }
                    if (nconf > 0) {
                        alin[row_idx * nlin + 2 * k_m + ndiff + mod_i] = -w_r * (sl.w0 * conf_m[b0 + mod_i] + sl.w1 * conf_m[b1 + mod_i] + sl.w2 * conf_m[b2 + mod_i]);
                    }
                }
            }
        }

        fn evalLossAndResiduals(
            neq: usize,
            k_m: usize,
            nlin: usize,
            gcol: usize,
            ndiff: usize,
            nconf: usize,
            has_gscale: bool,
            alin: []const f64,
            b_w: []const f64,
            rvec: []f64,
            alpha_cur: []const f64,
            beta_cur: []const f64,
            diff_cur: []const f64,
            conf_cur: []const f64,
            gscale_cur: f64,
            g_cur: []const f64,
            h_cur: []const f64,
            wcfg: WeakDiscoveryConfig,
        ) f64 {
            var sse: f64 = 0.0;
            for (0..neq) |r| {
                var pred: f64 = 0.0;
                for (0..k_m) |i| {
                    pred += alin[r * nlin + i] * alpha_cur[i];
                    pred += alin[r * nlin + k_m + i] * beta_cur[i];
                    if (wcfg.learn_diffusion) pred += alin[r * nlin + 2 * k_m + i] * diff_cur[i];
                    if (nconf > 0) pred += alin[r * nlin + 2 * k_m + ndiff + i] * conf_cur[i];
                }
                if (has_gscale) pred += alin[r * nlin + gcol] * gscale_cur;
                const diff = b_w[r] - pred;
                rvec[r] = diff;
                sse += diff * diff;
            }
            const data_loss = 0.5 * sse / @as(f64, @floatFromInt(neq));
            var l1_pen: f64 = 0.0;
            var l2_pen: f64 = 0.0;
            for (g_cur) |gv| {
                l1_pen += @abs(gv);
                l2_pen += gv * gv;
            }
            if (wcfg.learn_h_orders) {
                for (h_cur) |hv| {
                    l1_pen += @abs(hv);
                    l2_pen += hv * hv;
                }
            }
            return data_loss + wcfg.lambda_l1 * l1_pen + 0.5 * wcfg.lambda_l2 * l2_pen;
        }

        /// Builds full coupled J^T J and J^T r without materializing [n_eq x n_joint],
        /// exploiting Coordinate1D block-sparsity (O(D^2) per 1D eq instead of O(K^2 D^2)).
        fn buildJointNormalEqsSparse(
            slabs_slice: []const WeakSlab,
            tf_bank: *const TestFunctionBank,
            nf: usize,
            k_m: usize,
            d_m: usize,
            n1d: usize,
            nlin: usize,
            nexp_g: usize,
            nj: usize,
            neq: usize,
            gcol: usize,
            has_gscale: bool,
            eq_w: []const f64,
            alin: []const f64,
            rvec: []const f64,
            alpha_cur: []const f64,
            beta_cur: []const f64,
            diff_cur: []const f64,
            conf_cur: []const f64,
            gscale_cur: f64,
            g_cur: []const f64,
            h_cur: []const f64,
            mppln: []const f64,
            mpdln: []const f64,
            damping: f64,
            wcfg: WeakDiscoveryConfig,
            j_row: []f64,
            j_cur: []f64,
            nz_c: []usize,
            nz_v: []f64,
            jtj: []f64,
            jtr: []f64,
        ) void {
            const ndiff = if (wcfg.learn_diffusion) k_m else 0;
            const nconf = if (wcfg.learn_confinement) k_m else 0;
            @memset(jtj, 0.0);
            @memset(jtr, 0.0);

            for (slabs_slice, 0..) |sl, s| {
                for (0..nf) |l| {
                    const r = s * nf + l;
                    const w_r = eq_w[r];
                    const rv = rvec[r];

                    if (l < n1d) {
                        const c_i = tf_bank.items[l].coord_idx;
                        if (c_i >= k_m) continue;
                        const a_i = @max(alpha_cur[c_i], 0.5);
                        const b_i = @max(beta_cur[c_i], 1e-2);
                        const b0 = ((sl.i0 * nf + l) * k_m + c_i) * d_m;
                        const b1 = ((sl.i1 * nf + l) * k_m + c_i) * d_m;
                        const b2 = ((sl.i2 * nf + l) * k_m + c_i) * d_m;

                        // Emit non-zeros in strictly ascending column index order so a <= b => nz_c[a] <= nz_c[b]
                        var nz_len: usize = 0;
                        nz_c[nz_len] = c_i;
                        nz_v[nz_len] = alin[r * nlin + c_i];
                        nz_len += 1;
                        nz_c[nz_len] = k_m + c_i;
                        nz_v[nz_len] = alin[r * nlin + k_m + c_i];
                        nz_len += 1;
                        if (ndiff > 0) {
                            nz_c[nz_len] = 2 * k_m + c_i;
                            nz_v[nz_len] = alin[r * nlin + 2 * k_m + c_i];
                            nz_len += 1;
                        }
                        if (nconf > 0) {
                            nz_c[nz_len] = 2 * k_m + ndiff + c_i;
                            nz_v[nz_len] = alin[r * nlin + 2 * k_m + ndiff + c_i];
                            nz_len += 1;
                        }
                        if (has_gscale) {
                            nz_c[nz_len] = gcol;
                            nz_v[nz_len] = alin[r * nlin + gcol];
                            nz_len += 1;
                        }
                        const g_base = nlin + c_i * d_m;
                        for (0..d_m) |j| {
                            nz_c[nz_len] = g_base + j;
                            nz_v[nz_len] = w_r * a_i * (sl.w0 * mppln[b0 + j] + sl.w1 * mppln[b1 + j] + sl.w2 * mppln[b2 + j]);
                            nz_len += 1;
                        }
                        if (wcfg.learn_h_orders) {
                            const h_base = nlin + nexp_g + c_i * d_m;
                            for (0..d_m) |j| {
                                nz_c[nz_len] = h_base + j;
                                nz_v[nz_len] = -w_r * b_i * (sl.w0 * mpdln[b0 + j] + sl.w1 * mpdln[b1 + j] + sl.w2 * mpdln[b2 + j]);
                                nz_len += 1;
                            }
                        }

                        for (0..nz_len) |a| {
                            const ca = nz_c[a];
                            const va = nz_v[a];
                            if (va == 0.0) continue;
                            jtr[ca] += va * rv;
                            for (a..nz_len) |b| {
                                jtj[ca * nj + nz_c[b]] += va * nz_v[b];
                            }
                        }
                    } else {
                        @memset(j_row, 0.0);
                        for (0..nlin) |c| j_row[c] = alin[r * nlin + c];
                        for (0..k_m) |i| {
                            const a_i = @max(alpha_cur[i], 0.5);
                            const b_i = @max(beta_cur[i], 1e-2);
                            const b0 = ((sl.i0 * nf + l) * k_m + i) * d_m;
                            const b1 = ((sl.i1 * nf + l) * k_m + i) * d_m;
                            const b2 = ((sl.i2 * nf + l) * k_m + i) * d_m;
                            for (0..d_m) |j| {
                                j_row[nlin + i * d_m + j] = w_r * a_i * (sl.w0 * mppln[b0 + j] + sl.w1 * mppln[b1 + j] + sl.w2 * mppln[b2 + j]);
                            }
                            if (wcfg.learn_h_orders) {
                                for (0..d_m) |j| {
                                    j_row[nlin + nexp_g + i * d_m + j] = -w_r * b_i * (sl.w0 * mpdln[b0 + j] + sl.w1 * mpdln[b1 + j] + sl.w2 * mpdln[b2 + j]);
                                }
                            }
                        }
                        for (0..nj) |p| {
                            const jp = j_row[p];
                            if (jp == 0.0) continue;
                            jtr[p] += jp * rv;
                            for (p..nj) |q| {
                                jtj[p * nj + q] += jp * j_row[q];
                            }
                        }
                    }
                }
            }

            const inv_neq = 1.0 / @as(f64, @floatFromInt(neq));
            for (0..nj) |p| {
                jtr[p] *= inv_neq;
                for (p..nj) |q| {
                    const v = jtj[p * nj + q] * inv_neq;
                    jtj[p * nj + q] = v;
                    jtj[q * nj + p] = v;
                }
            }

            for (0..k_m) |i| {
                j_cur[i] = alpha_cur[i];
                j_cur[k_m + i] = beta_cur[i];
                if (ndiff > 0) j_cur[2 * k_m + i] = diff_cur[i];
                if (nconf > 0) j_cur[2 * k_m + ndiff + i] = conf_cur[i];
            }
            if (has_gscale) j_cur[gcol] = gscale_cur;
            for (0..nexp_g) |idx| j_cur[nlin + idx] = g_cur[idx];
            if (wcfg.learn_h_orders) {
                for (0..nexp_g) |idx| j_cur[nlin + nexp_g + idx] = h_cur[idx];
            }

            for (0..nj) |p| {
                jtj[p * nj + p] += damping;
                var jtj_cur: f64 = 0.0;
                for (0..nj) |q| jtj_cur += jtj[p * nj + q] * j_cur[q];
                jtr[p] += jtj_cur;
                if (p >= nlin) jtj[p * nj + p] += wcfg.lambda_l2;
            }
        }

        /// Builds row-decoupled O((4+D)^2) Gauss-Newton normal equations for target module `mod_i`,
        /// skipping all Coordinate1D rows where dphi/dx_{mod_i} == 0.
        fn buildRowNormalEqs(
            mod_i: usize,
            slabs_slice: []const WeakSlab,
            tf_bank: *const TestFunctionBank,
            nf: usize,
            k_m: usize,
            d_m: usize,
            nlin: usize,
            n_rlin: usize,
            nrow: usize,
            neq: usize,
            eq_w: []const f64,
            alin: []const f64,
            rvec: []const f64,
            alpha_cur: []const f64,
            beta_cur: []const f64,
            diff_cur: []const f64,
            conf_cur: []const f64,
            g_cur: []const f64,
            h_cur: []const f64,
            mppln: []const f64,
            mpdln: []const f64,
            active_exp_g: ?[]const bool,
            active_exp_h: ?[]const bool,
            damping: f64,
            wcfg: WeakDiscoveryConfig,
            row_j: []f64,
            row_cur: []f64,
            rgram: []f64,
            rrhs: []f64,
        ) void {
            const ndiff = if (wcfg.learn_diffusion) k_m else 0;
            const nconf = if (wcfg.learn_confinement) k_m else 0;
            @memset(rgram, 0.0);
            @memset(rrhs, 0.0);

            const is_polish = (active_exp_g != null);
            const a_i = @max(alpha_cur[mod_i], if (is_polish) @as(f64, 1e-2) else @as(f64, 0.5));
            const b_i = @max(beta_cur[mod_i], 1e-2);
            const off = mod_i * d_m;

            var n_row_eq: usize = 0;
            for (slabs_slice, 0..) |sl, s| {
                for (0..nf) |l| {
                    if (!tf_bank.items[l].touchesModule(mod_i)) continue;
                    n_row_eq += 1;
                    const r = s * nf + l;
                    const w_r = eq_w[r];
                    const b0 = ((sl.i0 * nf + l) * k_m + mod_i) * d_m;
                    const b1 = ((sl.i1 * nf + l) * k_m + mod_i) * d_m;
                    const b2 = ((sl.i2 * nf + l) * k_m + mod_i) * d_m;

                    var rcol: usize = 0;
                    row_j[rcol] = alin[r * nlin + mod_i];
                    rcol += 1;
                    row_j[rcol] = alin[r * nlin + k_m + mod_i];
                    rcol += 1;
                    if (ndiff > 0) {
                        row_j[rcol] = alin[r * nlin + 2 * k_m + mod_i];
                        rcol += 1;
                    }
                    if (nconf > 0) {
                        row_j[rcol] = alin[r * nlin + 2 * k_m + ndiff + mod_i];
                        rcol += 1;
                    }
                    for (0..d_m) |j| {
                        const is_act = if (active_exp_g) |ag| ag[off + j] else true;
                        row_j[rcol + j] = if (is_act)
                            w_r * a_i * (sl.w0 * mppln[b0 + j] + sl.w1 * mppln[b1 + j] + sl.w2 * mppln[b2 + j])
                        else
                            0.0;
                    }
                    if (wcfg.learn_h_orders) {
                        for (0..d_m) |j| {
                            const is_act = if (active_exp_h) |ah| ah[off + j] else true;
                            row_j[rcol + d_m + j] = if (is_act)
                                -w_r * b_i * (sl.w0 * mpdln[b0 + j] + sl.w1 * mpdln[b1 + j] + sl.w2 * mpdln[b2 + j])
                            else
                                0.0;
                        }
                    }

                    const rv = rvec[r];
                    for (0..nrow) |p| {
                        const jp = row_j[p];
                        if (jp == 0.0) continue;
                        rrhs[p] += jp * rv;
                        for (p..nrow) |q| {
                            rgram[p * nrow + q] += jp * row_j[q];
                        }
                    }
                }
            }

            // In Stage 1 (active_exp_g == null), normalize by active row equations `n_row_eq` rather than
            // total `neq` so per-edge sensitivity & regularization remain scale-invariant as K grows.
            const norm_den = if (is_polish) neq else @max(n_row_eq, 1);
            const inv_n = 1.0 / @as(f64, @floatFromInt(norm_den));
            for (0..nrow) |p| {
                rrhs[p] *= inv_n;
                for (p..nrow) |q| {
                    const v = rgram[p * nrow + q] * inv_n;
                    rgram[p * nrow + q] = v;
                    rgram[q * nrow + p] = v;
                }
            }

            var rc: usize = 0;
            row_cur[rc] = alpha_cur[mod_i];
            rc += 1;
            row_cur[rc] = beta_cur[mod_i];
            rc += 1;
            if (ndiff > 0) {
                row_cur[rc] = diff_cur[mod_i];
                rc += 1;
            }
            if (nconf > 0) {
                row_cur[rc] = conf_cur[mod_i];
                rc += 1;
            }
            for (0..d_m) |j| row_cur[rc + j] = g_cur[off + j];
            if (wcfg.learn_h_orders) {
                for (0..d_m) |j| row_cur[rc + d_m + j] = h_cur[off + j];
            }

            for (0..nrow) |p| {
                rgram[p * nrow + p] += damping;
                var jc: f64 = 0.0;
                for (0..nrow) |q| jc += rgram[p * nrow + q] * row_cur[q];
                rrhs[p] += jc;
                if (p >= n_rlin) rgram[p * nrow + p] += wcfg.lambda_l2;
            }
        }

        fn buildMomentsAndEval(
            dset: *const SnapshotDataset,
            tf_bank: *const TestFunctionBank,
            slabs_slice: []const WeakSlab,
            k_m: usize,
            d_m: usize,
            n1d: usize,
            npw: usize,
            g_cur: []const f64,
            h_cur: []const f64,
            lnz_soa: []const f64,
            dphi_1d: []const f64,
            dphi_pw: []const f64,
            dphi_man: []const f64,
            hess_m: []const f64,
            conf_m: []const f64,
            b_w: []const f64,
            eq_w: []const f64,
            gslab: []const f64,
            has_gscale: bool,
            cp_soa: []f64,
            cq_soa: []f64,
            mpp: []f64,
            mpd: []f64,
            mppln: []f64,
            mpdln: []f64,
            alin: []f64,
            rvec: []f64,
            alpha_cur: []const f64,
            beta_cur: []const f64,
            diff_cur: []const f64,
            conf_cur: []const f64,
            gscale_cur: f64,
            wcfg: WeakDiscoveryConfig,
            compute_ln_moments: bool,
        ) f64 {
            const nsl = slabs_slice.len;
            const nf = tf_bank.items.len;
            const neq = nsl * nf;
            const ndiff = if (wcfg.learn_diffusion) k_m else 0;
            const nconf = if (wcfg.learn_confinement) k_m else 0;
            const gcol = 2 * k_m + ndiff + nconf;
            const nlin = gcol + (if (has_gscale) @as(usize, 1) else @as(usize, 0));

            @memset(mpp, 0.0);
            @memset(mpd, 0.0);
            @memset(alin, 0.0);
            if (compute_ln_moments) {
                @memset(mppln, 0.0);
                if (wcfg.learn_h_orders) @memset(mpdln, 0.0);
            }

            for (0..k_m) |i| {
                accumulateModuleMoments(i, dset, tf_bank, slabs_slice, k_m, d_m, n1d, npw, nlin, g_cur, h_cur, lnz_soa, dphi_1d, dphi_pw, dphi_man, hess_m, conf_m, eq_w, cp_soa, cq_soa, mpp, mpd, mppln, mpdln, alin, wcfg, compute_ln_moments);
            }
            if (has_gscale) {
                for (0..neq) |r| alin[r * nlin + gcol] = eq_w[r] * gslab[r];
            }
            return evalLossAndResiduals(neq, k_m, nlin, gcol, ndiff, nconf, has_gscale, alin, b_w, rvec, alpha_cur, beta_cur, diff_cur, conf_cur, gscale_cur, g_cur, h_cur, wcfg);
        }

        fn updateSingleModuleAndEval(
            mod_i: usize,
            dset: *const SnapshotDataset,
            tf_bank: *const TestFunctionBank,
            slabs_slice: []const WeakSlab,
            k_m: usize,
            d_m: usize,
            n1d: usize,
            npw: usize,
            g_cur: []const f64,
            h_cur: []const f64,
            lnz_soa: []const f64,
            dphi_1d: []const f64,
            dphi_pw: []const f64,
            dphi_man: []const f64,
            hess_m: []const f64,
            conf_m: []const f64,
            b_w: []const f64,
            eq_w: []const f64,
            has_gscale: bool,
            cp_soa: []f64,
            cq_soa: []f64,
            mpp: []f64,
            mpd: []f64,
            mppln: []f64,
            mpdln: []f64,
            alin: []f64,
            rvec: []f64,
            alpha_cur: []const f64,
            beta_cur: []const f64,
            diff_cur: []const f64,
            conf_cur: []const f64,
            gscale_cur: f64,
            wcfg: WeakDiscoveryConfig,
            compute_ln_moments: bool,
        ) f64 {
            const nsl = slabs_slice.len;
            const nf = tf_bank.items.len;
            const neq = nsl * nf;
            const ndiff = if (wcfg.learn_diffusion) k_m else 0;
            const nconf = if (wcfg.learn_confinement) k_m else 0;
            const gcol = 2 * k_m + ndiff + nconf;
            const nlin = gcol + (if (has_gscale) @as(usize, 1) else @as(usize, 0));

            accumulateModuleMoments(mod_i, dset, tf_bank, slabs_slice, k_m, d_m, n1d, npw, nlin, g_cur, h_cur, lnz_soa, dphi_1d, dphi_pw, dphi_man, hess_m, conf_m, eq_w, cp_soa, cq_soa, mpp, mpd, mppln, mpdln, alin, wcfg, compute_ln_moments);
            return evalLossAndResiduals(neq, k_m, nlin, gcol, ndiff, nconf, has_gscale, alin, b_w, rvec, alpha_cur, beta_cur, diff_cur, conf_cur, gscale_cur, g_cur, h_cur, wcfg);
        }

        fn runActiveSetLoop(
            nlin: usize,
            lgram: []const f64,
            ll: []f64,
            lrhs: []const f64,
            ly: []f64,
            lsol: []f64,
            active_buf: []bool,
            g_sub_buf: []f64,
        ) !void {
            // Canonical Lawson-Hanson (1974) NNLS minimizing 0.5*x^T*G*x - r^T*x s.t. x >= 0.
            // Eliminates greedy active-set lockouts when collinear rates push variables temporarily negative.
            @memset(active_buf, true);
            @memset(lsol, 0.0);
            const s_vec = g_sub_buf[0..nlin];
            const max_outer = @max(nlin * 5, 30);

            for (0..max_outer) |_| {
                var best_p: ?usize = null;
                var best_w: f64 = 1e-11;
                for (0..nlin) |p| {
                    if (!active_buf[p]) continue;
                    var gx: f64 = 0.0;
                    for (0..nlin) |q| gx += lgram[p * nlin + q] * lsol[q];
                    const w = lrhs[p] - gx;
                    if (w > best_w) {
                        best_w = w;
                        best_p = p;
                    }
                }
                const enter_p = best_p orelse break;
                active_buf[enter_p] = false;

                for (0..nlin * 2 + 2) |_| {
                    @memcpy(g_sub_buf, lgram);
                    for (0..nlin) |p| {
                        g_sub_buf[p * nlin + p] += 1e-10;
                        if (active_buf[p]) {
                            for (0..nlin) |q| {
                                g_sub_buf[p * nlin + q] = if (p == q) 1.0 else 0.0;
                                g_sub_buf[q * nlin + p] = if (p == q) 1.0 else 0.0;
                            }
                        }
                    }
                    try SR3Optimizer.choleskyFactorize(nlin, g_sub_buf, ll);
                    for (0..nlin) |p| s_vec[p] = if (active_buf[p]) 0.0 else lrhs[p];
                    SR3Optimizer.choleskySolveFactored(nlin, ll, s_vec, ly, s_vec);

                    var all_pos = true;
                    for (0..nlin) |p| {
                        if (!active_buf[p] and s_vec[p] <= 0.0) {
                            all_pos = false;
                            break;
                        }
                    }
                    if (all_pos) {
                        @memcpy(lsol, s_vec);
                        break;
                    }

                    var alpha_step: f64 = math.inf(f64);
                    for (0..nlin) |p| {
                        if (!active_buf[p] and s_vec[p] <= 0.0) {
                            const cand = lsol[p] / (lsol[p] - s_vec[p]);
                            if (cand < alpha_step) alpha_step = cand;
                        }
                    }
                    if (!math.isFinite(alpha_step)) break;
                    for (0..nlin) |p| {
                        if (!active_buf[p]) {
                            lsol[p] += alpha_step * (s_vec[p] - lsol[p]);
                            if (lsol[p] <= 1e-13) {
                                lsol[p] = 0.0;
                                active_buf[p] = true;
                            }
                        }
                    }
                }
            }
        }

        fn solveNNLSRates(
            dset: *const SnapshotDataset,
            cp_soa: []const f64,
            cq_soa: []const f64,
            neq: usize,
            k_m: usize,
            nlin: usize,
            alin: []const f64,
            b_w: []const f64,
            lgram: []f64,
            ll: []f64,
            lrhs: []f64,
            ly: []f64,
            lsol: []f64,
            active_buf: []bool,
            g_sub_buf: []f64,
            alpha_out: []f64,
            beta_out: []f64,
            diff_out: []f64,
            conf_out: []f64,
            gscale_out: *f64,
            learn_diff: bool,
            learn_conf: bool,
            diff_reg: f64,
            hom_reg: f64,
            has_gscale: bool,
        ) !void {
            SR3Optimizer.computeNormalEquations(neq, nlin, 1, alin, b_w, lgram, lrhs);
            if (learn_diff and diff_reg > 0.0) {
                const neq_f = @as(f64, @floatFromInt(neq));
                for (0..k_m) |i| {
                    const idx_d = 2 * k_m + i;
                    const diag_d = lgram[idx_d * nlin + idx_d];
                    const reg_d = if (diff_reg >= 0.05) diff_reg * @max(neq_f, diag_d) else diff_reg * neq_f;
                    lgram[idx_d * nlin + idx_d] += reg_d;
                }
            }

            try runActiveSetLoop(nlin, lgram, ll, lrhs, ly, lsol, active_buf, g_sub_buf);

            // Adaptive Homeostatic Boundary Anchor: strictly zero bias on well-balanced modules,
            // activates ONLY on one-sided boundary collapse (alpha=0 extinction or beta=0 runaway).
            if (hom_reg > 0.0) {
                const start_t = dset.cell_offsets[dset.num_timepoints - 1];
                const end_t = dset.cell_offsets[dset.num_timepoints];
                const n_tot = dset.totalCells();
                const inv_nt = 1.0 / @as(f64, @floatFromInt(dset.cell_counts[dset.num_timepoints - 1]));
                var triggered = false;
                for (0..k_m) |i| {
                    var p_sum: f64 = 0.0;
                    var q_sum: f64 = 0.0;
                    for (start_t..end_t) |c| {
                        p_sum += cp_soa[i * n_tot + c];
                        q_sum += cq_soa[i * n_tot + c];
                    }
                    const pt = p_sum * inv_nt;
                    const qt = q_sum * inv_nt;
                    const syn = @max(lsol[i], 0.0) * pt;
                    const clr = @max(lsol[k_m + i], 0.0) * qt;
                    const r_opt: ?f64 = if (syn > 0.02 and clr < 0.50 * syn)
                        1.45
                    else if (clr > 0.02 and syn < 0.50 * clr)
                        0.68
                    else
                        null;
                    if (r_opt) |r_tg| {
                        triggered = true;
                        const qt_s = r_tg * qt;
                        const pq_norm2 = @max(pt * pt + qt_s * qt_s, 1e-6);
                        const gram_scale = @max(lgram[i * nlin + i] + lgram[(k_m + i) * nlin + (k_m + i)], 1e-6);
                        const w_h = hom_reg * gram_scale / pq_norm2;
                        lgram[i * nlin + i] += w_h * pt * pt;
                        lgram[(k_m + i) * nlin + (k_m + i)] += w_h * qt_s * qt_s;
                        lgram[i * nlin + (k_m + i)] -= w_h * pt * qt_s;
                        lgram[(k_m + i) * nlin + i] -= w_h * pt * qt_s;
                    }
                }
                if (triggered) {
                    try runActiveSetLoop(nlin, lgram, ll, lrhs, ly, lsol, active_buf, g_sub_buf);
                }
            }

            const ndiff = if (learn_diff) k_m else 0;
            const nconf = if (learn_conf) k_m else 0;
            const gcol = 2 * k_m + ndiff + nconf;
            for (0..k_m) |i| {
                alpha_out[i] = @max(lsol[i], 0.0);
                beta_out[i] = @max(lsol[k_m + i], 0.0);
                diff_out[i] = if (learn_diff) @max(lsol[2 * k_m + i], 0.0) else 0.0;
                conf_out[i] = if (nconf > 0) @max(lsol[2 * k_m + ndiff + i], 0.0) else 0.0;
            }
            if (has_gscale) gscale_out.* = @max(lsol[gcol], 0.0);
        }
        fn polishSingleRow(
            mod_i: usize,
            dset: *const SnapshotDataset,
            tf_bank: *const TestFunctionBank,
            slabs_slice: []const WeakSlab,
            k_m: usize,
            d_m: usize,
            n1d: usize,
            npw: usize,
            nlin: usize,
            n_rlin: usize,
            nrow: usize,
            neq: usize,
            nf: usize,
            g_cur: []f64,
            h_cur: []f64,
            alpha_cur: []f64,
            beta_cur: []f64,
            diff_cur: []f64,
            conf_cur: []f64,
            gscale_cur: f64,
            active_g: ?[]const bool,
            active_h: ?[]const bool,
            lnz_soa: []const f64,
            dphi_1d: []const f64,
            dphi_pw: []const f64,
            dphi_man: []const f64,
            hess_m: []const f64,
            conf_m: []const f64,
            b_w: []const f64,
            eq_w: []const f64,
            has_gscale: bool,
            cp_soa: []f64,
            cq_soa: []f64,
            mpp: []f64,
            mpd: []f64,
            mppln: []f64,
            mpdln: []f64,
            alin: []f64,
            rvec: []f64,
            rgram: []f64,
            rrhs: []f64,
            row_j: []f64,
            row_cur: []f64,
            rxi: []f64,
            sr3ws: *SR3Workspace,
            gcand: []f64,
            hcand: []f64,
            acand: []f64,
            bcand: []f64,
            dcand: []f64,
            ccand: []f64,
            cur_obj_io: *f64,
            damp: f64,
            p_cfg: WeakDiscoveryConfig,
        ) !bool {
            const ndiff = if (p_cfg.learn_diffusion) k_m else 0;
            const nconf = if (p_cfg.learn_confinement) k_m else 0;
            buildRowNormalEqs(
                mod_i,
                slabs_slice,
                tf_bank,
                nf,
                k_m,
                d_m,
                nlin,
                n_rlin,
                nrow,
                neq,
                eq_w,
                alin,
                rvec,
                alpha_cur,
                beta_cur,
                diff_cur,
                conf_cur,
                g_cur,
                h_cur,
                mppln,
                mpdln,
                active_g,
                active_h,
                damp,
                p_cfg,
                row_j,
                row_cur,
                rgram,
                rrhs,
            );

            try SR3Optimizer.choleskyFactorize(nrow, rgram, sr3ws.l_mat);
            SR3Optimizer.choleskySolveFactored(nrow, sr3ws.l_mat, rrhs, sr3ws.y_vec, rxi);

            @memcpy(gcand, g_cur);
            @memcpy(hcand, h_cur);
            @memcpy(acand, alpha_cur);
            @memcpy(bcand, beta_cur);
            @memcpy(dcand, diff_cur);
            @memcpy(ccand, conf_cur);

            const off = mod_i * d_m;
            var step_a: f64 = 1.0;
            for (0..6) |_| {
                var rc: usize = 0;
                acand[mod_i] = @max((1.0 - step_a) * alpha_cur[mod_i] + step_a * rxi[rc], 0.0);
                rc += 1;
                bcand[mod_i] = @max((1.0 - step_a) * beta_cur[mod_i] + step_a * rxi[rc], 0.0);
                rc += 1;
                if (ndiff > 0) {
                    dcand[mod_i] = @max((1.0 - step_a) * diff_cur[mod_i] + step_a * rxi[rc], 0.0);
                    rc += 1;
                }
                if (nconf > 0) {
                    ccand[mod_i] = @max((1.0 - step_a) * conf_cur[mod_i] + step_a * rxi[rc], 0.0);
                    rc += 1;
                }
                for (0..d_m) |j| {
                    const is_act = if (active_g) |ag| ag[off + j] else true;
                    if (is_act) {
                        const target_val = clampGOrder(off + j, rxi[rc + j], d_m, p_cfg);
                        const blended = (1.0 - step_a) * g_cur[off + j] + step_a * target_val;
                        gcand[off + j] = if (step_a == 1.0 and target_val == 0.0) 0.0 else blended;
                    } else {
                        gcand[off + j] = 0.0;
                    }
                }
                projectPosRowSum(gcand, k_m, d_m, p_cfg);
                if (p_cfg.learn_h_orders) {
                    for (0..d_m) |j| {
                        const is_act = if (active_h) |ah| ah[off + j] else true;
                        if (is_act) {
                            const target_val = math.clamp(rxi[rc + d_m + j], -p_cfg.max_order, p_cfg.max_order);
                            const blended = (1.0 - step_a) * h_cur[off + j] + step_a * target_val;
                            hcand[off + j] = if (step_a == 1.0 and target_val == 0.0) 0.0 else blended;
                        } else {
                            hcand[off + j] = 0.0;
                        }
                    }
                }

                const cobj = updateSingleModuleAndEval(mod_i, dset, tf_bank, slabs_slice, k_m, d_m, n1d, npw, gcand, hcand, lnz_soa, dphi_1d, dphi_pw, dphi_man, hess_m, conf_m, b_w, eq_w, has_gscale, cp_soa, cq_soa, mpp, mpd, mppln, mpdln, alin, rvec, acand, bcand, dcand, ccand, gscale_cur, p_cfg, false);
                if (cobj < cur_obj_io.*) {
                    @memcpy(g_cur[off .. off + d_m], gcand[off .. off + d_m]);
                    @memcpy(h_cur[off .. off + d_m], hcand[off .. off + d_m]);
                    alpha_cur[mod_i] = acand[mod_i];
                    beta_cur[mod_i] = bcand[mod_i];
                    diff_cur[mod_i] = dcand[mod_i];
                    conf_cur[mod_i] = ccand[mod_i];
                    cur_obj_io.* = updateSingleModuleAndEval(mod_i, dset, tf_bank, slabs_slice, k_m, d_m, n1d, npw, g_cur, h_cur, lnz_soa, dphi_1d, dphi_pw, dphi_man, hess_m, conf_m, b_w, eq_w, has_gscale, cp_soa, cq_soa, mpp, mpd, mppln, mpdln, alin, rvec, alpha_cur, beta_cur, diff_cur, conf_cur, gscale_cur, p_cfg, true);
                    return true;
                }
                step_a *= 0.5;
            }

            // Restore module `mod_i` cached moments & residual to `cur`
            _ = updateSingleModuleAndEval(mod_i, dset, tf_bank, slabs_slice, k_m, d_m, n1d, npw, g_cur, h_cur, lnz_soa, dphi_1d, dphi_pw, dphi_man, hess_m, conf_m, b_w, eq_w, has_gscale, cp_soa, cq_soa, mpp, mpd, mppln, mpdln, alin, rvec, alpha_cur, beta_cur, diff_cur, conf_cur, gscale_cur, p_cfg, false);
            return false;
        }

        fn polishRatesIfImproved(
            dset: *const SnapshotDataset,
            cp_soa: []const f64,
            cq_soa: []const f64,
            neq: usize,
            k_m: usize,
            nlin: usize,
            gcol: usize,
            ndiff: usize,
            nconf: usize,
            has_gscale: bool,
            alin: []const f64,
            b_w: []const f64,
            rvec: []f64,
            lgram: []f64,
            ll: []f64,
            lrhs: []f64,
            ly: []f64,
            lsol: []f64,
            nnls_act: []bool,
            nnls_gsub: []f64,
            g_cur: []const f64,
            h_cur: []const f64,
            alpha_cur: []f64,
            beta_cur: []f64,
            diff_cur: []f64,
            conf_cur: []f64,
            gscale_cur: *f64,
            acand: []f64,
            bcand: []f64,
            dcand: []f64,
            ccand: []f64,
            cur_obj_io: *f64,
            p_cfg: WeakDiscoveryConfig,
        ) !void {
            var gscale_c = gscale_cur.*;
            try solveNNLSRates(dset, cp_soa, cq_soa, neq, k_m, nlin, alin, b_w, lgram, ll, lrhs, ly, lsol, nnls_act, nnls_gsub, acand, bcand, dcand, ccand, &gscale_c, p_cfg.learn_diffusion, p_cfg.learn_confinement, p_cfg.diff_reg, p_cfg.hom_reg, has_gscale);
            const nnls_obj = evalLossAndResiduals(neq, k_m, nlin, gcol, ndiff, nconf, has_gscale, alin, b_w, rvec, acand, bcand, dcand, ccand, gscale_c, g_cur, h_cur, p_cfg);
            if (nnls_obj < cur_obj_io.*) {
                @memcpy(alpha_cur, acand);
                @memcpy(beta_cur, bcand);
                @memcpy(diff_cur, dcand);
                @memcpy(conf_cur, ccand);
                gscale_cur.* = gscale_c;
                cur_obj_io.* = nnls_obj;
            } else {
                _ = evalLossAndResiduals(neq, k_m, nlin, gcol, ndiff, nconf, has_gscale, alin, b_w, rvec, alpha_cur, beta_cur, diff_cur, conf_cur, gscale_cur.*, g_cur, h_cur, p_cfg);
            }
        }

        fn runPolishLoop(
            dset: *const SnapshotDataset,
            tf_bank: *const TestFunctionBank,
            slabs_slice: []const WeakSlab,
            k_m: usize,
            d_m: usize,
            n1d: usize,
            npw: usize,
            nlin: usize,
            n_rlin: usize,
            nrow: usize,
            neq: usize,
            nf: usize,
            g_cur: []f64,
            h_cur: []f64,
            alpha_cur: []f64,
            beta_cur: []f64,
            diff_cur: []f64,
            conf_cur: []f64,
            gscale_cur: *f64,
            active_g: []const bool,
            active_h: []const bool,
            lnz_soa: []const f64,
            dphi_1d: []const f64,
            dphi_pw: []const f64,
            dphi_man: []const f64,
            hess_m: []const f64,
            conf_m: []const f64,
            b_w: []const f64,
            eq_w: []const f64,
            gslab: []const f64,
            has_gscale: bool,
            cp_soa: []f64,
            cq_soa: []f64,
            mpp: []f64,
            mpd: []f64,
            mppln: []f64,
            mpdln: []f64,
            alin: []f64,
            lgram: []f64,
            ll: []f64,
            lrhs: []f64,
            ly: []f64,
            lsol: []f64,
            nnls_act: []bool,
            nnls_gsub: []f64,
            rvec: []f64,
            rgram: []f64,
            rrhs: []f64,
            row_j: []f64,
            row_cur: []f64,
            rxi: []f64,
            sr3ws: *SR3Workspace,
            gcand: []f64,
            hcand: []f64,
            acand: []f64,
            bcand: []f64,
            dcand: []f64,
            ccand: []f64,
            wcfg: WeakDiscoveryConfig,
            n_iters: usize,
        ) !f64 {
            var p_cfg = wcfg;
            p_cfg.lambda_l1 = 0.0;
            const ndiff = if (wcfg.learn_diffusion) k_m else 0;
            const nconf = if (wcfg.learn_confinement) k_m else 0;
            const gcol = 2 * k_m + ndiff + nconf;

            _ = buildMomentsAndEval(dset, tf_bank, slabs_slice, k_m, d_m, n1d, npw, g_cur, h_cur, lnz_soa, dphi_1d, dphi_pw, dphi_man, hess_m, conf_m, b_w, eq_w, gslab, has_gscale, cp_soa, cq_soa, mpp, mpd, mppln, mpdln, alin, rvec, alpha_cur, beta_cur, diff_cur, conf_cur, gscale_cur.*, p_cfg, false);
            try solveNNLSRates(dset, cp_soa, cq_soa, neq, k_m, nlin, alin, b_w, lgram, ll, lrhs, ly, lsol, nnls_act, nnls_gsub, alpha_cur, beta_cur, diff_cur, conf_cur, gscale_cur, wcfg.learn_diffusion, wcfg.learn_confinement, wcfg.diff_reg, wcfg.hom_reg, has_gscale);
            var cur_p_obj = buildMomentsAndEval(dset, tf_bank, slabs_slice, k_m, d_m, n1d, npw, g_cur, h_cur, lnz_soa, dphi_1d, dphi_pw, dphi_man, hess_m, conf_m, b_w, eq_w, gslab, has_gscale, cp_soa, cq_soa, mpp, mpd, mppln, mpdln, alin, rvec, alpha_cur, beta_cur, diff_cur, conf_cur, gscale_cur.*, p_cfg, true);

            var damp: f64 = 1e-4;
            for (0..n_iters) |_| {
                var any_acc = false;
                for (0..k_m) |mod_i| {
                    const row_acc = try polishSingleRow(
                        mod_i,
                        dset,
                        tf_bank,
                        slabs_slice,
                        k_m,
                        d_m,
                        n1d,
                        npw,
                        nlin,
                        n_rlin,
                        nrow,
                        neq,
                        nf,
                        g_cur,
                        h_cur,
                        alpha_cur,
                        beta_cur,
                        diff_cur,
                        conf_cur,
                        gscale_cur.*,
                        active_g,
                        active_h,
                        lnz_soa,
                        dphi_1d,
                        dphi_pw,
                        dphi_man,
                        hess_m,
                        conf_m,
                        b_w,
                        eq_w,
                        has_gscale,
                        cp_soa,
                        cq_soa,
                        mpp,
                        mpd,
                        mppln,
                        mpdln,
                        alin,
                        rvec,
                        rgram,
                        rrhs,
                        row_j,
                        row_cur,
                        rxi,
                        sr3ws,
                        gcand,
                        hcand,
                        acand,
                        bcand,
                        dcand,
                        ccand,
                        &cur_p_obj,
                        damp,
                        p_cfg,
                    );
                    if (row_acc) any_acc = true;
                }
                if (any_acc) {
                    try polishRatesIfImproved(dset, cp_soa, cq_soa, neq, k_m, nlin, gcol, ndiff, nconf, has_gscale, alin, b_w, rvec, lgram, ll, lrhs, ly, lsol, nnls_act, nnls_gsub, g_cur, h_cur, alpha_cur, beta_cur, diff_cur, conf_cur, gscale_cur, acand, bcand, dcand, ccand, &cur_p_obj, p_cfg);
                    damp = @max(damp * 0.5, 1e-7);
                } else {
                    damp *= 4.0;
                    if (damp > 1e3) break;
                }
            }
            return cur_p_obj;
        }
    };

    var est_gscale: f64 = if (has_growth and !learn_gscale) 1.0 else 0.0;

    // Initial VarPro NNLS solve for (alpha, beta, D_diag, conf_rate, [gamma_growth]) at g=0
    _ = Helper.buildMomentsAndEval(ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, model.g_matrix, model.h_matrix, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, growth_slab, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, model.alpha, model.beta, est_diff_vec, model.conf_rate, est_gscale, cfg, false);
    try Helper.solveNNLSRates(ds, cell_p_soa, cell_q_soa, n_eq, k_mod, n_lin, a_lin, b_weak, lin_gram, lin_l, lin_rhs, lin_y, lin_sol, nnls_active, nnls_g_sub, model.alpha, model.beta, est_diff_vec, model.conf_rate, &est_gscale, cfg.learn_diffusion, cfg.learn_confinement, cfg.diff_reg, cfg.hom_reg, learn_gscale);

    // Escape the alpha == 0 saddle when bimodal/bifurcating snapshots fool g=0 constant-production NNLS
    for (0..k_mod) |i| {
        if (model.alpha[i] < 0.05) {
            model.alpha[i] = 1.0;
            model.beta[i] = @max(model.beta[i], 1.0);
        }
    }

    var cur_obj = Helper.buildMomentsAndEval(ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, model.g_matrix, model.h_matrix, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, growth_slab, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, model.alpha, model.beta, est_diff_vec, model.conf_rate, est_gscale, cfg, true);

    var best_obj = cur_obj;
    @memcpy(g_best, model.g_matrix);
    @memcpy(h_best, model.h_matrix);
    @memcpy(alpha_best, model.alpha);
    @memcpy(beta_best, model.beta);
    @memcpy(best_diff_vec, est_diff_vec);
    @memcpy(best_conf_vec, model.conf_rate);
    var best_gscale_est = est_gscale;

    var damping = cfg.lm_damping;
    var actual_iters: usize = 0;

    if (use_joint_stage1) {
        const sr3_opt = SR3Optimizer.init(allocator, n_eq, n_joint, 1, cfg.kappa, cfg.lambda_l1, .L1);
        for (0..cfg.outer_iters) |iter| {
            actual_iters = iter + 1;

            Helper.buildJointNormalEqsSparse(
                slab_list,
                bank,
                n_funcs,
                k_mod,
                d_dim,
                n_1d_funcs,
                n_lin,
                n_exp_g,
                n_joint,
                n_eq,
                growth_col_idx,
                learn_gscale,
                eq_weights,
                a_lin,
                res_vec,
                model.alpha,
                model.beta,
                est_diff_vec,
                model.conf_rate,
                est_gscale,
                model.g_matrix,
                model.h_matrix,
                mp_prod_ln,
                mp_deg_ln,
                damping,
                cfg,
                joint_j_row,
                joint_cur_buf,
                nz_cols,
                nz_vals,
                j_t_j,
                j_t_r,
            );

            _ = try sr3_opt.fitWithWorkspace(&sr3_joint_ws.?, j_t_j, j_t_r, joint_w, joint_xi, unpenalized, cfg.sr3_iters, cfg.sr3_tol);

            // Backtracking line search along joint direction
            var accepted = false;
            var step_alpha: f64 = 1.0;
            for (0..8) |_| {
                for (0..k_mod) |i| {
                    alpha_cand[i] = @max((1.0 - step_alpha) * model.alpha[i] + step_alpha * joint_xi[i], 0.0);
                    beta_cand[i] = @max((1.0 - step_alpha) * model.beta[i] + step_alpha * joint_xi[k_mod + i], 0.0);
                    diff_cand[i] = if (cfg.learn_diffusion) @max((1.0 - step_alpha) * est_diff_vec[i] + step_alpha * joint_xi[2 * k_mod + i], 0.0) else 0.0;
                    conf_cand[i] = if (n_conf_cols > 0) @max((1.0 - step_alpha) * model.conf_rate[i] + step_alpha * joint_xi[2 * k_mod + n_diff_cols + i], 0.0) else 0.0;
                }
                var gscale_cand = if (learn_gscale) @max((1.0 - step_alpha) * est_gscale + step_alpha * joint_xi[growth_col_idx], 0.0) else est_gscale;

                for (0..n_exp_g) |idx| {
                    const target_val = Helper.clampGOrder(idx, joint_xi[n_lin + idx], d_dim, cfg);
                    const blended = (1.0 - step_alpha) * model.g_matrix[idx] + step_alpha * target_val;
                    g_cand[idx] = if (step_alpha == 1.0 and target_val == 0.0) 0.0 else blended;
                }
                Helper.projectPosRowSum(g_cand, k_mod, d_dim, cfg);
                if (cfg.learn_h_orders) {
                    for (0..n_exp_g) |idx| {
                        const target_val = math.clamp(joint_xi[n_lin + n_exp_g + idx], -cfg.max_order, cfg.max_order);
                        const blended = (1.0 - step_alpha) * model.h_matrix[idx] + step_alpha * target_val;
                        h_cand[idx] = if (step_alpha == 1.0 and target_val == 0.0) 0.0 else blended;
                    }
                } else {
                    @memcpy(h_cand, model.h_matrix);
                }

                _ = Helper.buildMomentsAndEval(ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, g_cand, h_cand, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, growth_slab, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, alpha_cand, beta_cand, diff_cand, conf_cand, gscale_cand, cfg, false);
                try Helper.solveNNLSRates(ds, cell_p_soa, cell_q_soa, n_eq, k_mod, n_lin, a_lin, b_weak, lin_gram, lin_l, lin_rhs, lin_y, lin_sol, nnls_active, nnls_g_sub, alpha_cand, beta_cand, diff_cand, conf_cand, &gscale_cand, cfg.learn_diffusion, cfg.learn_confinement, cfg.diff_reg, cfg.hom_reg, learn_gscale);
                const cand_obj = Helper.buildMomentsAndEval(ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, g_cand, h_cand, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, growth_slab, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, alpha_cand, beta_cand, diff_cand, conf_cand, gscale_cand, cfg, false);

                if (cand_obj < cur_obj) {
                    @memcpy(model.g_matrix, g_cand);
                    @memcpy(model.h_matrix, h_cand);
                    @memcpy(model.alpha, alpha_cand);
                    @memcpy(model.beta, beta_cand);
                    @memcpy(est_diff_vec, diff_cand);
                    @memcpy(model.conf_rate, conf_cand);
                    est_gscale = gscale_cand;

                    cur_obj = Helper.buildMomentsAndEval(ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, model.g_matrix, model.h_matrix, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, growth_slab, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, model.alpha, model.beta, est_diff_vec, model.conf_rate, est_gscale, cfg, true);
                    accepted = true;
                    damping = @max(damping * 0.5, 1e-6);

                    if (cur_obj < best_obj) {
                        best_obj = cur_obj;
                        @memcpy(g_best, model.g_matrix);
                        @memcpy(h_best, model.h_matrix);
                        @memcpy(alpha_best, model.alpha);
                        @memcpy(beta_best, model.beta);
                        @memcpy(best_diff_vec, est_diff_vec);
                        @memcpy(best_conf_vec, model.conf_rate);
                        best_gscale_est = est_gscale;
                    }
                    break;
                }
                step_alpha *= 0.5;
            }

            if (!accepted) {
                damping *= 4.0;
                if (damping > 1e4) break;
            }
        }
    } else {
        // Large-K Sparse Row-Decoupled Gauss-Newton + SR3 Stage 1: O(K * (4+D)^3) time & O((4+D)^2) memory
        var active_f_sum: usize = 0;
        for (0..k_mod) |mi| {
            for (bank.items) |tf| {
                if (tf.touchesModule(mi)) active_f_sum += 1;
            }
        }
        const n_row_active_eq = @max((slab_list.len * active_f_sum) / @max(k_mod, 1), 1);
        var row_eval_cfg = cfg;
        row_eval_cfg.lambda_l1 = cfg.lambda_l1 * (@as(f64, @floatFromInt(n_row_active_eq)) / @as(f64, @floatFromInt(@max(n_eq, 1))));
        row_eval_cfg.lambda_l2 = cfg.lambda_l2 * (@as(f64, @floatFromInt(n_row_active_eq)) / @as(f64, @floatFromInt(@max(n_eq, 1))));
        cur_obj = Helper.buildMomentsAndEval(ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, model.g_matrix, model.h_matrix, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, growth_slab, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, model.alpha, model.beta, est_diff_vec, model.conf_rate, est_gscale, row_eval_cfg, true);
        best_obj = cur_obj;
        for (0..cfg.outer_iters) |iter| {
            actual_iters = iter + 1;
            var any_acc = false;
            for (0..k_mod) |mod_i| {
                Helper.buildRowNormalEqs(
                    mod_i,
                    slab_list,
                    bank,
                    n_funcs,
                    k_mod,
                    d_dim,
                    n_lin,
                    n_row_lin,
                    n_row,
                    n_eq,
                    eq_weights,
                    a_lin,
                    res_vec,
                    model.alpha,
                    model.beta,
                    est_diff_vec,
                    model.conf_rate,
                    model.g_matrix,
                    model.h_matrix,
                    mp_prod_ln,
                    mp_deg_ln,
                    null,
                    null,
                    damping,
                    cfg,
                    row_j_buf,
                    row_cur_buf,
                    row_gram,
                    row_rhs,
                );
                var diag_sum: f64 = 0.0;
                for (n_row_lin..n_row) |p| diag_sum += row_gram[p * n_row + p];
                const mean_diag = diag_sum / @as(f64, @floatFromInt(@max(n_row - n_row_lin, 1)));
                const kappa_row = math.clamp(mean_diag * 2.0, 1e-4, cfg.kappa);
                const sr3_row_opt = SR3Optimizer.init(allocator, n_row_active_eq, n_row, 1, kappa_row, cfg.lambda_l1, .L1);
                _ = try sr3_row_opt.fitWithWorkspace(&sr3_row_ws, row_gram, row_rhs, row_w, row_xi, row_unpenalized, cfg.sr3_iters, cfg.sr3_tol);

                @memcpy(g_cand, model.g_matrix);
                @memcpy(h_cand, model.h_matrix);
                @memcpy(alpha_cand, model.alpha);
                @memcpy(beta_cand, model.beta);
                @memcpy(diff_cand, est_diff_vec);
                @memcpy(conf_cand, model.conf_rate);

                const off = mod_i * d_dim;
                var row_acc = false;
                var step_a: f64 = 1.0;
                for (0..6) |_| {
                    var rc: usize = 0;
                    alpha_cand[mod_i] = @max((1.0 - step_a) * model.alpha[mod_i] + step_a * row_xi[rc], 0.0);
                    rc += 1;
                    beta_cand[mod_i] = @max((1.0 - step_a) * model.beta[mod_i] + step_a * row_xi[rc], 0.0);
                    rc += 1;
                    if (n_diff_cols > 0) {
                        diff_cand[mod_i] = @max((1.0 - step_a) * est_diff_vec[mod_i] + step_a * row_xi[rc], 0.0);
                        rc += 1;
                    }
                    if (n_conf_cols > 0) {
                        conf_cand[mod_i] = @max((1.0 - step_a) * model.conf_rate[mod_i] + step_a * row_xi[rc], 0.0);
                        rc += 1;
                    }
                    for (0..d_dim) |j| {
                        const tv = Helper.clampGOrder(off + j, row_xi[rc + j], d_dim, cfg);
                        const bl = (1.0 - step_a) * model.g_matrix[off + j] + step_a * tv;
                        g_cand[off + j] = if (step_a == 1.0 and tv == 0.0) 0.0 else bl;
                    }
                    Helper.projectPosRowSum(g_cand, k_mod, d_dim, cfg);
                    if (cfg.learn_h_orders) {
                        for (0..d_dim) |j| {
                            const tv = math.clamp(row_xi[rc + d_dim + j], -cfg.max_order, cfg.max_order);
                            const bl = (1.0 - step_a) * model.h_matrix[off + j] + step_a * tv;
                            h_cand[off + j] = if (step_a == 1.0 and tv == 0.0) 0.0 else bl;
                        }
                    }
                    const cobj = Helper.updateSingleModuleAndEval(mod_i, ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, g_cand, h_cand, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, alpha_cand, beta_cand, diff_cand, conf_cand, est_gscale, row_eval_cfg, false);
                    if (cobj < cur_obj) {
                        @memcpy(model.g_matrix[off .. off + d_dim], g_cand[off .. off + d_dim]);
                        @memcpy(model.h_matrix[off .. off + d_dim], h_cand[off .. off + d_dim]);
                        model.alpha[mod_i] = alpha_cand[mod_i];
                        model.beta[mod_i] = beta_cand[mod_i];
                        est_diff_vec[mod_i] = diff_cand[mod_i];
                        model.conf_rate[mod_i] = conf_cand[mod_i];
                        cur_obj = Helper.updateSingleModuleAndEval(mod_i, ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, model.g_matrix, model.h_matrix, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, model.alpha, model.beta, est_diff_vec, model.conf_rate, est_gscale, row_eval_cfg, true);
                        row_acc = true;
                        any_acc = true;
                        break;
                    }
                    step_a *= 0.5;
                }
                if (!row_acc) {
                    _ = Helper.updateSingleModuleAndEval(mod_i, ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, model.g_matrix, model.h_matrix, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, model.alpha, model.beta, est_diff_vec, model.conf_rate, est_gscale, row_eval_cfg, true);
                }
            }

            if (any_acc) {
                try Helper.polishRatesIfImproved(ds, cell_p_soa, cell_q_soa, n_eq, k_mod, n_lin, growth_col_idx, n_diff_cols, n_conf_cols, learn_gscale, a_lin, b_weak, res_vec, lin_gram, lin_l, lin_rhs, lin_y, lin_sol, nnls_active, nnls_g_sub, model.g_matrix, model.h_matrix, model.alpha, model.beta, est_diff_vec, model.conf_rate, &est_gscale, alpha_cand, beta_cand, diff_cand, conf_cand, &cur_obj, row_eval_cfg);
                damping = @max(damping * 0.5, 1e-6);
                if (cur_obj < best_obj) {
                    best_obj = cur_obj;
                    @memcpy(g_best, model.g_matrix);
                    @memcpy(h_best, model.h_matrix);
                    @memcpy(alpha_best, model.alpha);
                    @memcpy(beta_best, model.beta);
                    @memcpy(best_diff_vec, est_diff_vec);
                    @memcpy(best_conf_vec, model.conf_rate);
                    best_gscale_est = est_gscale;
                }
            } else {
                damping *= 4.0;
                if (damping > 1e4) break;
            }
        }
    }

    @memcpy(model.g_matrix, g_best);
    @memcpy(model.h_matrix, h_best);
    @memcpy(model.alpha, alpha_best);
    @memcpy(model.beta, beta_best);
    @memcpy(est_diff_vec, best_diff_vec);
    @memcpy(model.conf_rate, best_conf_vec);
    est_gscale = best_gscale_est;

    // Stage 2: Support-Debiased Row-Decoupled Gauss-Newton Polish + Minimum-BIC Backward Parsimony Pruning
    if (cfg.polish_iters > 0) {
        for (0..n_exp_g) |idx| {
            if (@abs(model.g_matrix[idx]) < cfg.prune_tol) model.g_matrix[idx] = 0.0;
        }
        if (cfg.learn_h_orders) {
            for (0..n_exp_g) |idx| {
                if (@abs(model.h_matrix[idx]) < cfg.prune_tol) model.h_matrix[idx] = 0.0;
            }
        }

        const active_g = try allocator.alloc(bool, n_exp_g);
        defer allocator.free(active_g);
        const active_h = try allocator.alloc(bool, n_exp_g);
        defer allocator.free(active_h);
        for (0..n_exp_g) |idx| active_g[idx] = (model.g_matrix[idx] != 0.0);
        for (0..n_exp_g) |idx| active_h[idx] = if (cfg.learn_h_orders) (model.h_matrix[idx] != 0.0) else false;

        var pol_obj = try Helper.runPolishLoop(
            ds,
            bank,
            slab_list,
            k_mod,
            d_dim,
            n_1d_funcs,
            n_pw_funcs,
            n_lin,
            n_row_lin,
            n_row,
            n_eq,
            n_funcs,
            model.g_matrix,
            model.h_matrix,
            model.alpha,
            model.beta,
            est_diff_vec,
            model.conf_rate,
            &est_gscale,
            active_g,
            active_h,
            ln_z_soa,
            dphi_1d_soa,
            dphi_pw_soa,
            dphi_man_soa,
            hess_diag_means,
            conf_means,
            b_weak,
            eq_weights,
            growth_slab,
            learn_gscale,
            cell_p_soa,
            cell_q_soa,
            mp_prod,
            mp_deg,
            mp_prod_ln,
            mp_deg_ln,
            a_lin,
            lin_gram,
            lin_l,
            lin_rhs,
            lin_y,
            lin_sol,
            nnls_active,
            nnls_g_sub,
            res_vec,
            row_gram,
            row_rhs,
            row_j_buf,
            row_cur_buf,
            row_xi,
            &sr3_row_ws,
            g_cand,
            h_cand,
            alpha_cand,
            beta_cand,
            diff_cand,
            conf_cand,
            cfg,
            cfg.polish_iters,
        );

        const g_save = try allocator.alloc(f64, n_exp_g);
        defer allocator.free(g_save);
        const h_save = try allocator.alloc(f64, n_exp_g);
        defer allocator.free(h_save);
        const a_save = try allocator.alloc(f64, k_mod);
        defer allocator.free(a_save);
        const b_save = try allocator.alloc(f64, k_mod);
        defer allocator.free(b_save);
        const d_save = try allocator.alloc(f64, k_mod);
        defer allocator.free(d_save);
        const c_save = try allocator.alloc(f64, k_mod);
        defer allocator.free(c_save);
        const g_best_drop = try allocator.alloc(f64, n_exp_g);
        defer allocator.free(g_best_drop);
        const h_best_drop = try allocator.alloc(f64, n_exp_g);
        defer allocator.free(h_best_drop);
        const a_best_drop = try allocator.alloc(f64, k_mod);
        defer allocator.free(a_best_drop);
        const b_best_drop = try allocator.alloc(f64, k_mod);
        defer allocator.free(b_best_drop);
        const d_best_drop = try allocator.alloc(f64, k_mod);
        defer allocator.free(d_best_drop);
        const c_best_drop = try allocator.alloc(f64, k_mod);
        defer allocator.free(c_best_drop);

        // Greedy minimum-BIC backward edge pruning: evaluates dropping each candidate edge (< 0.50)
        // using module-local touched equation SSE so larger K networks do not dilute BIC.
        var p_cfg = cfg;
        p_cfg.lambda_l1 = 0.0;
        for (0..n_exp_g) |_| {
            var best_drop_idx: ?usize = null;
            var best_drop_ratio: f64 = 1.0;
            var best_drop_gscale: f64 = est_gscale;

            for (0..n_exp_g) |cand_drop| {
                if (!active_g[cand_drop] or @abs(model.g_matrix[cand_drop]) >= 0.50) continue;
                const mod_i = cand_drop / d_dim;
                var base_row_sse: f64 = 0.0;
                var row_cnt: usize = 0;
                for (0..n_funcs) |l| {
                    if (!bank.items[l].touchesModule(mod_i)) continue;
                    for (0..n_slabs) |s| {
                        const rv = res_vec[s * n_funcs + l];
                        base_row_sse += rv * rv;
                        row_cnt += 1;
                    }
                }
                const row_cnt_f = @as(f64, @floatFromInt(@max(row_cnt, 2)));
                const row_bic = @exp(2.0 * @log(row_cnt_f) / row_cnt_f);

                @memcpy(g_save, model.g_matrix);
                @memcpy(h_save, model.h_matrix);
                @memcpy(a_save, model.alpha);
                @memcpy(b_save, model.beta);
                @memcpy(d_save, est_diff_vec);
                @memcpy(c_save, model.conf_rate);
                var gscale_save = est_gscale;

                g_save[cand_drop] = 0.0;
                active_g[cand_drop] = false;

                var drop_obj = Helper.updateSingleModuleAndEval(mod_i, ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, g_save, h_save, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, a_save, b_save, d_save, c_save, gscale_save, p_cfg, true);
                try Helper.polishRatesIfImproved(ds, cell_p_soa, cell_q_soa, n_eq, k_mod, n_lin, growth_col_idx, n_diff_cols, n_conf_cols, learn_gscale, a_lin, b_weak, res_vec, lin_gram, lin_l, lin_rhs, lin_y, lin_sol, nnls_active, nnls_g_sub, g_save, h_save, a_save, b_save, d_save, c_save, &gscale_save, alpha_cand, beta_cand, diff_cand, conf_cand, &drop_obj, p_cfg);

                var mod_damp: f64 = 1e-4;
                var mod_changed = false;
                for (0..10) |_| {
                    const acc = try Helper.polishSingleRow(mod_i, ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, n_lin, n_row_lin, n_row, n_eq, n_funcs, g_save, h_save, a_save, b_save, d_save, c_save, gscale_save, active_g, active_h, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, row_gram, row_rhs, row_j_buf, row_cur_buf, row_xi, &sr3_row_ws, g_cand, h_cand, alpha_cand, beta_cand, diff_cand, conf_cand, &drop_obj, mod_damp, p_cfg);
                    if (acc) {
                        mod_changed = true;
                        mod_damp = @max(mod_damp * 0.5, 1e-7);
                    } else {
                        mod_damp *= 4.0;
                        if (mod_damp > 1e3) break;
                    }
                }
                if (mod_changed) {
                    try Helper.polishRatesIfImproved(ds, cell_p_soa, cell_q_soa, n_eq, k_mod, n_lin, growth_col_idx, n_diff_cols, n_conf_cols, learn_gscale, a_lin, b_weak, res_vec, lin_gram, lin_l, lin_rhs, lin_y, lin_sol, nnls_active, nnls_g_sub, g_save, h_save, a_save, b_save, d_save, c_save, &gscale_save, alpha_cand, beta_cand, diff_cand, conf_cand, &drop_obj, p_cfg);
                }

                var drop_row_sse: f64 = 0.0;
                for (0..n_funcs) |l| {
                    if (!bank.items[l].touchesModule(mod_i)) continue;
                    for (0..n_slabs) |s| {
                        const rv = res_vec[s * n_funcs + l];
                        drop_row_sse += rv * rv;
                    }
                }
                const ratio = drop_row_sse / (@max(base_row_sse, 1e-18) * row_bic);

                // Restore module `mod_i` cached moments and residuals to current baseline
                _ = Helper.updateSingleModuleAndEval(mod_i, ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, model.g_matrix, model.h_matrix, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, model.alpha, model.beta, est_diff_vec, model.conf_rate, est_gscale, p_cfg, true);
                active_g[cand_drop] = true;

                if (ratio <= 1.0 and ratio < best_drop_ratio) {
                    best_drop_ratio = ratio;
                    best_drop_idx = cand_drop;
                    @memcpy(g_best_drop, g_save);
                    @memcpy(h_best_drop, h_save);
                    @memcpy(a_best_drop, a_save);
                    @memcpy(b_best_drop, b_save);
                    @memcpy(d_best_drop, d_save);
                    @memcpy(c_best_drop, c_save);
                    best_drop_gscale = gscale_save;
                }
            }

            const chosen_drop = best_drop_idx orelse break;
            active_g[chosen_drop] = false;
            @memcpy(model.g_matrix, g_best_drop);
            @memcpy(model.h_matrix, h_best_drop);
            @memcpy(model.alpha, a_best_drop);
            @memcpy(model.beta, b_best_drop);
            @memcpy(est_diff_vec, d_best_drop);
            @memcpy(model.conf_rate, c_best_drop);
            est_gscale = best_drop_gscale;
            const chosen_mod = chosen_drop / d_dim;
            pol_obj = Helper.updateSingleModuleAndEval(chosen_mod, ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, model.g_matrix, model.h_matrix, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, model.alpha, model.beta, est_diff_vec, model.conf_rate, est_gscale, p_cfg, true);
        }
        @memcpy(best_diff_vec, est_diff_vec);
        @memcpy(best_conf_vec, model.conf_rate);
        best_gscale_est = est_gscale;
    }

    _ = Helper.buildMomentsAndEval(ds, bank, slab_list, k_mod, d_dim, n_1d_funcs, n_pw_funcs, model.g_matrix, model.h_matrix, ln_z_soa, dphi_1d_soa, dphi_pw_soa, dphi_man_soa, hess_diag_means, conf_means, b_weak, eq_weights, growth_slab, learn_gscale, cell_p_soa, cell_q_soa, mp_prod, mp_deg, mp_prod_ln, mp_deg_ln, a_lin, res_vec, model.alpha, model.beta, best_diff_vec, model.conf_rate, best_gscale_est, cfg, false);

    var norm_mse_sum: f64 = 0.0;
    var raw_mse_sum: f64 = 0.0;
    for (0..n_eq) |r| {
        const rv = res_vec[r];
        norm_mse_sum += rv * rv;
        const unscaled_rv = rv / eq_weights[r];
        raw_mse_sum += unscaled_rv * unscaled_rv;
    }

    var diff_mean: f64 = 0.0;
    var diff_buf: [64]f64 = .{0.0} ** 64;
    const cap_diff = @min(k_mod, 64);
    if (cfg.learn_diffusion) {
        for (0..k_mod) |i| {
            diff_mean += best_diff_vec[i];
            if (i < cap_diff) diff_buf[i] = best_diff_vec[i];
        }
        diff_mean /= @as(f64, @floatFromInt(k_mod));
    }

    return WeakDiscoveryMetrics{
        .weak_residual_rmse = math.sqrt(raw_mse_sum / @as(f64, @floatFromInt(n_eq))),
        .normalized_rmse = math.sqrt(norm_mse_sum / @as(f64, @floatFromInt(n_eq))),
        .estimated_diffusion = diff_mean,
        .diffusion_per_module = diff_buf,
        .num_diff_modules = cap_diff,
        .estimated_growth_scale = best_gscale_est,
        .iterations = actual_iters,
        };
}

/// Computes exact mean 1D Wasserstein-1 distance between predicted and observed cell clouds across modules `0..k_mod`.
pub fn computeCloudW1(pred: []const f64, true_s: []const f64, n_pred: usize, n_true: usize, d_dim: usize, k_mod: usize, alloc: std.mem.Allocator) !f64 {
    const a_buf = try alloc.alloc(f64, n_pred);
    defer alloc.free(a_buf);
    const b_buf = try alloc.alloc(f64, n_true);
    defer alloc.free(b_buf);

    var w1_sum: f64 = 0.0;
    for (0..k_mod) |j| {
        for (0..n_pred) |c| a_buf[c] = pred[c * d_dim + j];
        for (0..n_true) |c| b_buf[c] = true_s[c * d_dim + j];
        std.mem.sort(f64, a_buf, {}, comptime std.sort.asc(f64));
        std.mem.sort(f64, b_buf, {}, comptime std.sort.asc(f64));

        const q_n = @max(@max(n_pred, n_true), 256);
        var acc: f64 = 0.0;
        for (0..q_n) |q| {
            const u = (@as(f64, @floatFromInt(q)) + 0.5) / @as(f64, @floatFromInt(q_n));
            const ia = @min(@as(usize, @intFromFloat(u * @as(f64, @floatFromInt(n_pred)))), n_pred - 1);
            const ib = @min(@as(usize, @intFromFloat(u * @as(f64, @floatFromInt(n_true)))), n_true - 1);
            acc += @abs(a_buf[ia] - b_buf[ib]);
        }
        w1_sum += acc / @as(f64, @floatFromInt(q_n));
    }
    return w1_sum / @as(f64, @floatFromInt(k_mod));
}

pub fn mapAdaptedTime(t: f64, t0: f64, adapt_rate: f64) f64 {
    if (adapt_rate <= 0.0) return t;
    return t0 + @log(1.0 + adapt_rate * @max(t - t0, 0.0)) / adapt_rate;
}

pub fn adaptedForwardSpan(t_ic: f64, dt_fwd: f64, t0: f64, adapt_rate: f64) f64 {
    if (adapt_rate <= 0.0) return dt_fwd;
    return mapAdaptedTime(t_ic + dt_fwd, t0, adapt_rate) - mapAdaptedTime(t_ic, t0, adapt_rate);
}

pub const AdaptiveWeakResult = struct {
    metrics: WeakDiscoveryMetrics,
    selected_adapt_rate: f64,
    num_1d_funcs: usize,
    num_manifold_funcs: usize,
};

/// Fits the S-system with dynamic landmark test bank sizing, under-determined M=2 ridge stabilization,
/// and strictly internal held-out timepoint CV (t_0..t_{M-2} -> t_{M-1}) for receptor adaptation.
pub fn discoverWeakFormAdaptive(
    allocator: std.mem.Allocator,
    model: *SSystem,
    ds: *const SnapshotDataset,
    n_1d_opt: ?usize,
    n_manifold_opt: ?usize,
    base_cfg: WeakDiscoveryConfig,
    enable_adapt_cv: bool,
) !AdaptiveWeakResult {
    const m_tp = ds.num_timepoints;
    const k_mod = model.num_modules;
    const d_dim = model.total_dim;
    var eff_cfg = base_cfg;

    // Single-slab M=2 timecourses lack curvature info: apply biological ridge + diffusion damping
    // to prevent singular negative power-law (0 + floor)^(-1.3) and variance blowup in forward rollout.
    if (m_tp <= 2) {
        eff_cfg.lambda_l2 = @max(eff_cfg.lambda_l2, 0.03);
        eff_cfg.diff_reg = @max(eff_cfg.diff_reg, 8.0);
    }

    var best_r: f64 = 0.0;
    if (enable_adapt_cv and m_tp >= 4) {
        const sub_m = m_tp - 1;
        const val_cells = ds.cell_counts[sub_m];
        const val_slice = ds.states[ds.cell_offsets[sub_m] * d_dim .. ds.cell_offsets[m_tp] * d_dim];
        const ic_m = sub_m - 1;
        const ic_cells = ds.cell_counts[ic_m];
        const ic_slice = ds.states[ds.cell_offsets[ic_m] * d_dim .. ds.cell_offsets[sub_m] * d_dim];
        const sub_total = ds.cell_offsets[sub_m];
        const sub_gr = if (ds.growth_rates) |gr| gr[0..sub_total] else null;

        const tau_buf = try allocator.alloc(f64, sub_m);
        defer allocator.free(tau_buf);
        const pred_soa = try allocator.alloc(f64, d_dim * ic_cells);
        defer allocator.free(pred_soa);
        const pred_aos = try allocator.alloc(f64, ic_cells * d_dim);
        defer allocator.free(pred_aos);

        var cv_model = try SSystem.initRegularized(allocator, k_mod, model.num_anchors, model.reg_floor);
        defer cv_model.deinit();

        const r_cands = [_]f64{ 0.0, 0.5, 1.5 };
        var w1_clock: f64 = math.inf(f64);
        var best_w1: f64 = math.inf(f64);
        const t0 = ds.times[0];

        for (r_cands, 0..) |r_ad, r_idx| {
            for (0..sub_m) |m| tau_buf[m] = mapAdaptedTime(ds.times[m], t0, r_ad);
            var sub_ds = try SnapshotDataset.initWithGrowth(allocator, tau_buf, ds.cell_counts[0..sub_m], ds.states[0 .. sub_total * d_dim], sub_gr, d_dim);
            defer sub_ds.deinit();
            var sub_bank = try TestFunctionBank.buildAdaptiveFromDataset(allocator, &sub_ds, k_mod, n_1d_opt, n_manifold_opt);
            defer sub_bank.deinit();

            @memset(cv_model.g_matrix, 0.0);
            @memset(cv_model.h_matrix, 0.0);
            for (0..k_mod) |i| {
                cv_model.alpha[i] = 1.0;
                cv_model.beta[i] = 1.0;
                cv_model.h_matrix[i * d_dim + i] = 1.0;
            }
            const cv_met = try discoverWeakFormSSystem(allocator, &cv_model, &sub_ds, &sub_bank, eff_cfg);

            for (0..ic_cells) |c| {
                for (0..d_dim) |j| pred_soa[j * ic_cells + c] = ic_slice[c * d_dim + j];
            }
            const dt_val = adaptedForwardSpan(ds.times[ic_m], ds.times[sub_m] - ds.times[ic_m], t0, r_ad);
            const n_steps: usize = @max(@as(usize, @intFromFloat(@round(dt_val / 0.02))), 1);
            try integrator.propagateSSystemSoA(allocator, &cv_model, pred_soa, ic_cells, dt_val / @as(f64, @floatFromInt(n_steps)), n_steps, cv_met.diffusion_per_module[0..@min(k_mod, 64)], 42, true);
            for (0..ic_cells) |c| {
                for (0..d_dim) |j| pred_aos[c * d_dim + j] = pred_soa[j * ic_cells + c];
            }
            const w1 = try computeCloudW1(pred_aos, val_slice, ic_cells, val_cells, d_dim, k_mod, allocator);
            if (r_idx == 0) {
                w1_clock = w1;
                best_w1 = w1;
                best_r = 0.0;
            } else if (w1 < 0.90 * w1_clock and w1 < best_w1) {
                best_w1 = w1;
                best_r = r_ad;
            }
        }
    }

    const full_tau = try allocator.alloc(f64, m_tp);
    defer allocator.free(full_tau);
    for (0..m_tp) |m| full_tau[m] = mapAdaptedTime(ds.times[m], ds.times[0], best_r);
    var full_ds = try SnapshotDataset.initWithGrowth(allocator, full_tau, ds.cell_counts, ds.states, ds.growth_rates, d_dim);
    defer full_ds.deinit();
    var full_bank = try TestFunctionBank.buildAdaptiveFromDataset(allocator, &full_ds, k_mod, n_1d_opt, n_manifold_opt);
    defer full_bank.deinit();

    var n_1d_cnt: usize = 0;
    for (full_bank.items) |tf| {
        if (tf.kind == .Coordinate1D) n_1d_cnt += 1 else break;
    }
    const met = try discoverWeakFormSSystem(allocator, model, &full_ds, &full_bank, eff_cfg);
    return AdaptiveWeakResult{
        .metrics = met,
        .selected_adapt_rate = best_r,
        .num_1d_funcs = n_1d_cnt,
        .num_manifold_funcs = full_bank.items.len - n_1d_cnt,
    };
}
