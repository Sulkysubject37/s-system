const std = @import("std");
const math = std.math;

const Vec4 = @Vector(4, f64);
const STACK_SCRATCH_CAP: usize = 256;

/// S-System configuration and model parameters for coarse-grained biological dynamics.
/// Formulated under Biochemical Systems Theory (Savageau 1969, Voit 2000):
///   dx_i/dt = alpha_i * prod_{j=1}^{N} (z_{j,eff})^{g_{ij}} - beta_i * prod_{j=1}^{N} (z_{j,eff})^{h_{ij}}
///
/// When `reg_floor > 0`, `z_{j,eff} = max(z_j, 0) + reg_floor`, preventing `0^(-|g|)` explosions
/// on zero-inflated / dropout single-cell measurements while preserving smooth elasticity behavior.
/// When `reg_floor == 0`, strict positive clamping `clamp(z_j, 1e-12, 1e12)` is applied.
pub const SSystem = struct {
    num_modules: usize, // K macroscopic modules
    num_anchors: usize, // P microscopic anchors
    total_dim: usize, // K + P

    reg_floor: f64, // Shifted dropout regularization floor (>= 0.0)
    alpha: []f64, // Production rate constants [K]
    beta: []f64, // Degradation/Clearance rate constants [K]
    g_matrix: []f64, // Production kinetic orders [K x total_dim] (flattened row-major)
    h_matrix: []f64, // Degradation kinetic orders [K x total_dim] (flattened row-major)
    conf_rate: []f64, // Optional Port-Hamiltonian quartic confining rate [K] (>= 0.0)
    conf_center: []f64, // Landscape equilibrium center [K]
    conf_scale: []f64, // Landscape normalizing width [K] (> 0.0)

    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, num_modules: usize, num_anchors: usize) !SSystem {
        return initRegularized(allocator, num_modules, num_anchors, 0.0);
    }

    pub fn initRegularized(
        allocator: std.mem.Allocator,
        num_modules: usize,
        num_anchors: usize,
        reg_floor: f64,
    ) !SSystem {
        if (reg_floor < 0.0) return error.InvalidRegularizationFloor;
        const total_dim = num_modules + num_anchors;
        const mat_size = num_modules * total_dim;

        const alpha = try allocator.alloc(f64, num_modules);
        errdefer allocator.free(alpha);
        const beta = try allocator.alloc(f64, num_modules);
        errdefer allocator.free(beta);
        const g_matrix = try allocator.alloc(f64, mat_size);
        errdefer allocator.free(g_matrix);
        const h_matrix = try allocator.alloc(f64, mat_size);
        errdefer allocator.free(h_matrix);
        const conf_rate = try allocator.alloc(f64, num_modules);
        errdefer allocator.free(conf_rate);
        const conf_center = try allocator.alloc(f64, num_modules);
        errdefer allocator.free(conf_center);
        const conf_scale = try allocator.alloc(f64, num_modules);
        errdefer allocator.free(conf_scale);

        @memset(alpha, 1.0);
        @memset(beta, 1.0);
        @memset(g_matrix, 0.0);
        @memset(h_matrix, 0.0);
        @memset(conf_rate, 0.0);
        @memset(conf_center, 0.0);
        @memset(conf_scale, 1.0);

        return SSystem{
            .num_modules = num_modules,
            .num_anchors = num_anchors,
            .total_dim = total_dim,
            .reg_floor = reg_floor,
            .alpha = alpha,
            .beta = beta,
            .g_matrix = g_matrix,
            .h_matrix = h_matrix,
            .conf_rate = conf_rate,
            .conf_center = conf_center,
            .conf_scale = conf_scale,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *SSystem) void {
        self.allocator.free(self.alpha);
        self.allocator.free(self.beta);
        self.allocator.free(self.g_matrix);
        self.allocator.free(self.h_matrix);
        self.allocator.free(self.conf_rate);
        self.allocator.free(self.conf_center);
        self.allocator.free(self.conf_scale);
    }

    pub fn setRegularizationFloor(self: *SSystem, reg_floor: f64) !void {
        if (reg_floor < 0.0) return error.InvalidRegularizationFloor;
        self.reg_floor = reg_floor;
    }

    inline fn effectiveState(self: *const SSystem, z_val: f64) f64 {
        if (self.reg_floor > 0.0) {
            return @max(z_val, 0.0) + self.reg_floor;
        }
        return math.clamp(z_val, 1e-12, 1e12);
    }

    pub inline fn confiningRestoringForce(self: *const SSystem, mod_idx: usize, x_val: f64) f64 {
        const cr = self.conf_rate[mod_idx];
        if (cr <= 0.0) return 0.0;
        const inv_s = 1.0 / @max(self.conf_scale[mod_idx], 1e-3);
        const u = math.clamp((x_val - self.conf_center[mod_idx]) * inv_s, -10.0, 10.0);
        return -cr * u * u * u;
    }

    /// SIMD dot product of two equal-length slices using 4-wide f64 vectors.
    pub inline fn simdDot(a: []const f64, b: []const f64) f64 {
        std.debug.assert(a.len == b.len);
        const len = a.len;
        var acc: Vec4 = @splat(0.0);
        var j: usize = 0;

        while (j + 4 <= len) : (j += 4) {
            const va: Vec4 = a[j..][0..4].*;
            const vb: Vec4 = b[j..][0..4].*;
            acc += va * vb;
        }

        var sum: f64 = @reduce(.Add, acc);
        while (j < len) : (j += 1) {
            sum += a[j] * b[j];
        }
        return sum;
    }

    /// Evaluates dx_mod/dt in log-transformed coordinates using only `total_dim` calls to `@log`
    /// and `2 * num_modules` calls to `@exp`, eliminating repeated `math.pow` overhead.
    /// Zero heap allocations for `total_dim <= 256`; pass external `y_scratch` for larger models.
    pub fn evaluateDerivatives(self: *const SSystem, z: []const f64, dxdt: []f64) void {
        std.debug.assert(z.len == self.total_dim);
        std.debug.assert(dxdt.len == self.num_modules);

        if (self.total_dim <= STACK_SCRATCH_CAP) {
            var stack_y: [STACK_SCRATCH_CAP]f64 = undefined;
            self.evaluateDerivativesWithScratch(z, dxdt, stack_y[0..self.total_dim]);
        } else {
            self.evaluateDerivativesScalarFallback(z, dxdt);
        }
    }

    /// Same as `evaluateDerivatives` using a caller-provided scratch buffer `y_scratch[0..total_dim]`.
    pub fn evaluateDerivativesWithScratch(
        self: *const SSystem,
        z: []const f64,
        dxdt: []f64,
        y_scratch: []f64,
    ) void {
        std.debug.assert(z.len == self.total_dim);
        std.debug.assert(dxdt.len == self.num_modules);
        std.debug.assert(y_scratch.len == self.total_dim);

        for (0..self.total_dim) |j| {
            y_scratch[j] = @log(self.effectiveState(z[j]));
        }

        for (0..self.num_modules) |i| {
            const row_offset = i * self.total_dim;
            const g_row = self.g_matrix[row_offset .. row_offset + self.total_dim];
            const h_row = self.h_matrix[row_offset .. row_offset + self.total_dim];

            const prod_term = if (self.alpha[i] == 0.0)
                0.0
            else blk: {
                const eta_prod = simdDot(g_row, y_scratch);
                break :blk self.alpha[i] * @exp(eta_prod);
            };

            const deg_term = if (self.beta[i] == 0.0)
                0.0
            else blk: {
                const eta_deg = simdDot(h_row, y_scratch);
                break :blk self.beta[i] * @exp(eta_deg);
            };

            dxdt[i] = prod_term - deg_term + self.confiningRestoringForce(i, z[i]);
        }
    }

    fn evaluateDerivativesScalarFallback(self: *const SSystem, z: []const f64, dxdt: []f64) void {
        for (0..self.num_modules) |i| {
            const row_offset = i * self.total_dim;
            var eta_prod: f64 = 0.0;
            var eta_deg: f64 = 0.0;

            for (0..self.total_dim) |j| {
                const y_val = @log(self.effectiveState(z[j]));
                eta_prod += self.g_matrix[row_offset + j] * y_val;
                eta_deg += self.h_matrix[row_offset + j] * y_val;
            }

            const prod_term = if (self.alpha[i] == 0.0) 0.0 else self.alpha[i] * @exp(eta_prod);
            const deg_term = if (self.beta[i] == 0.0) 0.0 else self.beta[i] * @exp(eta_deg);
            dxdt[i] = prod_term - deg_term + self.confiningRestoringForce(i, z[i]);
        }
    }

    /// Evaluates analytical Jacobian `J[i, k] = d(dx_i/dt)/d(z_k)` [num_modules x total_dim].
    /// Exploits exact power-law identity: dV_i^+/dz_k = g_{ik} * V_i^+ / z_{k,eff}.
    pub fn evaluateJacobian(self: *const SSystem, z: []const f64, out_jac: []f64) void {
        std.debug.assert(z.len == self.total_dim);
        std.debug.assert(out_jac.len == self.num_modules * self.total_dim);

        var stack_y: [STACK_SCRATCH_CAP]f64 = undefined;
        std.debug.assert(self.total_dim <= STACK_SCRATCH_CAP);

        for (0..self.total_dim) |j| {
            stack_y[j] = @log(self.effectiveState(z[j]));
        }
        const y_slice = stack_y[0..self.total_dim];

        for (0..self.num_modules) |i| {
            const row_offset = i * self.total_dim;
            const g_row = self.g_matrix[row_offset .. row_offset + self.total_dim];
            const h_row = self.h_matrix[row_offset .. row_offset + self.total_dim];

            const v_prod = if (self.alpha[i] == 0.0) 0.0 else self.alpha[i] * @exp(simdDot(g_row, y_slice));
            const v_deg = if (self.beta[i] == 0.0) 0.0 else self.beta[i] * @exp(simdDot(h_row, y_slice));

            for (0..self.total_dim) |k| {
                const z_eff = self.effectiveState(z[k]);
                // Outside the clamped plateau when reg_floor == 0 and z[k] < 1e-12, derivative is 0.
                if (self.reg_floor == 0.0 and z[k] < 1e-12) {
                    out_jac[row_offset + k] = 0.0;
                } else if (self.reg_floor > 0.0 and z[k] < 0.0) {
                    out_jac[row_offset + k] = 0.0;
                } else {
                    out_jac[row_offset + k] = (g_row[k] * v_prod - h_row[k] * v_deg) / z_eff;
                    if (k == i and self.conf_rate[i] > 0.0) {
                        const inv_s = 1.0 / @max(self.conf_scale[i], 1e-3);
                        const u_raw = (z[i] - self.conf_center[i]) * inv_s;
                        if (@abs(u_raw) < 10.0) {
                            out_jac[row_offset + k] -= 3.0 * self.conf_rate[i] * u_raw * u_raw * inv_s;
                        }
                    }
                }
            }
        }
    }

    /// Evaluates derivatives in logarithmic state coordinates: y_j = ln(z_j).
    /// Prevents stiffness explosions and guarantees positivity of concentrations:
    ///   dy_i/dt = alpha_i * exp(sum g_ij * y_j - y_i) - beta_i * exp(sum h_ij * y_j - y_i)
    pub fn evaluateLogDerivatives(self: *const SSystem, y: []const f64, dydt: []f64) void {
        std.debug.assert(y.len == self.total_dim);
        std.debug.assert(dydt.len == self.num_modules);

        for (0..self.num_modules) |i| {
            const row_offset = i * self.total_dim;
            const g_row = self.g_matrix[row_offset .. row_offset + self.total_dim];
            const h_row = self.h_matrix[row_offset .. row_offset + self.total_dim];

            const prod_term = if (self.alpha[i] == 0.0)
                0.0
            else
                self.alpha[i] * @exp(simdDot(g_row, y) - y[i]);

            const deg_term = if (self.beta[i] == 0.0)
                0.0
            else
                self.beta[i] * @exp(simdDot(h_row, y) - y[i]);

            dydt[i] = prod_term - deg_term;
        }
    }

    /// Evaluates a batch of N cells simultaneously with zero heap allocations.
    pub fn evaluateBatch(
        self: *const SSystem,
        z_batch: []const f64, // Shape [N x total_dim]
        n_cells: usize,
        out_derivatives: []f64, // Shape [N x num_modules]
    ) void {
        std.debug.assert(z_batch.len == n_cells * self.total_dim);
        std.debug.assert(out_derivatives.len == n_cells * self.num_modules);

        for (0..n_cells) |cell_idx| {
            const z_slice = z_batch[cell_idx * self.total_dim .. (cell_idx + 1) * self.total_dim];
            const out_slice = out_derivatives[cell_idx * self.num_modules .. (cell_idx + 1) * self.num_modules];
            self.evaluateDerivatives(z_slice, out_slice);
        }
    }

    /// Structure-of-Arrays (SoA) N-wise 4-wide SIMD batch evaluation:
    /// `z_soa` layout is `[total_dim x n_cells]` (`z_soa[j * n_cells + c]`),
    /// `out_dz_soa` layout is `[num_modules x n_cells]`.
    /// Streams cell chunks through stack tile buffers with zero heap allocations for `total_dim <= 256`,
    /// falling back gracefully for arbitrary larger dynamic `K + P`.
    pub fn evaluateBatchSoA(
        self: *const SSystem,
        z_soa: []const f64,
        n_cells: usize,
        out_dz_soa: []f64,
    ) void {
        std.debug.assert(z_soa.len == self.total_dim * n_cells);
        std.debug.assert(out_dz_soa.len == self.num_modules * n_cells);
        if (n_cells == 0) return;

        if (self.total_dim > STACK_SCRATCH_CAP) {
            for (0..n_cells) |c| {
                for (0..self.num_modules) |i| {
                    const row_offset = i * self.total_dim;
                    var eta_prod: f64 = 0.0;
                    var eta_deg: f64 = 0.0;
                    for (0..self.total_dim) |j| {
                        const y_val = @log(self.effectiveState(z_soa[j * n_cells + c]));
                        eta_prod += self.g_matrix[row_offset + j] * y_val;
                        eta_deg += self.h_matrix[row_offset + j] * y_val;
                    }
                    const prod_term = if (self.alpha[i] == 0.0) 0.0 else self.alpha[i] * @exp(eta_prod);
                    const deg_term = if (self.beta[i] == 0.0) 0.0 else self.beta[i] * @exp(eta_deg);
                    out_dz_soa[i * n_cells + c] = prod_term - deg_term + self.confiningRestoringForce(i, z_soa[i * n_cells + c]);
                }
            }
            return;
        }

        const BLK: usize = 64;
        var ln_tile: [STACK_SCRATCH_CAP * BLK]f64 = undefined;

        const zero_v: Vec4 = @splat(0.0);
        const min_cl: Vec4 = @splat(1e-12);
        const max_cl: Vec4 = @splat(1e12);
        const floor_v: Vec4 = @splat(self.reg_floor);
        const use_floor = (self.reg_floor > 0.0);

        var c0: usize = 0;
        while (c0 < n_cells) {
            const blk_n = @min(BLK, n_cells - c0);

            // 1. Precompute log(z_eff) once across cell tile using 4-wide cell SIMD
            for (0..self.total_dim) |j| {
                const src = z_soa[j * n_cells + c0 .. j * n_cells + c0 + blk_n];
                const dst = ln_tile[j * BLK .. j * BLK + blk_n];
                var c: usize = 0;
                while (c + 4 <= blk_n) : (c += 4) {
                    const zv: Vec4 = src[c..][0..4].*;
                    const zeff = if (use_floor)
                        @max(zv, zero_v) + floor_v
                    else
                        @min(@max(zv, min_cl), max_cl);
                    const lnv: Vec4 = @log(zeff);
                    dst[c..][0..4].* = lnv;
                }
                while (c < blk_n) : (c += 1) {
                    dst[c] = @log(self.effectiveState(src[c]));
                }
            }

            // 2. Evaluate each target module i across all tile cells in SIMD chunks
            for (0..self.num_modules) |i| {
                const row_off = i * self.total_dim;
                const g_row = self.g_matrix[row_off .. row_off + self.total_dim];
                const h_row = self.h_matrix[row_off .. row_off + self.total_dim];
                const a_i = self.alpha[i];
                const b_i = self.beta[i];
                const a_v: Vec4 = @splat(a_i);
                const b_v: Vec4 = @splat(b_i);
                const cr = self.conf_rate[i];
                const cr_v: Vec4 = @splat(-cr);
                const cc_v: Vec4 = @splat(self.conf_center[i]);
                const inv_s_v: Vec4 = @splat(1.0 / @max(self.conf_scale[i], 1e-3));
                const u_lo: Vec4 = @splat(-10.0);
                const u_hi: Vec4 = @splat(10.0);

                const out_row = out_dz_soa[i * n_cells + c0 .. i * n_cells + c0 + blk_n];
                var c: usize = 0;
                while (c + 4 <= blk_n) : (c += 4) {
                    var eta_p: Vec4 = zero_v;
                    var eta_q: Vec4 = zero_v;
                    for (0..self.total_dim) |j| {
                        const lnv: Vec4 = ln_tile[j * BLK + c ..][0..4].*;
                        if (a_i != 0.0 and g_row[j] != 0.0) eta_p += @as(Vec4, @splat(g_row[j])) * lnv;
                        if (b_i != 0.0 and h_row[j] != 0.0) eta_q += @as(Vec4, @splat(h_row[j])) * lnv;
                    }
                    const prod_v = if (a_i == 0.0) zero_v else a_v * @exp(eta_p);
                    const deg_v = if (b_i == 0.0) zero_v else b_v * @exp(eta_q);
                    var dz_v = prod_v - deg_v;
                    if (cr > 0.0) {
                        const xv: Vec4 = z_soa[i * n_cells + c0 + c ..][0..4].*;
                        const uv = @min(@max((xv - cc_v) * inv_s_v, u_lo), u_hi);
                        dz_v += cr_v * (uv * uv * uv);
                    }
                    out_row[c..][0..4].* = dz_v;
                }
                while (c < blk_n) : (c += 1) {
                    var ep: f64 = 0.0;
                    var eq: f64 = 0.0;
                    for (0..self.total_dim) |j| {
                        const lv = ln_tile[j * BLK + c];
                        ep += g_row[j] * lv;
                        eq += h_row[j] * lv;
                    }
                    const pt = if (a_i == 0.0) 0.0 else a_i * @exp(ep);
                    const dt = if (b_i == 0.0) 0.0 else b_i * @exp(eq);
                    out_row[c] = pt - dt + self.confiningRestoringForce(i, z_soa[i * n_cells + c0 + c]);
                }
            }
            c0 += blk_n;
        }
    }
};
