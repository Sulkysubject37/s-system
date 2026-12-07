const std = @import("std");

/// Port-Hamiltonian Dynamical Operator with History-Conditioned Waddington Potential.
/// Decomposes the conservative/attractor vector field into:
///   dz/dt = - [ D(z) + J(z) ] * grad_z V(z; h)
/// where:
///   D = D^T >= 0  (Symmetric positive semi-definite dissipation matrix, attractor drain)
///   J = -J^T       (Skew-symmetric circulation matrix, preserves biological limit cycles)
///   V(z; h)        (History-conditioned Waddington multi-well potential)
///
/// Potential functional:
///   delta_i = z_i - (z_star_base_i + sum_m B_{i,m} * h_m)
///   V(z; h) = sum_i [ 0.5 * q_i * delta_i^2 + c4_i * delta_i^4 - c2_i * delta_i^2 ]
pub const PortHamiltonian = struct {
    dim: usize, // Dimension of state space (K + P)
    memory_dim: usize, // Dimension of slow epigenetic memory h (M)

    dissipation: []f64, // D matrix [dim x dim] (symmetric positive semi-definite)
    circulation: []f64, // J matrix [dim x dim] (strictly skew-symmetric: J_ij = -J_ji, J_ii = 0)

    // Waddington potential parameters conditioned on slow memory h
    q_diag: []f64, // Harmonic stiffness weights [dim]
    c2_diag: []f64, // Double-well barrier weights [dim]
    c4_diag: []f64, // Quartic confinement weights [dim]
    z_star_base: []f64, // Baseline attractor center [dim]
    b_history: []f64, // History coupling [dim x memory_dim] row-major

    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, dim: usize) !PortHamiltonian {
        return initWithMemory(allocator, dim, 0);
    }

    pub fn initWithMemory(allocator: std.mem.Allocator, dim: usize, memory_dim: usize) !PortHamiltonian {
        const mat_size = dim * dim;
        const b_size = dim * memory_dim;

        const dissipation = try allocator.alloc(f64, mat_size);
        errdefer allocator.free(dissipation);
        const circulation = try allocator.alloc(f64, mat_size);
        errdefer allocator.free(circulation);
        const q_diag = try allocator.alloc(f64, dim);
        errdefer allocator.free(q_diag);
        const c2_diag = try allocator.alloc(f64, dim);
        errdefer allocator.free(c2_diag);
        const c4_diag = try allocator.alloc(f64, dim);
        errdefer allocator.free(c4_diag);
        const z_star_base = try allocator.alloc(f64, dim);
        errdefer allocator.free(z_star_base);
        const b_history = try allocator.alloc(f64, b_size);
        errdefer allocator.free(b_history);

        @memset(dissipation, 0.0);
        @memset(circulation, 0.0);
        @memset(q_diag, 1.0);
        @memset(c2_diag, 0.0);
        @memset(c4_diag, 0.0);
        @memset(z_star_base, 0.0);
        @memset(b_history, 0.0);

        for (0..dim) |i| {
            dissipation[i * dim + i] = 1.0; // Default isotropic SPD dissipation D = I
        }

        return PortHamiltonian{
            .dim = dim,
            .memory_dim = memory_dim,
            .dissipation = dissipation,
            .circulation = circulation,
            .q_diag = q_diag,
            .c2_diag = c2_diag,
            .c4_diag = c4_diag,
            .z_star_base = z_star_base,
            .b_history = b_history,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *PortHamiltonian) void {
        self.allocator.free(self.dissipation);
        self.allocator.free(self.circulation);
        self.allocator.free(self.q_diag);
        self.allocator.free(self.c2_diag);
        self.allocator.free(self.c4_diag);
        self.allocator.free(self.z_star_base);
        self.allocator.free(self.b_history);
    }

    /// Constructs symmetric positive semi-definite dissipation via Gram factor: D = L * L^T.
    /// Structurally guarantees D = D^T >= 0 for any real matrix L [dim x dim].
    pub fn setDissipationFromFactor(self: *PortHamiltonian, l_mat: []const f64) void {
        std.debug.assert(l_mat.len == self.dim * self.dim);

        for (0..self.dim) |i| {
            for (0..i + 1) |j| {
                var sum: f64 = 0.0;
                for (0..self.dim) |k| {
                    sum += l_mat[i * self.dim + k] * l_mat[j * self.dim + k];
                }
                self.dissipation[i * self.dim + j] = sum;
                self.dissipation[j * self.dim + i] = sum;
            }
        }
    }

    /// Sets the skew-symmetric circulation matrix from an arbitrary matrix A via J = 0.5 * (A - A^T).
    /// Structurally guarantees J_ij = -J_ji and J_ii = 0.
    pub fn setCirculationFromMatrix(self: *PortHamiltonian, a_mat: []const f64) void {
        std.debug.assert(a_mat.len == self.dim * self.dim);

        for (0..self.dim) |i| {
            self.circulation[i * self.dim + i] = 0.0;
            for (i + 1..self.dim) |j| {
                const a_ij = a_mat[i * self.dim + j];
                const a_ji = a_mat[j * self.dim + i];
                const skew = 0.5 * (a_ij - a_ji);
                self.circulation[i * self.dim + j] = skew;
                self.circulation[j * self.dim + i] = -skew;
            }
        }
    }

    inline fn displacedCoordinate(self: *const PortHamiltonian, i: usize, z_i: f64, h: []const f64) f64 {
        var shift = self.z_star_base[i];
        if (self.memory_dim > 0) {
            std.debug.assert(h.len == self.memory_dim);
            const row_offset = i * self.memory_dim;
            for (0..self.memory_dim) |m| {
                shift += self.b_history[row_offset + m] * h[m];
            }
        }
        return z_i - shift;
    }

    /// Evaluates the scalar Waddington potential V(z; h).
    pub fn evaluatePotential(self: *const PortHamiltonian, z: []const f64, h: []const f64) f64 {
        std.debug.assert(z.len == self.dim);
        std.debug.assert(h.len == self.memory_dim);

        var potential: f64 = 0.0;
        for (0..self.dim) |i| {
            const d = self.displacedCoordinate(i, z[i], h);
            const d2 = d * d;
            potential += 0.5 * self.q_diag[i] * d2 + self.c4_diag[i] * (d2 * d2) - self.c2_diag[i] * d2;
        }
        return potential;
    }

    /// Evaluates exact analytical gradient grad_z V(z; h).
    pub fn evaluatePotentialGradient(
        self: *const PortHamiltonian,
        z: []const f64,
        h: []const f64,
        out_grad_v: []f64,
    ) void {
        std.debug.assert(z.len == self.dim);
        std.debug.assert(h.len == self.memory_dim);
        std.debug.assert(out_grad_v.len == self.dim);

        for (0..self.dim) |i| {
            const d = self.displacedCoordinate(i, z[i], h);
            out_grad_v[i] = (self.q_diag[i] - 2.0 * self.c2_diag[i]) * d + 4.0 * self.c4_diag[i] * (d * d * d);
        }
    }

    /// Evaluates Port-Hamiltonian velocity from a precomputed gradient:
    ///   out_velocity = - [ D + J ] * grad_v
    pub fn evaluateVelocity(self: *const PortHamiltonian, grad_v: []const f64, out_velocity: []f64) void {
        std.debug.assert(grad_v.len == self.dim);
        std.debug.assert(out_velocity.len == self.dim);

        for (0..self.dim) |i| {
            var sum: f64 = 0.0;
            const row_offset = i * self.dim;

            for (0..self.dim) |j| {
                const d_ij = self.dissipation[row_offset + j];
                const j_ij = self.circulation[row_offset + j];
                sum += (d_ij + j_ij) * grad_v[j];
            }

            out_velocity[i] = -sum;
        }
    }

    /// Evaluates grad_z V(z; h) and Port-Hamiltonian velocity in a single zero-allocation pass.
    pub fn evaluatePotentialVelocity(
        self: *const PortHamiltonian,
        z: []const f64,
        h: []const f64,
        out_velocity: []f64,
        grad_scratch: []f64,
    ) void {
        self.evaluatePotentialGradient(z, h, grad_scratch);
        self.evaluateVelocity(grad_scratch, out_velocity);
    }

    /// Computes quadratic circulation work grad_v^T * J * grad_v (exact invariant = 0).
    pub fn computeCirculationWork(self: *const PortHamiltonian, grad_v: []const f64) f64 {
        std.debug.assert(grad_v.len == self.dim);
        var work: f64 = 0.0;
        for (0..self.dim) |i| {
            var row_sum: f64 = 0.0;
            const row_offset = i * self.dim;
            for (0..self.dim) |j| {
                row_sum += self.circulation[row_offset + j] * grad_v[j];
            }
            work += grad_v[i] * row_sum;
        }
        return work;
    }

    /// Computes instantaneous dissipation rate dV/dt = - grad_v^T * D * grad_v (guaranteed <= 0 for D >= 0).
    pub fn computeDissipationRate(self: *const PortHamiltonian, grad_v: []const f64) f64 {
        std.debug.assert(grad_v.len == self.dim);

        var dissipation_rate: f64 = 0.0;
        for (0..self.dim) |i| {
            var d_row_grad: f64 = 0.0;
            const row_offset = i * self.dim;

            for (0..self.dim) |j| {
                d_row_grad += self.dissipation[row_offset + j] * grad_v[j];
            }
            dissipation_rate += grad_v[i] * d_row_grad;
        }

        return -dissipation_rate;
    }
};
