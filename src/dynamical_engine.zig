const std = @import("std");
const SSystem = @import("s_system.zig").SSystem;
const PortHamiltonian = @import("port_hamiltonian.zig").PortHamiltonian;

const STACK_DIM_CAP: usize = 256;

pub const MemoryLossMetrics = struct {
    kl_compression: f64, // 0.5 * mean(||h||^2), L2 prior compression against N(0, I)
    spectral_slowness: f64, // mean(||dh/dt||^2), penalizes rapid latent drift
    variance_sum: f64, // sum_m Var(h_m), prevents trivial latent collapse
    total_loss: f64, // beta * kl_compression + gamma * spectral_slowness - eta * variance_sum
};

/// Unified Non-Markovian Dynamical Engine coupling:
///   1. Coarse-grained Biochemical Systems Theory S-system flux: Theta_S(z) * Xi
///   2. Port-Hamiltonian dissipative/orbital landscape: -[D(z) + J(z)] * grad_z V(z; h)
///   3. Slow-timescale epigenetic latent memory manifold: h(t) in R^M
///
/// Full state layout: `state = [ x_mod (0..K), u_anch (K..K+P), h (K+P..K+P+M) ]`
/// Governing equations:
///   tau_fast * dx_mod/dt = ph_weight * (-[D + J] * grad_z V(z; h))_{0..K} + ssys_weight * F_S(z)
///   du_anch/dt           = 0 (unless `evolve_anchors == true`)
///   tau_slow * dh/dt     = W_hz * (z - z_ref) - decay_h .* h
pub const DynamicalEngine = struct {
    ssys: SSystem,
    ph: PortHamiltonian,

    tau_fast: f64,
    tau_slow: f64,
    ph_weight: f64,
    ssys_weight: f64,
    evolve_anchors: bool,

    w_hz: []f64, // Fast-to-slow drive matrix [memory_dim x total_dim]
    z_ref: []f64, // Baseline transcriptional reference [total_dim]
    decay_h: []f64, // Slow memory decay rates [memory_dim]

    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        num_modules: usize,
        num_anchors: usize,
        memory_dim: usize,
        reg_floor: f64,
    ) !DynamicalEngine {
        var ssys = try SSystem.initRegularized(allocator, num_modules, num_anchors, reg_floor);
        errdefer ssys.deinit();

        const total_dim = ssys.total_dim;
        var ph = try PortHamiltonian.initWithMemory(allocator, total_dim, memory_dim);
        errdefer ph.deinit();

        const w_hz = try allocator.alloc(f64, memory_dim * total_dim);
        errdefer allocator.free(w_hz);
        const z_ref = try allocator.alloc(f64, total_dim);
        errdefer allocator.free(z_ref);
        const decay_h = try allocator.alloc(f64, memory_dim);
        errdefer allocator.free(decay_h);

        @memset(w_hz, 0.0);
        @memset(z_ref, 0.0);
        @memset(decay_h, 1.0);

        return DynamicalEngine{
            .ssys = ssys,
            .ph = ph,
            .tau_fast = 1.0,
            .tau_slow = 20.0,
            .ph_weight = 1.0,
            .ssys_weight = 1.0,
            .evolve_anchors = false,
            .w_hz = w_hz,
            .z_ref = z_ref,
            .decay_h = decay_h,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *DynamicalEngine) void {
        self.allocator.free(self.w_hz);
        self.allocator.free(self.z_ref);
        self.allocator.free(self.decay_h);
        self.ph.deinit();
        self.ssys.deinit();
    }

    /// Total dimension of coupled state `[z, h] = K + P + M`.
    pub fn stateDim(self: *const DynamicalEngine) usize {
        return self.ssys.total_dim + self.ph.memory_dim;
    }

    /// Evaluates the coupled ODE derivative matching `integrator.zig` Context contract.
    /// Zero heap allocations for `total_dim <= 256`.
    pub fn evaluateDerivative(
        self: *const DynamicalEngine,
        t: f64,
        state: []const f64,
        out_deriv: []f64,
    ) void {
        _ = t;
        const k_mod = self.ssys.num_modules;
        const d_dim = self.ssys.total_dim;
        const m_dim = self.ph.memory_dim;

        std.debug.assert(state.len == d_dim + m_dim);
        std.debug.assert(out_deriv.len == d_dim + m_dim);
        std.debug.assert(d_dim <= STACK_DIM_CAP);
        std.debug.assert(self.tau_fast > 0.0 and self.tau_slow > 0.0);

        const z = state[0..d_dim];
        const h = state[d_dim .. d_dim + m_dim];

        var grad_v_buf: [STACK_DIM_CAP]f64 = undefined;
        var ph_vel_buf: [STACK_DIM_CAP]f64 = undefined;
        var ssys_vel_buf: [STACK_DIM_CAP]f64 = undefined;

        const grad_v = grad_v_buf[0..d_dim];
        const ph_vel = ph_vel_buf[0..d_dim];
        const ssys_vel = ssys_vel_buf[0..k_mod];

        if (self.ph_weight != 0.0) {
            self.ph.evaluatePotentialVelocity(z, h, ph_vel, grad_v);
        } else {
            @memset(ph_vel, 0.0);
        }

        if (self.ssys_weight != 0.0) {
            self.ssys.evaluateDerivatives(z, ssys_vel);
        } else {
            @memset(ssys_vel, 0.0);
        }

        const inv_tau_fast = 1.0 / self.tau_fast;
        for (0..k_mod) |i| {
            out_deriv[i] = inv_tau_fast * (self.ph_weight * ph_vel[i] + self.ssys_weight * ssys_vel[i]);
        }

        // Driver/mutation anchors act as control inputs unless `evolve_anchors` is enabled
        for (k_mod..d_dim) |i| {
            out_deriv[i] = if (self.evolve_anchors)
                inv_tau_fast * (self.ph_weight * ph_vel[i])
            else
                0.0;
        }

        // Slow epigenetic memory dynamics: dh/dt = (1/tau_slow) * (W_hz * (z - z_ref) - decay_h * h)
        const inv_tau_slow = 1.0 / self.tau_slow;
        for (0..m_dim) |m| {
            const row_offset = m * d_dim;
            var drive: f64 = 0.0;
            for (0..d_dim) |j| {
                drive += self.w_hz[row_offset + j] * (z[j] - self.z_ref[j]);
            }
            out_deriv[d_dim + m] = inv_tau_slow * (drive - self.decay_h[m] * h[m]);
        }
    }

    /// Evaluates the instantaneous Waddington potential V(z; h) for a coupled state vector.
    pub fn evaluatePotential(self: *const DynamicalEngine, state: []const f64) f64 {
        const d_dim = self.ssys.total_dim;
        const m_dim = self.ph.memory_dim;
        std.debug.assert(state.len == d_dim + m_dim);
        return self.ph.evaluatePotential(state[0..d_dim], state[d_dim .. d_dim + m_dim]);
    }

    /// Computes Information Bottleneck & spectral slowness loss along a latent memory trajectory:
    ///   L_mem = beta * 0.5 * mean(||h||^2) + gamma * mean(||dh/dt||^2) - eta * sum_m Var(h_m)
    pub fn computeMemoryLoss(
        h_traj: []const f64, // [n_steps x memory_dim]
        dhdt_traj: []const f64, // [n_steps x memory_dim]
        n_steps: usize,
        memory_dim: usize,
        beta: f64,
        gamma: f64,
        eta: f64,
        mean_scratch: []f64, // [memory_dim]
    ) MemoryLossMetrics {
        std.debug.assert(n_steps > 0 and memory_dim > 0);
        std.debug.assert(h_traj.len == n_steps * memory_dim);
        std.debug.assert(dhdt_traj.len == n_steps * memory_dim);
        std.debug.assert(mean_scratch.len == memory_dim);

        const n_f = @as(f64, @floatFromInt(n_steps));
        @memset(mean_scratch, 0.0);

        var h_sq_sum: f64 = 0.0;
        var dhdt_sq_sum: f64 = 0.0;

        for (0..n_steps) |t| {
            const offset = t * memory_dim;
            for (0..memory_dim) |m| {
                const h_val = h_traj[offset + m];
                const dh_val = dhdt_traj[offset + m];
                mean_scratch[m] += h_val;
                h_sq_sum += h_val * h_val;
                dhdt_sq_sum += dh_val * dh_val;
            }
        }

        for (0..memory_dim) |m| {
            mean_scratch[m] /= n_f;
        }

        var var_sum: f64 = 0.0;
        for (0..n_steps) |t| {
            const offset = t * memory_dim;
            for (0..memory_dim) |m| {
                const diff = h_traj[offset + m] - mean_scratch[m];
                var_sum += diff * diff;
            }
        }
        var_sum /= n_f;

        const kl_compression = 0.5 * (h_sq_sum / n_f);
        const spectral_slowness = dhdt_sq_sum / n_f;
        const total_loss = beta * kl_compression + gamma * spectral_slowness - eta * var_sum;

        return MemoryLossMetrics{
            .kl_compression = kl_compression,
            .spectral_slowness = spectral_slowness,
            .variance_sum = var_sum,
            .total_loss = total_loss,
        };
    }
};
