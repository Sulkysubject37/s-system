import ctypes
import os
import platform
import numpy as np
from typing import Optional, Sequence, Tuple, Union

_ext = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")
_default_lib_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "zig-out", "lib", f"libssystem{_ext}")
)
_lib_path = os.environ.get("SSYSTEM_LIB_PATH", _default_lib_path)

if not os.path.exists(_lib_path):
    raise FileNotFoundError(
        f"Could not find compiled Zig library at {_lib_path}. "
        f"Run `zig build -Doptimize=ReleaseFast` from the project root first."
    )

_lib = ctypes.CDLL(_lib_path)

_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_usize_p = ctypes.POINTER(ctypes.c_size_t)

_lib.ssystem_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
_lib.ssystem_create.restype = ctypes.c_void_p

_lib.ssystem_create_regularized.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double]
_lib.ssystem_create_regularized.restype = ctypes.c_void_p

_lib.ssystem_destroy.argtypes = [ctypes.c_void_p]
_lib.ssystem_destroy.restype = None

_lib.ssystem_set_regularization_floor.argtypes = [ctypes.c_void_p, ctypes.c_double]
_lib.ssystem_set_regularization_floor.restype = ctypes.c_int

_lib.ssystem_set_rates.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p]
_lib.ssystem_set_rates.restype = None

_lib.ssystem_set_kinetic_orders.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p]
_lib.ssystem_set_kinetic_orders.restype = None

_lib.ssystem_get_rates.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p]
_lib.ssystem_get_rates.restype = None

_lib.ssystem_get_kinetic_orders.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p]
_lib.ssystem_get_kinetic_orders.restype = None

_lib.ssystem_evaluate.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p]
_lib.ssystem_evaluate.restype = None

_lib.ssystem_evaluate_batch.argtypes = [ctypes.c_void_p, _c_double_p, ctypes.c_size_t, _c_double_p]
_lib.ssystem_evaluate_batch.restype = None

_lib.ssystem_integrate_rk4.argtypes = [
    ctypes.c_void_p,
    _c_double_p,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_size_t,
    ctypes.c_int,
    _c_double_p,
    _c_double_p,
]
_lib.ssystem_integrate_rk4.restype = ctypes.c_int

_lib.ssystem_propagate_ensemble_sde.argtypes = [
    ctypes.c_void_p,
    _c_double_p,
    ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_size_t,
    _c_double_p,
    ctypes.c_uint64,
    ctypes.c_int,
]
_lib.ssystem_propagate_ensemble_sde.restype = ctypes.c_int

_lib.ssystem_sr3_fit.argtypes = [
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    _c_double_p,
    _c_double_p,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_size_t,
    ctypes.c_double,
    _c_double_p,
    _c_double_p,
]
_lib.ssystem_sr3_fit.restype = ctypes.c_int

_lib.ssystem_discover_from_trajectory.argtypes = [
    ctypes.c_void_p,
    _c_double_p,
    _c_double_p,
    ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int,
    _c_double_p,
]
_lib.ssystem_discover_from_trajectory.restype = ctypes.c_int

_lib.ssystem_discover_from_velocity.argtypes = [
    ctypes.c_void_p,
    _c_double_p,
    _c_double_p,
    ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int,
    _c_double_p,
]
_lib.ssystem_discover_from_velocity.restype = ctypes.c_int

_lib.ssystem_discover_weak_form.argtypes = [
    ctypes.c_void_p,
    _c_double_p,
    _c_usize_p,
    ctypes.c_size_t,
    _c_double_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_int,
    _c_double_p,
    _c_double_p,
]
_lib.ssystem_discover_weak_form.restype = ctypes.c_int

_lib.ssystem_discover_weak_form_with_growth.argtypes = [
    ctypes.c_void_p,
    _c_double_p,
    _c_usize_p,
    ctypes.c_size_t,
    _c_double_p,
    _c_double_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    _c_double_p,
    _c_double_p,
    _c_double_p,
]
_lib.ssystem_discover_weak_form_with_growth.restype = ctypes.c_int

_lib.ssystem_discover_weak_form_full.argtypes = [
    ctypes.c_void_p,
    _c_double_p,
    _c_usize_p,
    ctypes.c_size_t,
    _c_double_p,
    _c_double_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    _c_double_p,
    _c_double_p,
    _c_double_p,
    _c_double_p,
]
_lib.ssystem_discover_weak_form_full.restype = ctypes.c_int


def linearize_log1p(expr: np.ndarray, clip_max: float = 12.0) -> np.ndarray:
    """Converts log1p-normalized single-cell counts log(1 + u) back to linear relative abundance u >= 0."""
    return np.expm1(np.clip(np.asarray(expr, dtype=np.float64), 0.0, clip_max))


class SSystemEngine:
    """Zero-overhead Python bridge to the Zig S-System Dynamical & Weak-Form Engine."""

    def __init__(self, num_modules: int, num_anchors: int = 0, reg_floor: float = 0.0):
        self.k_dim = int(num_modules)
        self.p_dim = int(num_anchors)
        self.total_dim = self.k_dim + self.p_dim
        self.reg_floor = float(reg_floor)
        self.last_growth_scale: float = 0.0
        self.last_diffusion_per_module: np.ndarray = np.zeros(self.k_dim, dtype=np.float64)
        if self.reg_floor > 0.0:
            self._handle = _lib.ssystem_create_regularized(self.k_dim, self.p_dim, self.reg_floor)
        else:
            self._handle = _lib.ssystem_create(self.k_dim, self.p_dim)
        if not self._handle:
            raise MemoryError("Failed to allocate Zig SSystem engine")

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.ssystem_destroy(self._handle)
            self._handle = None

    def set_regularization_floor(self, reg_floor: float) -> None:
        """Sets shifted dropout regularization floor reg_floor >= 0 (z_eff = max(z, 0) + reg_floor)."""
        rc = _lib.ssystem_set_regularization_floor(self._handle, float(reg_floor))
        if rc != 0:
            raise ValueError(f"Invalid regularization floor: {reg_floor}")
        self.reg_floor = float(reg_floor)

    def set_parameters(
        self,
        alpha: np.ndarray,
        beta: np.ndarray,
        g_matrix: np.ndarray,
        h_matrix: np.ndarray,
    ) -> None:
        alpha_c = np.ascontiguousarray(alpha, dtype=np.float64)
        beta_c = np.ascontiguousarray(beta, dtype=np.float64)
        g_c = np.ascontiguousarray(g_matrix, dtype=np.float64)
        h_c = np.ascontiguousarray(h_matrix, dtype=np.float64)

        if alpha_c.shape != (self.k_dim,) or beta_c.shape != (self.k_dim,):
            raise ValueError(f"alpha/beta must have shape ({self.k_dim},)")
        if g_c.shape != (self.k_dim, self.total_dim) or h_c.shape != (self.k_dim, self.total_dim):
            raise ValueError(f"G/H matrices must have shape ({self.k_dim}, {self.total_dim})")

        _lib.ssystem_set_rates(
            self._handle,
            alpha_c.ctypes.data_as(_c_double_p),
            beta_c.ctypes.data_as(_c_double_p),
        )
        _lib.ssystem_set_kinetic_orders(
            self._handle,
            g_c.ctypes.data_as(_c_double_p),
            h_c.ctypes.data_as(_c_double_p),
        )

    def get_parameters(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (alpha, beta, g_matrix, h_matrix) currently held by the engine."""
        alpha = np.empty(self.k_dim, dtype=np.float64)
        beta = np.empty(self.k_dim, dtype=np.float64)
        g_mat = np.empty((self.k_dim, self.total_dim), dtype=np.float64)
        h_mat = np.empty((self.k_dim, self.total_dim), dtype=np.float64)

        _lib.ssystem_get_rates(
            self._handle,
            alpha.ctypes.data_as(_c_double_p),
            beta.ctypes.data_as(_c_double_p),
        )
        _lib.ssystem_get_kinetic_orders(
            self._handle,
            g_mat.ctypes.data_as(_c_double_p),
            h_mat.ctypes.data_as(_c_double_p),
        )
        return alpha, beta, g_mat, h_mat

    def evaluate(self, z: np.ndarray) -> np.ndarray:
        z_c = np.ascontiguousarray(z, dtype=np.float64)
        if z_c.shape != (self.total_dim,):
            raise ValueError(f"Expected 1D state of length {self.total_dim}, got {z_c.shape}")
        out = np.empty(self.k_dim, dtype=np.float64)
        _lib.ssystem_evaluate(
            self._handle,
            z_c.ctypes.data_as(_c_double_p),
            out.ctypes.data_as(_c_double_p),
        )
        return out

    def evaluate_batch(self, z_batch: np.ndarray) -> np.ndarray:
        z_c = np.ascontiguousarray(z_batch, dtype=np.float64)
        if z_c.ndim != 2 or z_c.shape[1] != self.total_dim:
            raise ValueError(f"Expected shape (N, {self.total_dim}), got {z_c.shape}")
        n_cells = z_c.shape[0]
        out = np.empty((n_cells, self.k_dim), dtype=np.float64)
        _lib.ssystem_evaluate_batch(
            self._handle,
            z_c.ctypes.data_as(_c_double_p),
            n_cells,
            out.ctypes.data_as(_c_double_p),
        )
        return out

    def integrate_rk4(
        self,
        z0: np.ndarray,
        t0: float = 0.0,
        dt: float = 0.01,
        n_steps: int = 100,
        enforce_non_negative: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Integrates forward from z0 via zero-allocation RK4 in Zig."""
        z0_c = np.ascontiguousarray(z0, dtype=np.float64)
        if z0_c.shape != (self.total_dim,):
            raise ValueError(f"Expected initial state shape ({self.total_dim},), got {z0_c.shape}")
        steps = int(n_steps)
        times = np.empty(steps + 1, dtype=np.float64)
        traj = np.empty((steps + 1, self.total_dim), dtype=np.float64)

        rc = _lib.ssystem_integrate_rk4(
            self._handle,
            z0_c.ctypes.data_as(_c_double_p),
            float(t0),
            float(dt),
            steps,
            1 if enforce_non_negative else 0,
            times.ctypes.data_as(_c_double_p),
            traj.ctypes.data_as(_c_double_p),
        )
        if rc != 0:
            raise RuntimeError(f"ssystem_integrate_rk4 failed with code {rc}")
        return times, traj

    def propagate_ensemble(
        self,
        z0_cloud: np.ndarray,
        t_span: float,
        dt: float = 0.02,
        diff_diag: Optional[Union[float, np.ndarray]] = None,
        seed: int = 42,
        enforce_non_negative: bool = True,
    ) -> np.ndarray:
        """Propagates an ensemble of single-cell states inside Zig via RK4 + anisotropic diffusion."""
        z_c = np.ascontiguousarray(z0_cloud, dtype=np.float64).copy()
        if z_c.ndim != 2 or z_c.shape[1] != self.total_dim:
            raise ValueError(f"Expected initial cloud shape (N, {self.total_dim}), got {z_c.shape}")
        n_steps = max(int(round(t_span / dt)), 1)
        h = float(t_span) / n_steps
        dd_c: Optional[np.ndarray] = None
        if diff_diag is not None:
            if np.ndim(diff_diag) == 0:
                dd_c = np.full(self.k_dim, float(diff_diag), dtype=np.float64)
            else:
                dd_c = np.ascontiguousarray(diff_diag, dtype=np.float64)
                if dd_c.shape != (self.k_dim,):
                    raise ValueError(f"Expected diff_diag shape ({self.k_dim},), got {dd_c.shape}")
        rc = _lib.ssystem_propagate_ensemble_sde(
            self._handle,
            z_c.ctypes.data_as(_c_double_p),
            z_c.shape[0],
            0.0,
            h,
            n_steps,
            dd_c.ctypes.data_as(_c_double_p) if dd_c is not None else None,
            ctypes.c_uint64(seed),
            1 if enforce_non_negative else 0,
        )
        if rc != 0:
            raise RuntimeError(f"ssystem_propagate_ensemble_sde failed with code {rc}")
        return z_c

    def discover_from_trajectory(
        self,
        times: np.ndarray,
        trajectory: np.ndarray,
        kappa: float = 1.0,
        lambda_reg: float = 0.01,
        use_l0: bool = False,
    ) -> float:
        """Recovers sparse S-system parameters from time-ordered longitudinal trajectory states."""
        t_c = np.ascontiguousarray(times, dtype=np.float64)
        z_c = np.ascontiguousarray(trajectory, dtype=np.float64)
        if t_c.ndim != 1 or z_c.ndim != 2 or z_c.shape != (t_c.shape[0], self.total_dim):
            raise ValueError(
                f"Expected times shape (T,) and trajectory shape (T, {self.total_dim}), "
                f"got {t_c.shape} and {z_c.shape}"
            )
        out_rmse = ctypes.c_double(0.0)
        rc = _lib.ssystem_discover_from_trajectory(
            self._handle,
            t_c.ctypes.data_as(_c_double_p),
            z_c.ctypes.data_as(_c_double_p),
            t_c.shape[0],
            float(kappa),
            float(lambda_reg),
            1 if use_l0 else 0,
            ctypes.byref(out_rmse),
        )
        if rc != 0:
            raise RuntimeError(f"ssystem_discover_from_trajectory failed with code {rc}")
        return float(out_rmse.value)

    def discover_from_velocity(
        self,
        states: np.ndarray,
        velocities: np.ndarray,
        kappa: float = 1.0,
        lambda_reg: float = 0.02,
        use_l0: bool = False,
    ) -> float:
        """Recovers sparse S-system parameters directly from static M=1 RNA-velocity / metabolic-labeling snapshots."""
        z_c = np.ascontiguousarray(states, dtype=np.float64)
        v_c = np.ascontiguousarray(velocities, dtype=np.float64)
        if z_c.ndim != 2 or z_c.shape[1] != self.total_dim:
            raise ValueError(f"Expected states shape (N, {self.total_dim}), got {z_c.shape}")
        if v_c.ndim != 2 or v_c.shape != (z_c.shape[0], self.k_dim):
            raise ValueError(f"Expected velocities shape ({z_c.shape[0]}, {self.k_dim}), got {v_c.shape}")

        out_rmse = ctypes.c_double(0.0)
        rc = _lib.ssystem_discover_from_velocity(
            self._handle,
            z_c.ctypes.data_as(_c_double_p),
            v_c.ctypes.data_as(_c_double_p),
            z_c.shape[0],
            float(kappa),
            float(lambda_reg),
            1 if use_l0 else 0,
            ctypes.byref(out_rmse),
        )
        if rc != 0:
            raise RuntimeError(f"ssystem_discover_from_velocity failed with code {rc}")
        return float(out_rmse.value)

    def discover_weak_form(
        self,
        times: Union[np.ndarray, Sequence[float]],
        snapshots: Union[Sequence[np.ndarray], np.ndarray],
        cell_counts: Optional[Sequence[int]] = None,
        growth_rates: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
        n_1d_per_dim: int = 8,
        n_manifold: int = 12,
        lambda_l1: float = 0.0015,
        lambda_l2: float = 1e-4,
        max_self_order: float = 0.65,
        learn_diffusion: bool = True,
        learn_h_orders: bool = False,
        learn_growth_scale: bool = True,
    ) -> Tuple[float, float]:
        """Discovers sparse S-system laws from unpaired single-cell snapshots via weak-form continuity.

        Supports optional per-cell proliferation/death rates `growth_rates`, Elastic-Net `lambda_l2`,
        dissipative self-order cap `max_self_order`, and per-module diagonal diffusivity `last_diffusion_per_module`.
        """
        t_c = np.ascontiguousarray(times, dtype=np.float64)
        if t_c.ndim != 1 or t_c.shape[0] < 2:
            raise ValueError("times must be a 1D array with at least 2 timestamps")

        if cell_counts is None:
            if not isinstance(snapshots, (list, tuple)) and not (isinstance(snapshots, np.ndarray) and snapshots.ndim == 3):
                raise ValueError("Provide either a list of per-timepoint (N_m, D) arrays or pass `cell_counts`.")
            snap_list = [np.ascontiguousarray(s, dtype=np.float64) for s in snapshots]
            if len(snap_list) != t_c.shape[0]:
                raise ValueError("Number of snapshots must match len(times)")
            for idx, arr in enumerate(snap_list):
                if arr.ndim != 2 or arr.shape[1] != self.total_dim:
                    raise ValueError(f"Snapshot {idx} expected shape (N_m, {self.total_dim}), got {arr.shape}")
            counts_c = np.ascontiguousarray([arr.shape[0] for arr in snap_list], dtype=np.uintp)
            states_c = np.ascontiguousarray(np.vstack(snap_list), dtype=np.float64)
        else:
            counts_c = np.ascontiguousarray(cell_counts, dtype=np.uintp)
            states_c = np.ascontiguousarray(snapshots, dtype=np.float64)
            if counts_c.shape != t_c.shape or states_c.ndim != 2 or states_c.shape[1] != self.total_dim:
                raise ValueError("cell_counts/snapshots dimensions mismatch")
            if int(np.sum(counts_c)) != states_c.shape[0]:
                raise ValueError("sum(cell_counts) must equal states.shape[0]")

        gr_c: Optional[np.ndarray] = None
        if growth_rates is not None:
            if isinstance(growth_rates, (list, tuple)):
                gr_c = np.ascontiguousarray(np.concatenate([np.asarray(g, dtype=np.float64).ravel() for g in growth_rates]))
            else:
                gr_c = np.ascontiguousarray(growth_rates, dtype=np.float64).ravel()
            if gr_c.shape != (states_c.shape[0],):
                raise ValueError(f"growth_rates must have total length {states_c.shape[0]}, got {gr_c.shape}")

        out_rmse = ctypes.c_double(0.0)
        out_diff = ctypes.c_double(0.0)
        out_diff_vec = np.zeros(self.k_dim, dtype=np.float64)
        out_gscale = ctypes.c_double(0.0)

        rc = _lib.ssystem_discover_weak_form_full(
            self._handle,
            t_c.ctypes.data_as(_c_double_p),
            counts_c.ctypes.data_as(_c_usize_p),
            t_c.shape[0],
            states_c.ctypes.data_as(_c_double_p),
            gr_c.ctypes.data_as(_c_double_p) if gr_c is not None else None,
            states_c.shape[0],
            int(n_1d_per_dim),
            int(n_manifold),
            float(lambda_l1),
            float(lambda_l2),
            float(max_self_order),
            1 if learn_diffusion else 0,
            1 if learn_h_orders else 0,
            1 if learn_growth_scale else 0,
            ctypes.byref(out_rmse),
            ctypes.byref(out_diff),
            out_diff_vec.ctypes.data_as(_c_double_p),
            ctypes.byref(out_gscale),
        )
        if rc != 0:
            raise RuntimeError(f"ssystem_discover_weak_form_full failed with code {rc}")
        self.last_growth_scale = float(out_gscale.value) if gr_c is not None else 0.0
        self.last_diffusion_per_module = out_diff_vec
        return float(out_rmse.value), float(out_diff.value)
