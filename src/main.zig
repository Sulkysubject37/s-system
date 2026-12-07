const std = @import("std");
const math = std.math;
const SSystem = @import("s_system.zig").SSystem;
const DynamicalEngine = @import("dynamical_engine.zig").DynamicalEngine;
const integrator = @import("integrator.zig");
const weak_form = @import("weak_form.zig");
const sr3_mod = @import("sr3.zig");
const stream_io = @import("stream_io.zig");
const cli_io = @import("cli_io.zig");

extern fn clock() c_long;

const CliOptions = struct {
    n_1d: ?usize = null,
    n_manifold: ?usize = null,
    enable_adapt_cv: bool = true,
    hom_reg: f64 = 0.0,
    lambda_l1: ?f64 = null,
    lambda_l2: ?f64 = null,
    prune_tol: f64 = 0.25,
    seed: u64 = 42,
    knockouts: []const []const u8 = &.{},
    perturbs: []const cli_io.PerturbSpec = &.{},
    out_json: ?[]const u8 = null,
    out_g: ?[]const u8 = null,
    out_pred: ?[]const u8 = null,
};

fn printUsage() void {
    std.debug.print(
        \\Usage: s-system-cli <command> [options]
        \\
        \\Commands:
        \\  inspect     Inspect streaming single-cell files (dimensions, columns, timepoints)
        \\  run         Discover sparse S-system & forecast cell clouds from single-cell files
        \\  velocity    Infer sparse S-system from static M=1 (state, dstate/dt) measurements
        \\  simulate    Forward-simulate cell states from a saved model JSON with perturbations
        \\  gse147405   Run GSE147405 A549 TGFB1 (.csv.gz) interpolation/extrapolation benchmark
        \\  larry       Run Weinreb LARRY (.h5ad) streaming interpolation/extrapolation benchmark
        \\  bench       Run synthetic dynamic-K edge-recovery benchmark (alias: k16)
        \\  demo        Run self-contained SIMD, DP54 memory, and weak-form verification demo
        \\  help        Show this usage message
        \\
        \\`run` options:
        \\  --csv <mat> --meta <meta>               Stream genes x cells CSV/TSV(.gz) + metadata
        \\  --mtx <mat> --features <f> --barcodes <b> --meta <meta>   Stream 10x MTX(.gz)
        \\  --h5ad <file.h5ad>                      Stream read-only AnnData CSR via libhdf5
        \\  --table <cells.csv>                     Load precomputed cells x features CSV/TSV(.gz)
        \\  --time-col <col>                        Timepoint label column (default: Time)
        \\  --count-col <col|none>                  Library depth column or `none` (default: nCount_RNA)
        \\  --lib-scale <val>                       Library normalization target (0 disables; default 10000 CSV/MTX, 0 H5AD/table)
        \\  --no-log1p | --raw | --expm1            Normalization transforms
        \\  --module <Name:G1,G2,...>               Repeatable marker gene module definition
        \\  --auto-k <K>                            Discover K temporal programs natively (F-stat + KMeans)
        \\  --anchor <col>                          Repeatable numeric metadata/.obs anchor column (P > 0)
        \\  --growth-col <col>                      Numeric metadata/.obs cell growth/death rate column
        \\  --time <label=val>                      Repeatable timepoint label -> numeric time mapping
        \\  --train <l1,l2,...>                     Comma-separated training labels (default: all)
        \\  --ic <label> --target <label>           Initial cloud & holdout comparison labels
        \\  --n-1d <N> --n-manifold <N>             Test function bank sizes (0 = auto)
        \\  --no-adapt                              Disable internal CV timescale adaptation
        \\  --lambda-l1 <v> --lambda-l2 <v> --hom-reg <v> --prune-tol <v> --seed <u>
        \\  --knockout <mod>                        Zero synthesis rate alpha_i during forward rollout
        \\  --perturb <col=val>                     Clamp module or anchor state during rollout
        \\  --out-json <path> --out-g <path> --out-pred <path>
        \\
        \\`velocity` options:
        \\  --table <csv> --state-cols c1,c2,... --vel-cols v1,v2,...
        \\  --state <csv> --vel <csv>               Separate numeric matrices (first row headers)
        \\  --kappa <v> --lambda-l1 <v> --out-json <path> --out-g <path>
        \\
        \\`simulate` options:
        \\  --model <model.json> --init <cells.csv> --out <pred.csv>
        \\  --dt <step> --steps <N> [--time-span <T>] [--t-ic <t>] [--t0 <t>] [--det] [--seed <u>]
        \\  [--scale-by-model] [--knockout <mod>] [--perturb <col=val>]
        \\
        \\`inspect` options:
        \\  --csv <mat> [--meta <meta>]             Inspect genes x cells CSV/TSV(.gz) [+ metadata]
        \\  --mtx <mat> --features <f> --barcodes <b> [--meta <meta>]   Inspect 10x MTX(.gz)
        \\  --h5ad <file.h5ad>                      Inspect AnnData HDF5 structure (/X, /obs, /var)
        \\  --table <cells.csv>                     Inspect cells x features CSV/TSV(.gz)
        \\  --time-col <col>                        Inspect value counts for a metadata/table column
        \\  --limit <N>                             Max sample genes/features to display (default: 12)
        \\
    , .{});
}

fn nextArgRequired(arg_it: anytype, flag: []const u8) ![]const u8 {
    return arg_it.next() orelse {
        std.debug.print("Missing value for {s}\n", .{flag});
        return error.MissingFlagValue;
    };
}

fn parseSplitList(allocator: std.mem.Allocator, raw: []const u8) ![]const []const u8 {
    var out = std.ArrayListUnmanaged([]const u8).empty;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |tok| {
        const tr = std.mem.trim(u8, tok, " \t");
        if (tr.len > 0) try out.append(allocator, tr);
    }
    return try out.toOwnedSlice(allocator);
}

fn parsePerturbArg(raw: []const u8) !cli_io.PerturbSpec {
    const eq_pos = std.mem.indexOfScalar(u8, raw, '=') orelse return error.InvalidPerturbSpec;
    return cli_io.PerturbSpec{
        .target = std.mem.trim(u8, raw[0..eq_pos], " \t"),
        .value = try std.fmt.parseFloat(f64, std.mem.trim(u8, raw[eq_pos + 1 ..], " \t")),
    };
}

fn parseLandmarksAndFlags(arg_it: anytype) !CliOptions {
    var out = CliOptions{};
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--n-1d")) {
            const val = try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10);
            out.n_1d = if (val == 0) null else val;
        } else if (std.mem.eql(u8, arg, "--n-manifold")) {
            const val = try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10);
            out.n_manifold = if (val == 0) null else val;
        } else if (std.mem.eql(u8, arg, "--no-adapt")) {
            out.enable_adapt_cv = false;
        } else if (std.mem.eql(u8, arg, "--hom-reg")) {
            out.hom_reg = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--lambda-l1")) {
            out.lambda_l1 = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--lambda-l2")) {
            out.lambda_l2 = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--out-json")) {
            out.out_json = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--out-g")) {
            out.out_g = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--out-pred")) {
            out.out_pred = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return error.HelpRequested;
        } else {
            std.debug.print("Unknown flag: {s}\n", .{arg});
            return error.UnknownFlag;
        }
    }
    return out;
}

fn runStandaloneCohort(
    allocator: std.mem.Allocator,
    cohort: *const stream_io.LoadedCohort,
    label: []const u8,
    mod_names: []const []const u8,
    anc_names: []const []const u8,
    train_indices: []const usize,
    ic_idx: usize,
    dt_fwd: f64,
    target_idx: usize,
    lambda_l1: f64,
    load_ms: f64,
    opts: CliOptions,
) !void {
    const k = cohort.num_modules;
    const p = cohort.num_anchors;
    const d = cohort.total_dim;
    var offsets = try allocator.alloc(usize, cohort.num_timepoints + 1);
    defer allocator.free(offsets);
    offsets[0] = 0;
    for (0..cohort.num_timepoints) |m| offsets[m + 1] = offsets[m] + cohort.cell_counts[m];

    var tr_n: usize = 0;
    for (train_indices) |ti| tr_n += cohort.cell_counts[ti];
    const tr_times = try allocator.alloc(f64, train_indices.len);
    defer allocator.free(tr_times);
    const tr_counts = try allocator.alloc(usize, train_indices.len);
    defer allocator.free(tr_counts);
    const tr_states = try allocator.alloc(f64, tr_n * d);
    defer allocator.free(tr_states);
    const tr_growth: ?[]f64 = if (cohort.growth_rates != null) try allocator.alloc(f64, tr_n) else null;
    defer if (tr_growth) |tg| allocator.free(tg);

    var cur: usize = 0;
    for (train_indices, 0..) |ti, pos| {
        tr_times[pos] = cohort.times[ti];
        tr_counts[pos] = cohort.cell_counts[ti];
        const s0 = offsets[ti] * d;
        const s1 = offsets[ti + 1] * d;
        @memcpy(tr_states[cur * d .. (cur + cohort.cell_counts[ti]) * d], cohort.states[s0..s1]);
        if (cohort.growth_rates) |cg| {
            @memcpy(tr_growth.?[cur .. cur + cohort.cell_counts[ti]], cg[offsets[ti]..offsets[ti + 1]]);
        }
        cur += cohort.cell_counts[ti];
    }

    var ds = try weak_form.SnapshotDataset.initWithGrowth(allocator, tr_times, tr_counts, tr_states, tr_growth, d);
    defer ds.deinit();
    var model = try SSystem.initRegularized(allocator, k, p, 0.15);
    defer model.deinit();

    const ft0 = clock();
    const res = try weak_form.discoverWeakFormAdaptive(allocator, &model, &ds, opts.n_1d, opts.n_manifold, .{
        .lambda_l1 = opts.lambda_l1 orelse lambda_l1,
        .lambda_l2 = opts.lambda_l2 orelse 1e-4,
        .prune_tol = opts.prune_tol,
        .max_self_order = 0.65,
        .hom_reg = opts.hom_reg,
        .learn_diffusion = true,
        .learn_growth_scale = (tr_growth != null),
    }, opts.enable_adapt_cv);
    const metrics = res.metrics;
    const fit_ms = @as(f64, @floatFromInt(clock() - ft0)) / 1000.0;

    const n_ic = cohort.cell_counts[ic_idx];
    const n_tg = cohort.cell_counts[target_idx];
    const total_cells = cohort.totalCells();
    const ic_slice = cohort.states[offsets[ic_idx] * d .. offsets[ic_idx + 1] * d];
    const tg_slice = cohort.states[offsets[target_idx] * d .. offsets[target_idx + 1] * d];
    const pred_soa = try allocator.alloc(f64, d * n_ic);
    defer allocator.free(pred_soa);
    const pred = try allocator.alloc(f64, n_ic * d);
    defer allocator.free(pred);

    const diff_full = try allocator.alloc(f64, k);
    defer allocator.free(diff_full);
    for (0..k) |i| {
        diff_full[i] = if (i < metrics.num_diff_modules) metrics.diffusion_per_module[i] else metrics.estimated_diffusion;
    }

    for (0..d) |j| {
        const src_off = j * total_cells + offsets[ic_idx];
        @memcpy(pred_soa[j * n_ic .. (j + 1) * n_ic], cohort.soa_states[src_off .. src_off + n_ic]);
    }

    var sim_model = try SSystem.initRegularized(allocator, k, p, model.reg_floor);
    defer sim_model.deinit();
    @memcpy(sim_model.alpha, model.alpha);
    @memcpy(sim_model.beta, model.beta);
    @memcpy(sim_model.g_matrix, model.g_matrix);
    @memcpy(sim_model.h_matrix, model.h_matrix);
    @memcpy(sim_model.conf_rate, model.conf_rate);
    @memcpy(sim_model.conf_center, model.conf_center);
    @memcpy(sim_model.conf_scale, model.conf_scale);

    try cli_io.applyInterventions(&sim_model, pred_soa, n_ic, mod_names, anc_names, opts.knockouts, opts.perturbs);

    const dt_eff = weak_form.adaptedForwardSpan(cohort.times[ic_idx], dt_fwd, tr_times[0], res.selected_adapt_rate);
    const st0 = clock();
    const n_steps: usize = @max(@as(usize, @intFromFloat(@round(dt_eff / 0.02))), 1);
    try integrator.propagateSSystemSoA(
        allocator,
        &sim_model,
        pred_soa,
        n_ic,
        dt_eff / @as(f64, @floatFromInt(n_steps)),
        n_steps,
        diff_full,
        opts.seed,
        true,
    );
    for (0..n_ic) |c| {
        for (0..d) |j| pred[c * d + j] = pred_soa[j * n_ic + c];
    }
    const sde_ms = @as(f64, @floatFromInt(clock() - st0)) / 1000.0;

    const w1_null = try weak_form.computeCloudW1(ic_slice, tg_slice, n_ic, n_tg, d, k, allocator);
    const w1_ss = try weak_form.computeCloudW1(pred, tg_slice, n_ic, n_tg, d, k, allocator);

    std.debug.print("\n  [{s}] K={d} P={d} | Bank={d}x1D+{d}xMan | AdaptR={d:.1} | Streamed={d:.2} ms ({d} cells) | WeakFit={d:.2} ms | SDE={d:.2} ms\n", .{
        label, k, p, res.num_1d_funcs, res.num_manifold_funcs, res.selected_adapt_rate, load_ms, cohort.totalCells(), fit_ms, sde_ms,
    });
    if (tr_growth != null) {
        std.debug.print("    GrowthScale={d:.4} | WeakRMSE={d:.5} | Persistence W1={d:.4} -> S-System W1={d:.4}\n", .{
            metrics.estimated_growth_scale, metrics.weak_residual_rmse, w1_null, w1_ss,
        });
    } else {
        std.debug.print("    WeakRMSE={d:.5} | Persistence W1={d:.4} -> S-System W1={d:.4}\n", .{ metrics.weak_residual_rmse, w1_null, w1_ss });
    }
    std.debug.print("    Sparse Kinetic Matrix G (rows=target):\n", .{});
    for (0..k) |i| {
        std.debug.print("      {s: <12} (a={d:.3}, b={d:.3}, D={d:.4}): [", .{ mod_names[i], model.alpha[i], model.beta[i], diff_full[i] });
        for (0..d) |j| {
            std.debug.print("{d:.3}", .{model.g_matrix[i * d + j]});
            if (j + 1 < d) std.debug.print(", ", .{});
        }
        std.debug.print("]\n", .{});
    }

    const col_names = try allocator.alloc([]const u8, d);
    defer allocator.free(col_names);
    for (0..k) |i| col_names[i] = mod_names[i];
    for (0..p) |pi| col_names[k + pi] = anc_names[pi];

    if (opts.out_json) |jp| {
        try cli_io.writeModelJson(allocator, jp, &model, mod_names, anc_names, cohort.module_scales, diff_full, .{
            .weak_rmse = metrics.weak_residual_rmse,
            .persistence_w1 = w1_null,
            .predicted_w1 = w1_ss,
            .growth_scale = metrics.estimated_growth_scale,
            .adapt_rate = res.selected_adapt_rate,
        });
    }
    if (opts.out_g) |gp| {
        try cli_io.writeMatrixCsv(allocator, gp, mod_names, col_names, model.g_matrix, k, d);
    }
    if (opts.out_pred) |pp| {
        try cli_io.writeCellsCsv(allocator, pp, col_names, pred, n_ic, d);
    }
}

fn runCliGse147405(allocator: std.mem.Allocator, arg_it: anytype) !void {
    const opts = parseLandmarksAndFlags(arg_it) catch |err| {
        if (err == error.HelpRequested) return;
        return err;
    };
    const mods = [_]stream_io.ModuleSpec{
        .{ .name = "Epithelial", .genes = &.{ "CDH1", "EPCAM", "KRT19", "KRT8", "CLDN4", "ELF3" } },
        .{ .name = "Early_TGFb", .genes = &.{ "SNAI1", "SERPINE1", "COL1A1", "CTGF", "TGFBI" } },
        .{ .name = "Mesenchymal", .genes = &.{ "VIM", "FN1", "SPARC", "TGFB1", "ACTA2", "MMP2" } },
        .{ .name = "CellCycle", .genes = &.{ "MKI67", "CDK1", "PCNA", "TOP2A", "CCNB1", "UBE2C" } },
    };
    const mnames = [_][]const u8{ "Epithelial", "Early_TGFb", "Mesenchymal", "CellCycle" };
    const tspecs = [_]stream_io.TimeLabelSpec{
        .{ .label = "0d", .time = 0.0 },
        .{ .label = "8h", .time = 1.0 / 3.0 },
        .{ .label = "1d", .time = 1.0 },
        .{ .label = "3d", .time = 3.0 },
        .{ .label = "7d", .time = 7.0 },
    };
    const scale_tr = [_][]const u8{ "0d", "8h", "1d", "3d" };
    const t0 = clock();
    var cohort = try stream_io.loadCsvCohort(
        allocator,
        "data/gse147405/GSE147405_A549_TGFB1_TimeCourse_UMI_matrix.csv.gz",
        "data/gse147405/GSE147405_A549_TGFB1_TimeCourse_metadata.csv.gz",
        "Time",
        "nCount_RNA",
        &mods,
        &tspecs,
        .{ .lib_scale = 1e4, .use_log1p = true, .scale_train_labels = &scale_tr },
    );
    defer cohort.deinit();
    const load_ms = @as(f64, @floatFromInt(clock() - t0)) / 1000.0;

    std.debug.print("\n=== PURE ZIG STREAMING: GSE147405 A549 TGFB1 (.csv.gz, 0 Python) ===", .{});
    const interp_tr = [_]usize{ 0, 1, 2, 4 };
    var interp_opts = opts;
    interp_opts.enable_adapt_cv = false;
    interp_opts.out_json = null;
    interp_opts.out_g = null;
    interp_opts.out_pred = null;
    try runStandaloneCohort(allocator, &cohort, "INTERP 0d,8h,1d,7d -> 3d", &mnames, &.{}, &interp_tr, 2, 2.0, 3, 0.0015, load_ms, interp_opts);
    const extrap_tr = [_]usize{ 0, 1, 2, 3 };
    try runStandaloneCohort(allocator, &cohort, "EXTRAP 0d..3d -> 7d", &mnames, &.{}, &extrap_tr, 3, 4.0, 4, 0.0015, load_ms, opts);
}

fn runCliLarry(allocator: std.mem.Allocator, arg_it: anytype) !void {
    const opts = parseLandmarksAndFlags(arg_it) catch |err| {
        if (err == error.HelpRequested) return;
        return err;
    };
    const mods = [_]stream_io.ModuleSpec{
        .{ .name = "HSPC", .genes = &.{ "Cd34", "Procr", "Meis1", "Hlf", "Flt3" } },
        .{ .name = "Neutro", .genes = &.{ "Mpo", "Elane", "S100a8", "S100a9", "Ngp" } },
        .{ .name = "Mono", .genes = &.{ "Csf1r", "Irf8", "Klf4", "Ccr2", "Ly6c2" } },
        .{ .name = "Baso_Mast", .genes = &.{ "Gata2", "Ms4a2", "Cpa3", "Mcpt8", "Prss34" } },
    };
    const mnames = [_][]const u8{ "HSPC", "Neutro", "Mono", "Baso_Mast" };
    const tspecs = [_]stream_io.TimeLabelSpec{
        .{ .label = "2", .time = 2.0 },
        .{ .label = "4", .time = 4.0 },
        .{ .label = "6", .time = 6.0 },
    };
    const scale_tr = [_][]const u8{ "2", "4" };
    const t0 = clock();
    var cohort = try stream_io.loadH5adCohortReadOnly(
        allocator,
        "data/larry_subsampled.h5ad",
        "time_info",
        &mods,
        &tspecs,
        .{ .lib_scale = 0.0, .use_log1p = true, .scale_train_labels = &scale_tr },
    );
    defer cohort.deinit();
    const load_ms = @as(f64, @floatFromInt(clock() - t0)) / 1000.0;

    std.debug.print("\n=== PURE ZIG READ-ONLY H5AD STREAMING: Weinreb LARRY (libhdf5, 0 Python) ===", .{});
    const interp_tr = [_]usize{ 0, 2 };
    var interp_opts = opts;
    interp_opts.enable_adapt_cv = false;
    interp_opts.out_json = null;
    interp_opts.out_g = null;
    interp_opts.out_pred = null;
    try runStandaloneCohort(allocator, &cohort, "POP INTERP Day 2,6 -> 4", &mnames, &.{}, &interp_tr, 0, 2.0, 1, 0.001, load_ms, interp_opts);
    const extrap_tr = [_]usize{ 0, 1 };
    try runStandaloneCohort(allocator, &cohort, "POP EXTRAP Day 2,4 -> 6", &mnames, &.{}, &extrap_tr, 1, 2.0, 2, 0.001, load_ms, opts);
}

fn runCliDynamicBench(allocator: std.mem.Allocator, arg_it: anytype, default_k: usize) !void {
    var k: usize = default_k;
    var m_tp: usize = 8;
    var cells_per_tp: usize = 900;
    var n_1d_opt: ?usize = null;
    var n_man_opt: ?usize = null;
    var iid_init = true;
    var lambda_l1: f64 = 0.0002;

    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--k")) {
            k = @max(try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10), 2);
        } else if (std.mem.eql(u8, arg, "--cells")) {
            cells_per_tp = @max(try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10), 50);
        } else if (std.mem.eql(u8, arg, "--timepoints")) {
            m_tp = @max(try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10), 3);
        } else if (std.mem.eql(u8, arg, "--n-1d")) {
            const val = try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10);
            n_1d_opt = if (val == 0) null else val;
        } else if (std.mem.eql(u8, arg, "--n-manifold")) {
            const val = try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10);
            n_man_opt = if (val == 0) null else val;
        } else if (std.mem.eql(u8, arg, "--lambda-l1")) {
            lambda_l1 = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--correlated")) {
            iid_init = false;
        } else if (std.mem.eql(u8, arg, "--iid")) {
            iid_init = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else {
            std.debug.print("Unknown flag for bench: {s}\n", .{arg});
            return error.UnknownFlag;
        }
    }

    const total_cells = m_tp * cells_per_tp;
    var true_sys = try SSystem.initRegularized(allocator, k, 0, 0.05);
    defer true_sys.deinit();

    for (0..k) |i| {
        const fi = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(k));
        true_sys.alpha[i] = 1.6 + 1.2 * fi;
        true_sys.beta[i] = 0.85 + 0.55 * @as(f64, @floatFromInt((i * 5) % k)) / @as(f64, @floatFromInt(k));
        true_sys.h_matrix[i * k + i] = 1.0;
        const src = (i + k - 1) % k;
        true_sys.g_matrix[i * k + src] = if (i % 2 == 0) -0.70 else 0.85;
    }

    var prng = std.Random.DefaultPrng.init(202616 + @as(u64, @intCast(k)));
    const rng = prng.random();
    const times = try allocator.alloc(f64, m_tp);
    defer allocator.free(times);
    const counts = try allocator.alloc(usize, m_tp);
    defer allocator.free(counts);
    const states = try allocator.alloc(f64, total_cells * k);
    defer allocator.free(states);
    const cell_soa = try allocator.alloc(f64, k * cells_per_tp);
    defer allocator.free(cell_soa);
    const diff_true = try allocator.alloc(f64, k);
    defer allocator.free(diff_true);
    @memset(diff_true, 0.02);

    const dt_sim: f64 = 0.02;
    const steps_per_tp: usize = 15;
    for (0..m_tp) |m| {
        times[m] = @as(f64, @floatFromInt(m * steps_per_tp)) * dt_sim;
        counts[m] = cells_per_tp;
        if (iid_init) {
            for (0..k * cells_per_tp) |idx| cell_soa[idx] = 0.3 + 2.6 * rng.float(f64);
        } else {
            for (0..cells_per_tp) |c| {
                const l0 = rng.float(f64);
                const l1 = rng.float(f64);
                const l2 = rng.float(f64);
                const l3 = rng.float(f64);
                const latents = [_]f64{ l0, l1, l2, l3 };
                for (0..k) |j| {
                    const lv = latents[j % 4];
                    cell_soa[j * cells_per_tp + c] = 0.35 + 2.3 * (0.55 * lv + 0.45 * rng.float(f64));
                }
            }
        }
        if (m > 0) {
            try integrator.propagateSSystemSoA(allocator, &true_sys, cell_soa, cells_per_tp, dt_sim, m * steps_per_tp, diff_true, @as(u64, 100 + m), true);
        }
        for (0..cells_per_tp) |c| {
            for (0..k) |j| states[(m * cells_per_tp + c) * k + j] = cell_soa[j * cells_per_tp + c];
        }
    }

    var ds = try weak_form.SnapshotDataset.init(allocator, times, counts, states, k);
    defer ds.deinit();
    var disc = try SSystem.initRegularized(allocator, k, 0, 0.05);
    defer disc.deinit();

    const ft0 = clock();
    const res = try weak_form.discoverWeakFormAdaptive(allocator, &disc, &ds, n_1d_opt, n_man_opt, .{
        .lambda_l1 = lambda_l1,
        .lambda_l2 = 1e-4,
        .prune_tol = 0.15,
        .max_self_order = 0.65,
        .learn_diffusion = true,
    }, false);
    const metrics = res.metrics;
    const fit_ms = @as(f64, @floatFromInt(clock() - ft0)) / 1000.0;

    var tp: usize = 0;
    var fp: usize = 0;
    var fn_cnt: usize = 0;
    var sum_sq_err: f64 = 0.0;
    for (0..k * k) |idx| {
        const tv = true_sys.g_matrix[idx];
        const ev = disc.g_matrix[idx];
        const err = ev - tv;
        sum_sq_err += err * err;
        const is_t = (@abs(tv) > 0.1);
        const is_p = (@abs(ev) > 0.1);
        if (is_t and is_p and (tv * ev > 0.0)) {
            tp += 1;
        } else if (is_p) {
            fp += 1;
        } else if (is_t) {
            fn_cnt += 1;
        }
    }
    const g_rmse = math.sqrt(sum_sq_err / @as(f64, @floatFromInt(k * k)));
    const prec = if (tp + fp > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fp)) else 0.0;
    const rec = if (tp + fn_cnt > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fn_cnt)) else 0.0;

    std.debug.print("\n=== DYNAMIC K={d} BENCHMARK (M={d}, N={d} cells, {d} candidate edges | Bank={d}x1D+{d}xMan) ===\n", .{
        k, m_tp, total_cells, k * k, res.num_1d_funcs, res.num_manifold_funcs,
    });
    std.debug.print("  WeakFit={d:.2} ms ({d} iters) | WeakRMSE={d:.5} | G_RMSE={d:.4}\n", .{ fit_ms, metrics.iterations, metrics.weak_residual_rmse, g_rmse });
    std.debug.print("  Signed Edge Recovery: TP={d}/{d}, FP={d}, FN={d} | Precision={d:.3}, Recall={d:.3}\n", .{ tp, k, fp, fn_cnt, prec, rec });
}

fn runCliDataset(allocator: std.mem.Allocator, arg_it: anytype) !void {
    const Format = enum { csv, mtx, h5ad, table };
    var fmt: ?Format = null;
    var data_path: ?[]const u8 = null;
    var meta_path: ?[]const u8 = null;
    var feat_path: ?[]const u8 = null;
    var barc_path: ?[]const u8 = null;
    var time_col: []const u8 = "Time";
    var count_col: ?[]const u8 = "nCount_RNA";
    var growth_col: ?[]const u8 = null;
    var lib_scale_opt: ?f64 = null;
    var use_log1p: bool = true;
    var use_expm1: bool = false;
    var auto_k: ?usize = null;
    var train_str: ?[]const u8 = null;
    var ic_lbl: ?[]const u8 = null;
    var target_lbl: ?[]const u8 = null;
    var opts = CliOptions{};

    var mod_specs = std.ArrayListUnmanaged(stream_io.ModuleSpec).empty;
    defer mod_specs.deinit(allocator);
    var mod_names = std.ArrayListUnmanaged([]const u8).empty;
    defer mod_names.deinit(allocator);
    var anc_cols = std.ArrayListUnmanaged([]const u8).empty;
    defer anc_cols.deinit(allocator);
    var t_specs = std.ArrayListUnmanaged(stream_io.TimeLabelSpec).empty;
    defer t_specs.deinit(allocator);
    var knockouts = std.ArrayListUnmanaged([]const u8).empty;
    defer knockouts.deinit(allocator);
    var perturbs = std.ArrayListUnmanaged(cli_io.PerturbSpec).empty;
    defer perturbs.deinit(allocator);

    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--csv")) {
            fmt = .csv;
            data_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--h5ad")) {
            fmt = .h5ad;
            data_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--mtx")) {
            fmt = .mtx;
            data_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--table")) {
            fmt = .table;
            data_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--meta")) {
            meta_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--features")) {
            feat_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--barcodes")) {
            barc_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--time-col")) {
            time_col = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--count-col")) {
            const v = try nextArgRequired(arg_it, arg);
            count_col = if (std.mem.eql(u8, v, "none")) null else v;
        } else if (std.mem.eql(u8, arg, "--growth-col")) {
            growth_col = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--anchor")) {
            try anc_cols.append(allocator, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--lib-scale")) {
            lib_scale_opt = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--no-log1p")) {
            use_log1p = false;
        } else if (std.mem.eql(u8, arg, "--raw")) {
            use_log1p = false;
            lib_scale_opt = 0.0;
        } else if (std.mem.eql(u8, arg, "--expm1")) {
            use_expm1 = true;
        } else if (std.mem.eql(u8, arg, "--auto-k")) {
            auto_k = @max(try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10), 1);
        } else if (std.mem.eql(u8, arg, "--module")) {
            const spec_str = try nextArgRequired(arg_it, arg);
            const colon = std.mem.indexOfScalar(u8, spec_str, ':');
            if (colon) |col_pos| {
                const mname = spec_str[0..col_pos];
                const glist = spec_str[col_pos + 1 ..];
                try mod_names.append(allocator, mname);
                try mod_specs.append(allocator, .{ .name = mname, .genes = try parseSplitList(allocator, glist) });
            } else {
                // Single column name shortcut (for `--table`)
                try mod_names.append(allocator, spec_str);
                const g_arr = try allocator.alloc([]const u8, 1);
                g_arr[0] = spec_str;
                try mod_specs.append(allocator, .{ .name = spec_str, .genes = g_arr });
            }
        } else if (std.mem.eql(u8, arg, "--time")) {
            const ts = try nextArgRequired(arg_it, arg);
            const eq_pos = std.mem.indexOfScalar(u8, ts, '=') orelse return error.InvalidTimeSpec;
            const tval = try std.fmt.parseFloat(f64, ts[eq_pos + 1 ..]);
            try t_specs.append(allocator, .{ .label = ts[0..eq_pos], .time = tval });
        } else if (std.mem.eql(u8, arg, "--train")) {
            train_str = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--ic")) {
            ic_lbl = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--target")) {
            target_lbl = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--n-1d")) {
            const val = try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10);
            opts.n_1d = if (val == 0) null else val;
        } else if (std.mem.eql(u8, arg, "--n-manifold")) {
            const val = try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10);
            opts.n_manifold = if (val == 0) null else val;
        } else if (std.mem.eql(u8, arg, "--no-adapt")) {
            opts.enable_adapt_cv = false;
        } else if (std.mem.eql(u8, arg, "--hom-reg")) {
            opts.hom_reg = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--lambda-l1")) {
            opts.lambda_l1 = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--lambda-l2")) {
            opts.lambda_l2 = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--prune-tol")) {
            opts.prune_tol = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--seed")) {
            opts.seed = try std.fmt.parseInt(u64, try nextArgRequired(arg_it, arg), 10);
        } else if (std.mem.eql(u8, arg, "--knockout")) {
            try knockouts.append(allocator, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--perturb")) {
            try perturbs.append(allocator, try parsePerturbArg(try nextArgRequired(arg_it, arg)));
        } else if (std.mem.eql(u8, arg, "--out-json")) {
            opts.out_json = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--out-g")) {
            opts.out_g = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--out-pred")) {
            opts.out_pred = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else {
            std.debug.print("Unknown flag for `run`: {s}\n", .{arg});
            return error.UnknownFlag;
        }
    }

    opts.knockouts = knockouts.items;
    opts.perturbs = perturbs.items;

    const chosen_fmt = fmt orelse return error.MissingInputFormat;
    const in_path = data_path orelse return error.MissingInputPath;
    if (t_specs.items.len < 2) return error.InsufficientTimepoints;

    var tr_indices = std.ArrayListUnmanaged(usize).empty;
    defer tr_indices.deinit(allocator);
    var tr_labels_list = std.ArrayListUnmanaged([]const u8).empty;
    defer tr_labels_list.deinit(allocator);
    if (train_str) |ts| {
        var sit = std.mem.splitScalar(u8, ts, ',');
        while (sit.next()) |lbl| {
            const tr_l = std.mem.trim(u8, lbl, " \t");
            if (tr_l.len == 0) continue;
            var found = false;
            for (t_specs.items, 0..) |spec, idx| {
                if (std.mem.eql(u8, spec.label, tr_l)) {
                    try tr_indices.append(allocator, idx);
                    try tr_labels_list.append(allocator, tr_l);
                    found = true;
                    break;
                }
            }
            if (!found) {
                std.debug.print("Unknown training time label: {s}\n", .{tr_l});
                return error.UnknownTimeLabel;
            }
        }
    } else {
        for (0..t_specs.items.len) |idx| {
            try tr_indices.append(allocator, idx);
            try tr_labels_list.append(allocator, t_specs.items[idx].label);
        }
    }

    const def_lib_scale: f64 = switch (chosen_fmt) {
        .csv, .mtx => 1e4,
        .h5ad, .table => 0.0,
    };
    const preproc = stream_io.PreprocOptions{
        .lib_scale = lib_scale_opt orelse def_lib_scale,
        .use_log1p = use_log1p,
        .use_expm1 = use_expm1,
        .scale_train_labels = tr_labels_list.items,
        .anchor_cols = anc_cols.items,
        .growth_col = growth_col,
    };

    const t0 = clock();
    var auto_res_opt: ?stream_io.AutoModuleResult = null;
    defer if (auto_res_opt) |*ar| ar.deinit();

    if (mod_specs.items.len == 0) {
        const ak = auto_k orelse return error.MissingModulesOrAutoK;
        if (chosen_fmt == .table) return error.AutoKUnsupportedForTable;
        auto_res_opt = switch (chosen_fmt) {
            .csv => try stream_io.discoverAutoModulesCsv(allocator, in_path, meta_path orelse return error.MissingMetaPath, time_col, count_col, tr_labels_list.items, ak, preproc),
            .mtx => try stream_io.discoverAutoModulesMtx(allocator, in_path, feat_path orelse return error.MissingFeaturesPath, barc_path orelse return error.MissingBarcodesPath, meta_path orelse return error.MissingMetaPath, time_col, tr_labels_list.items, ak, preproc),
            .h5ad => try stream_io.discoverAutoModulesH5ad(allocator, in_path, time_col, tr_labels_list.items, ak, preproc),
            .table => unreachable,
        };
        std.debug.print("\n=== AUTO-DISCOVERED {d} TEMPORAL GENE PROGRAMS (strictly on train cells) ===\n", .{ak});
        for (auto_res_opt.?.specs) |sp| {
            try mod_names.append(allocator, sp.name);
            try mod_specs.append(allocator, sp);
            std.debug.print("  {s: <10} ({d} genes):", .{ sp.name, sp.genes.len });
            for (0..@min(sp.genes.len, 6)) |gi| std.debug.print(" {s}", .{sp.genes[gi]});
            if (sp.genes.len > 6) std.debug.print(" ...", .{});
            std.debug.print("\n", .{});
        }
    }

    var cohort = switch (chosen_fmt) {
        .csv => try stream_io.loadCsvCohort(allocator, in_path, meta_path orelse return error.MissingMetaPath, time_col, count_col, mod_specs.items, t_specs.items, preproc),
        .mtx => try stream_io.loadMtxCohort(allocator, in_path, feat_path orelse return error.MissingFeaturesPath, barc_path orelse return error.MissingBarcodesPath, meta_path orelse return error.MissingMetaPath, time_col, mod_specs.items, t_specs.items, preproc),
        .h5ad => try stream_io.loadH5adCohortReadOnly(allocator, in_path, time_col, mod_specs.items, t_specs.items, preproc),
        .table => try stream_io.loadTabularCohort(allocator, in_path, time_col, mod_names.items, t_specs.items, preproc),
    };
    defer cohort.deinit();
    const load_ms = @as(f64, @floatFromInt(clock() - t0)) / 1000.0;

    var ic_idx: usize = if (tr_indices.items.len > 0) tr_indices.items[tr_indices.items.len - 1] else 0;
    var tg_idx: usize = t_specs.items.len - 1;
    if (ic_lbl) |il| {
        var found = false;
        for (t_specs.items, 0..) |spec, idx| {
            if (std.mem.eql(u8, spec.label, il)) {
                ic_idx = idx;
                found = true;
                break;
            }
        }
        if (!found) return error.UnknownTimeLabel;
    }
    if (target_lbl) |tl| {
        var found = false;
        for (t_specs.items, 0..) |spec, idx| {
            if (std.mem.eql(u8, spec.label, tl)) {
                tg_idx = idx;
                found = true;
                break;
            }
        }
        if (!found) return error.UnknownTimeLabel;
    }
    const dt_fwd = @max(t_specs.items[tg_idx].time - t_specs.items[ic_idx].time, 0.02);

    std.debug.print("\n=== STANDALONE COHORT RUN (K={d}, P={d}) ===\n", .{ mod_specs.items.len, anc_cols.items.len });
    try runStandaloneCohort(allocator, &cohort, in_path, mod_names.items, anc_cols.items, tr_indices.items, ic_idx, dt_fwd, tg_idx, 0.0015, load_ms, opts);
}

fn runCliVelocity(allocator: std.mem.Allocator, arg_it: anytype) !void {
    var table_path: ?[]const u8 = null;
    var state_path: ?[]const u8 = null;
    var vel_path: ?[]const u8 = null;
    var state_cols_raw: ?[]const u8 = null;
    var vel_cols_raw: ?[]const u8 = null;
    var kappa: f64 = 1.0;
    var lambda_l1: f64 = 0.02;
    var reg_floor: f64 = 0.05;
    var out_json: ?[]const u8 = null;
    var out_g: ?[]const u8 = null;

    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--table")) {
            table_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--state")) {
            state_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--vel")) {
            vel_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--state-cols")) {
            state_cols_raw = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--vel-cols")) {
            vel_cols_raw = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--kappa")) {
            kappa = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--lambda-l1")) {
            lambda_l1 = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--reg-floor")) {
            reg_floor = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--out-json")) {
            out_json = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--out-g")) {
            out_g = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else {
            std.debug.print("Unknown flag for `velocity`: {s}\n", .{arg});
            return error.UnknownFlag;
        }
    }

    var n_cells: usize = 0;
    var k: usize = 0;
    var states: []f64 = &.{};
    var velocities: []f64 = &.{};
    var mod_names: []const []const u8 = &.{};

    if (table_path) |tp| {
        var mat = try stream_io.loadTabularMatrix(allocator, tp);
        defer mat.deinit();
        const sc_raw = state_cols_raw orelse return error.MissingStateCols;
        const vc_raw = vel_cols_raw orelse return error.MissingVelCols;
        const sc_list = try parseSplitList(allocator, sc_raw);
        const vc_list = try parseSplitList(allocator, vc_raw);
        if (sc_list.len == 0 or sc_list.len != vc_list.len) return error.StateVelocityDimMismatch;
        k = sc_list.len;
        n_cells = mat.num_rows;
        mod_names = sc_list;

        states = try allocator.alloc(f64, n_cells * k);
        velocities = try allocator.alloc(f64, n_cells * k);
        for (0..k) |j| {
            const si = mat.findColumn(sc_list[j]) orelse return error.UnknownStateColumn;
            const vi = mat.findColumn(vc_list[j]) orelse return error.UnknownVelocityColumn;
            for (0..n_cells) |c| {
                states[c * k + j] = mat.data[c * mat.num_cols + si];
                velocities[c * k + j] = mat.data[c * mat.num_cols + vi];
            }
        }
    } else {
        const sp = state_path orelse return error.MissingStateInput;
        const vp = vel_path orelse return error.MissingVelocityInput;
        var s_mat = try stream_io.loadTabularMatrix(allocator, sp);
        defer s_mat.deinit();
        var v_mat = try stream_io.loadTabularMatrix(allocator, vp);
        defer v_mat.deinit();
        if (s_mat.num_rows != v_mat.num_rows or s_mat.num_cols != v_mat.num_cols) return error.StateVelocityDimMismatch;
        n_cells = s_mat.num_rows;
        k = s_mat.num_cols;
        states = try allocator.dupe(f64, s_mat.data);
        velocities = try allocator.dupe(f64, v_mat.data);
        const names_buf = try allocator.alloc([]const u8, k);
        for (s_mat.col_names, 0..) |cn, j| names_buf[j] = try allocator.dupe(u8, cn);
        mod_names = names_buf;
    }

    var model = try SSystem.initRegularized(allocator, k, 0, reg_floor);
    defer model.deinit();

    const ft0 = clock();
    const metrics = try sr3_mod.discoverSSystemFirstOrderClearance(allocator, &model, states, velocities, n_cells, k, .{
        .kappa = kappa,
        .lambda = lambda_l1,
        .regularizer = .L1,
    });
    const fit_ms = @as(f64, @floatFromInt(clock() - ft0)) / 1000.0;

    std.debug.print("\n=== STATIC M=1 VELOCITY SR3 DISCOVERY (K={d}, N={d} cells) ===\n", .{ k, n_cells });
    std.debug.print("  Fit={d:.2} ms | DerivativeRMSE={d:.5}\n", .{ fit_ms, metrics.derivative_rmse });
    std.debug.print("  Sparse Kinetic Matrix G (rows=target):\n", .{});
    for (0..k) |i| {
        std.debug.print("    {s: <12} (a={d:.3}, b={d:.3}): [", .{ mod_names[i], model.alpha[i], model.beta[i] });
        for (0..k) |j| {
            std.debug.print("{d:.3}", .{model.g_matrix[i * k + j]});
            if (j + 1 < k) std.debug.print(", ", .{});
        }
        std.debug.print("]\n", .{});
    }

    const ones = try allocator.alloc(f64, k);
    defer allocator.free(ones);
    @memset(ones, 1.0);
    const zeros = try allocator.alloc(f64, k);
    defer allocator.free(zeros);
    @memset(zeros, 0.0);

    if (out_json) |jp| {
        try cli_io.writeModelJson(allocator, jp, &model, mod_names, &.{}, ones, zeros, .{
            .weak_rmse = metrics.derivative_rmse,
        });
    }
    if (out_g) |gp| {
        try cli_io.writeMatrixCsv(allocator, gp, mod_names, mod_names, model.g_matrix, k, k);
    }
}

fn runCliSimulate(allocator: std.mem.Allocator, arg_it: anytype) !void {
    var model_path: ?[]const u8 = null;
    var init_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var dt: f64 = 0.02;
    var n_steps: usize = 50;
    var time_span_opt: ?f64 = null;
    var t_ic: f64 = 0.0;
    var t0_adapt: f64 = 0.0;
    var seed: u64 = 42;
    var deterministic = false;
    var scale_by_model = false;

    var knockouts = std.ArrayListUnmanaged([]const u8).empty;
    defer knockouts.deinit(allocator);
    var perturbs = std.ArrayListUnmanaged(cli_io.PerturbSpec).empty;
    defer perturbs.deinit(allocator);

    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--init")) {
            init_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--dt")) {
            dt = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--steps")) {
            n_steps = @max(try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10), 1);
        } else if (std.mem.eql(u8, arg, "--time-span")) {
            time_span_opt = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--t-ic")) {
            t_ic = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--t0")) {
            t0_adapt = try std.fmt.parseFloat(f64, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--seed")) {
            seed = try std.fmt.parseInt(u64, try nextArgRequired(arg_it, arg), 10);
        } else if (std.mem.eql(u8, arg, "--det")) {
            deterministic = true;
        } else if (std.mem.eql(u8, arg, "--scale-by-model")) {
            scale_by_model = true;
        } else if (std.mem.eql(u8, arg, "--knockout")) {
            try knockouts.append(allocator, try nextArgRequired(arg_it, arg));
        } else if (std.mem.eql(u8, arg, "--perturb")) {
            try perturbs.append(allocator, try parsePerturbArg(try nextArgRequired(arg_it, arg)));
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else {
            std.debug.print("Unknown flag for `simulate`: {s}\n", .{arg});
            return error.UnknownFlag;
        }
    }

    const mp = model_path orelse return error.MissingModelPath;
    const ip = init_path orelse return error.MissingInitPath;
    const op = out_path orelse return error.MissingOutputPath;

    var loaded = try cli_io.readModelJson(allocator, mp);
    defer loaded.deinit();
    var init_mat = try stream_io.loadTabularMatrix(allocator, ip);
    defer init_mat.deinit();

    const k = loaded.model.num_modules;
    const d = loaded.model.total_dim;
    const n_cells = init_mat.num_rows;
    if (init_mat.num_cols < d) return error.InitColsTooFew;

    const mod_names = try allocator.alloc([]const u8, k);
    defer allocator.free(mod_names);
    for (loaded.module_names, 0..) |nm, i| mod_names[i] = nm;
    const anc_names = try allocator.alloc([]const u8, loaded.model.num_anchors);
    defer allocator.free(anc_names);
    for (loaded.anchor_names, 0..) |nm, i| anc_names[i] = nm;

    const col_names = try allocator.alloc([]const u8, d);
    defer allocator.free(col_names);
    for (0..k) |i| col_names[i] = mod_names[i];
    for (0..loaded.model.num_anchors) |pi| col_names[k + pi] = anc_names[pi];

    const col_map = try allocator.alloc(usize, d);
    defer allocator.free(col_map);
    for (0..d) |j| {
        col_map[j] = init_mat.findColumn(col_names[j]) orelse j;
    }

    const states_soa = try allocator.alloc(f64, d * n_cells);
    defer allocator.free(states_soa);
    const states_aos = try allocator.alloc(f64, n_cells * d);
    defer allocator.free(states_aos);
    for (0..d) |j| {
        const sc = if (scale_by_model and j < k) @max(loaded.module_scales[j], 1e-6) else 1.0;
        for (0..n_cells) |c| {
            states_soa[j * n_cells + c] = init_mat.data[c * init_mat.num_cols + col_map[j]] / sc;
        }
    }

    try cli_io.applyInterventions(&loaded.model, states_soa, n_cells, mod_names, anc_names, knockouts.items, perturbs.items);

    const span_eff = if (time_span_opt) |ts|
        weak_form.adaptedForwardSpan(t_ic, ts, t0_adapt, loaded.adapt_rate)
    else
        dt * @as(f64, @floatFromInt(n_steps));
    const eff_steps = if (time_span_opt != null)
        @max(@as(usize, @intFromFloat(@round(span_eff / dt))), 1)
    else
        n_steps;
    const step_dt = span_eff / @as(f64, @floatFromInt(eff_steps));
    const diff_ptr: ?[]const f64 = if (deterministic) null else loaded.diffusion;

    const t0 = clock();
    try integrator.propagateSSystemSoA(allocator, &loaded.model, states_soa, n_cells, step_dt, eff_steps, diff_ptr, seed, true);
    const sim_ms = @as(f64, @floatFromInt(clock() - t0)) / 1000.0;

    for (0..n_cells) |c| {
        for (0..d) |j| states_aos[c * d + j] = states_soa[j * n_cells + c];
    }
    try cli_io.writeCellsCsv(allocator, op, col_names, states_aos, n_cells, d);

    std.debug.print("\n=== STANDALONE SIMULATION ({d} cells, {d} steps, dt={d:.4}, {d:.2} ms) ===\n", .{
        n_cells, eff_steps, step_dt, sim_ms,
    });
    for (0..k) |i| {
        var mean_v: f64 = 0.0;
        for (0..n_cells) |c| mean_v += states_soa[i * n_cells + c];
        mean_v /= @as(f64, @floatFromInt(n_cells));
        std.debug.print("  {s: <12} final_mean={d:.4}\n", .{ mod_names[i], mean_v });
    }
    std.debug.print("  Wrote predictions -> {s}\n", .{op});
}

fn runCliDemo(allocator: std.mem.Allocator) !void {
    const print = std.debug.print;

    print("\n=================================================================\n", .{});
    print("  S-SYSTEM: Manifold Weak-Form & Non-Markovian Discovery (Zig)   \n", .{});
    print("=================================================================\n\n", .{});

    var ssys = try SSystem.initRegularized(allocator, 4, 2, 0.05);
    defer ssys.deinit();

    ssys.alpha[0] = 12.0;
    ssys.beta[0] = 10.0;
    ssys.alpha[1] = 8.0;
    ssys.beta[1] = 3.0;
    ssys.alpha[2] = 5.0;
    ssys.beta[2] = 5.0;
    ssys.alpha[3] = 2.0;
    ssys.beta[3] = 4.0;
    ssys.g_matrix[0 * ssys.total_dim + 1] = 0.5;
    ssys.g_matrix[0 * ssys.total_dim + 4] = 1.2;
    ssys.h_matrix[0 * ssys.total_dim + 0] = 1.0;
    ssys.g_matrix[1 * ssys.total_dim + 0] = -0.8;
    ssys.h_matrix[1 * ssys.total_dim + 1] = 0.5;

    const n_cells: usize = 100_000;
    const z_batch = try allocator.alloc(f64, n_cells * ssys.total_dim);
    const dxdt_batch = try allocator.alloc(f64, n_cells * ssys.num_modules);
    for (0..z_batch.len) |idx| {
        z_batch[idx] = if (idx % 5 == 0) 0.0 else 1.5 + 0.1 * @as(f64, @floatFromInt(idx % 10));
    }

    const t0 = clock();
    ssys.evaluateBatch(z_batch, n_cells, dxdt_batch);
    const t1 = clock();
    const elapsed_ms = @as(f64, @floatFromInt(t1 - t0)) / 1000.0;
    const throughput = if (elapsed_ms > 0.0) (@as(f64, @floatFromInt(n_cells)) / (elapsed_ms / 1000.0)) else 0.0;

    print("[1] SIMD Log-Space Batch Evaluation (K=4, P=2, 20% dropouts):\n", .{});
    print("    -> {d} cells in {d:.2} ms ({d:.0} cells/sec)\n\n", .{ n_cells, elapsed_ms, throughput });

    print("[2] Port-Hamiltonian DP54 Trajectory & Non-Markovian Memory:\n", .{});
    var eng = try DynamicalEngine.init(allocator, 2, 0, 1, 0.0);
    defer eng.deinit();
    eng.ssys_weight = 0.0;
    const a_mat = [_]f64{ 0.0, -2.0, 2.0, 0.0 };
    eng.ph.setCirculationFromMatrix(&a_mat);
    @memset(eng.ph.dissipation, 0.0);

    var ws_dp = try integrator.IntegratorWorkspace.init(allocator, eng.stateDim());
    defer ws_dp.deinit();

    var s_cons = [_]f64{ 2.0, 0.0, 0.0 };
    const v0 = eng.evaluatePotential(&s_cons);
    const stats_cons = try integrator.integrateDP54(DynamicalEngine, &eng, &ws_dp, &s_cons, 0.0, 6.283185307179586, .{
        .atol = 1e-8,
        .rtol = 1e-8,
    });
    const v1 = eng.evaluatePotential(&s_cons);
    print("    -> Conservative Cycle (D=0): V0={d:.6}, V(2pi)={d:.6}, |dV|={e:.2} ({d} DP54 steps)\n", .{
        v0,
        v1,
        @abs(v1 - v0),
        stats_cons.steps_accepted,
    });

    eng.ph.q_diag[0] = 0.0;
    eng.ph.c2_diag[0] = 0.5;
    eng.ph.c4_diag[0] = 0.25;
    eng.ph.b_history[0] = 0.25;
    const l_mat = [_]f64{ 0.8, 0.0, 0.0, 0.8 };
    eng.ph.setDissipationFromFactor(&l_mat);
    eng.tau_slow = 50.0;

    var cell_pos = [_]f64{ 0.0, 0.0, 1.0 };
    var cell_neg = [_]f64{ 0.0, 0.0, -1.0 };
    _ = try integrator.integrateDP54(DynamicalEngine, &eng, &ws_dp, &cell_pos, 0.0, 15.0, .{});
    _ = try integrator.integrateDP54(DynamicalEngine, &eng, &ws_dp, &cell_neg, 0.0, 15.0, .{});
    print("    -> Non-Markovian Memory Hysteresis (x0=0): h=+1 -> x={d:.4} | h=-1 -> x={d:.4}\n\n", .{
        cell_pos[0],
        cell_neg[0],
    });

    print("[3] Manifold Weak-Form S-System Discovery from Unpaired SDE Snapshots:\n", .{});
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
    const dt_sim: f64 = 0.01;
    const steps_per_snap: usize = 20;
    const d_true: f64 = 0.02;
    const noise_scale = math.sqrt(2.0 * d_true * dt_sim);

    var prng = std.Random.DefaultPrng.init(424242);
    const rng = prng.random();

    const times = try allocator.alloc(f64, m_tp);
    const counts = try allocator.alloc(usize, m_tp);
    const states = try allocator.alloc(f64, m_tp * cells_per_tp * 2);

    for (0..m_tp) |m| {
        times[m] = @as(f64, @floatFromInt(m * steps_per_snap)) * dt_sim;
        counts[m] = cells_per_tp;
        for (0..cells_per_tp) |c| {
            var x = [_]f64{ 0.4 + 2.2 * rng.float(f64), 0.4 + 2.2 * rng.float(f64) };
            var dxdt = [_]f64{ 0.0, 0.0 };
            for (0..m * steps_per_snap) |_| {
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

    var disc = try SSystem.initRegularized(allocator, 2, 0, 0.05);
    defer disc.deinit();

    const wt0 = clock();
    const metrics = try weak_form.discoverWeakFormSSystem(allocator, &disc, &ds, &bank, .{
        .lambda_l1 = 0.0015,
        .prune_tol = 0.25,
        .outer_iters = 30,
        .polish_iters = 20,
        .learn_diffusion = true,
    });
    const wt1 = clock();

    print("    -> Weak-Form Fit ({d:.2} ms, {d} GN-SR3 iters): Weak RMSE={d:.5}, D_diff={d:.4} (true {d:.4})\n", .{
        @as(f64, @floatFromInt(wt1 - wt0)) / 1000.0,
        metrics.iterations,
        metrics.weak_residual_rmse,
        metrics.estimated_diffusion,
        d_true,
    });
    print("    -> Mod 0: alpha={d:.3} (true 2.500), beta={d:.3} (true 1.200), g=[{d:.3}, {d:.3}] (true [0.000, -0.600])\n", .{
        disc.alpha[0],
        disc.beta[0],
        disc.g_matrix[0],
        disc.g_matrix[1],
    });
    print("    -> Mod 1: alpha={d:.3} (true 1.800), beta={d:.3} (true 0.900), g=[{d:.3}, {d:.3}] (true [0.800, 0.000])\n\n", .{
        disc.alpha[1],
        disc.beta[1],
        disc.g_matrix[2],
        disc.g_matrix[3],
    });
}

fn printInspectUsage() void {
    std.debug.print(
        \\Usage: s-system-cli inspect <input-flag> [options]
        \\  --csv <mat> [--meta <meta>]
        \\  --mtx <mat> --features <f> --barcodes <b> [--meta <meta>]
        \\  --h5ad <file.h5ad>
        \\  --table <cells.csv>
        \\  --time-col <col>   (optional; auto-detects Time / time_info / timepoint if present)
        \\  --limit <N>        (optional; default: 12)
        \\
    , .{});
}

fn runCliInspect(allocator: std.mem.Allocator, arg_it: anytype) !void {
    var csv_path: ?[]const u8 = null;
    var mtx_path: ?[]const u8 = null;
    var features_path: ?[]const u8 = null;
    var barcodes_path: ?[]const u8 = null;
    var h5ad_path: ?[]const u8 = null;
    var table_path: ?[]const u8 = null;
    var meta_path: ?[]const u8 = null;
    var time_col: ?[]const u8 = null;
    var limit: usize = 12;

    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printInspectUsage();
            return;
        } else if (std.mem.eql(u8, arg, "--csv")) {
            csv_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--mtx")) {
            mtx_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--features")) {
            features_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--barcodes")) {
            barcodes_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--h5ad")) {
            h5ad_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--table")) {
            table_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--meta")) {
            meta_path = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--time-col")) {
            time_col = try nextArgRequired(arg_it, arg);
        } else if (std.mem.eql(u8, arg, "--limit")) {
            limit = try std.fmt.parseInt(usize, try nextArgRequired(arg_it, arg), 10);
        } else {
            std.debug.print("Unknown inspect flag: {s}\n", .{arg});
            return error.UnknownFlag;
        }
    }

    var n_sources: usize = 0;
    if (csv_path != null) n_sources += 1;
    if (mtx_path != null) n_sources += 1;
    if (h5ad_path != null) n_sources += 1;
    if (table_path != null) n_sources += 1;
    if (n_sources != 1) {
        std.debug.print("inspect requires exactly one of --csv, --mtx, --h5ad, or --table\n\n", .{});
        printInspectUsage();
        return error.InvalidInputFlags;
    }

    var report = if (csv_path) |cp|
        try stream_io.inspectCsv(allocator, cp, meta_path, time_col, limit)
    else if (mtx_path) |mp| blk: {
        const fp = features_path orelse {
            std.debug.print("--mtx inspect requires --features and --barcodes\n", .{});
            return error.InvalidInputFlags;
        };
        const bp = barcodes_path orelse {
            std.debug.print("--mtx inspect requires --features and --barcodes\n", .{});
            return error.InvalidInputFlags;
        };
        break :blk try stream_io.inspectMtx(allocator, mp, fp, bp, meta_path, time_col, limit);
    } else if (h5ad_path) |hp|
        try stream_io.inspectH5ad(allocator, hp, time_col, limit)
    else
        try stream_io.inspectTable(allocator, table_path.?, time_col, limit);
    defer report.deinit();

    std.debug.print(
        \\=== S-System File Inspection ===
        \\Format      : {s}
        \\Dimensions  : {d} cells x {d} genes/features
        \\
    , .{ report.format_label, report.num_cells, report.num_genes });

    if (report.nnz) |nnz| {
        const total = @as(f64, @floatFromInt(report.num_cells)) * @as(f64, @floatFromInt(report.num_genes));
        const sparsity_pct = if (total > 0.0) 100.0 * (1.0 - (@as(f64, @floatFromInt(nnz)) / total)) else 0.0;
        std.debug.print("Nonzeros    : {d} ({d:.2}% sparse)\n", .{ nnz, sparsity_pct });
    }
    if (report.meta_rows > 0) {
        std.debug.print("Meta rows   : {d}\n", .{report.meta_rows});
    }

    if (report.columns.len > 0) {
        std.debug.print("Columns ({d}) : ", .{report.columns.len});
        for (report.columns, 0..) |col, i| {
            if (i > 0) std.debug.print(", ", .{});
            std.debug.print("{s}", .{col});
        }
        std.debug.print("\n", .{});
    }

    if (report.time_col_found) |tcol| {
        std.debug.print("Time column : {s} ({d} unique values)\n", .{ tcol, report.time_labels.len });
        for (report.time_labels, 0..) |lbl, i| {
            std.debug.print("  - {s}: {d} cells\n", .{ lbl, report.time_counts[i] });
        }
    } else if (time_col) |req_tcol| {
        std.debug.print("Time column : '{s}' not found\n", .{req_tcol});
    }

    if (report.sample_genes.len > 0) {
        std.debug.print("Sample genes ({d}): ", .{report.sample_genes.len});
        for (report.sample_genes, 0..) |g, i| {
            if (i > 0) std.debug.print(", ", .{});
            std.debug.print("{s}", .{g});
        }
        std.debug.print("\n", .{});
    }
}

pub fn main(init: std.process.Init.Minimal) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var arg_it = init.args.iterate();
    _ = arg_it.next();
    if (arg_it.next()) |cmd| {
        if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, cmd, "inspect")) {
            try runCliInspect(allocator, &arg_it);
            return;
        } else if (std.mem.eql(u8, cmd, "gse147405")) {
            try runCliGse147405(allocator, &arg_it);
            return;
        } else if (std.mem.eql(u8, cmd, "larry")) {
            try runCliLarry(allocator, &arg_it);
            return;
        } else if (std.mem.eql(u8, cmd, "k16") or std.mem.eql(u8, cmd, "bench")) {
            try runCliDynamicBench(allocator, &arg_it, 16);
            return;
        } else if (std.mem.eql(u8, cmd, "run")) {
            try runCliDataset(allocator, &arg_it);
            return;
        } else if (std.mem.eql(u8, cmd, "velocity")) {
            try runCliVelocity(allocator, &arg_it);
            return;
        } else if (std.mem.eql(u8, cmd, "simulate")) {
            try runCliSimulate(allocator, &arg_it);
            return;
        } else if (std.mem.eql(u8, cmd, "demo")) {
            try runCliDemo(allocator);
            return;
        } else {
            std.debug.print("Unknown command: {s}\n\n", .{cmd});
            printUsage();
            return error.UnknownCommand;
        }
    }

    try runCliDemo(allocator);
}
