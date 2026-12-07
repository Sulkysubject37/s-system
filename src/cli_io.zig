const std = @import("std");
const SSystem = @import("s_system.zig").SSystem;

const FILE = opaque {};
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *FILE) usize;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *FILE) usize;
extern "c" fn fclose(stream: *FILE) c_int;

pub fn writeFileBytes(allocator: std.mem.Allocator, path: []const u8, bytes: []const u8) !void {
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);
    const fp = fopen(path_z.ptr, "wb") orelse return error.FileOpenFailed;
    defer _ = fclose(fp);
    var written: usize = 0;
    while (written < bytes.len) {
        const n = fwrite(bytes.ptr + written, 1, bytes.len - written, fp);
        if (n == 0) return error.FileWriteFailed;
        written += n;
    }
}

pub fn readFileBytes(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);
    const fp = fopen(path_z.ptr, "rb") orelse return error.FileOpenFailed;
    defer _ = fclose(fp);
    var out = std.ArrayListUnmanaged(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [65536]u8 = undefined;
    while (true) {
        const n = fread(&buf, 1, buf.len, fp);
        if (n == 0) break;
        try out.appendSlice(allocator, buf[0..n]);
    }
    return try out.toOwnedSlice(allocator);
}

pub const RunExportMetrics = struct {
    weak_rmse: f64 = 0.0,
    persistence_w1: f64 = 0.0,
    predicted_w1: f64 = 0.0,
    growth_scale: f64 = 0.0,
    adapt_rate: f64 = 0.0,
};

fn appendJsonStr(buf: *std.ArrayListUnmanaged(u8), alloc: std.mem.Allocator, s: []const u8) !void {
    try buf.append(alloc, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try buf.appendSlice(alloc, "\\\""),
            '\\' => try buf.appendSlice(alloc, "\\\\"),
            '\n' => try buf.appendSlice(alloc, "\\n"),
            '\r' => try buf.appendSlice(alloc, "\\r"),
            '\t' => try buf.appendSlice(alloc, "\\t"),
            else => try buf.append(alloc, ch),
        }
    }
    try buf.append(alloc, '"');
}

fn appendFloatSlice(buf: *std.ArrayListUnmanaged(u8), alloc: std.mem.Allocator, vals: []const f64) !void {
    try buf.append(alloc, '[');
    for (vals, 0..) |v, i| {
        if (i > 0) try buf.appendSlice(alloc, ", ");
        var tmp: [64]u8 = undefined;
        const txt = try std.fmt.bufPrint(&tmp, "{d:.8}", .{v});
        try buf.appendSlice(alloc, txt);
    }
    try buf.append(alloc, ']');
}

pub fn writeModelJson(
    allocator: std.mem.Allocator,
    path: []const u8,
    model: *const SSystem,
    module_names: []const []const u8,
    anchor_names: []const []const u8,
    module_scales: []const f64,
    diffusion: []const f64,
    met: RunExportMetrics,
) !void {
    const k = model.num_modules;
    const d = model.total_dim;
    var buf = std.ArrayListUnmanaged(u8).empty;
    defer buf.deinit(allocator);
    var ftmp: [512]u8 = undefined;

    try buf.appendSlice(allocator, "{\n");
    const hdr = try std.fmt.bufPrint(&ftmp, "  \"num_modules\": {d},\n  \"num_anchors\": {d},\n  \"reg_floor\": {d:.8},\n", .{
        k, model.num_anchors, model.reg_floor,
    });
    try buf.appendSlice(allocator, hdr);

    try buf.appendSlice(allocator, "  \"module_names\": [");
    for (module_names, 0..) |nm, i| {
        if (i > 0) try buf.appendSlice(allocator, ", ");
        try appendJsonStr(&buf, allocator, nm);
    }
    try buf.appendSlice(allocator, "],\n  \"anchor_names\": [");
    for (anchor_names, 0..) |nm, i| {
        if (i > 0) try buf.appendSlice(allocator, ", ");
        try appendJsonStr(&buf, allocator, nm);
    }
    try buf.appendSlice(allocator, "],\n  \"module_scales\": ");
    try appendFloatSlice(&buf, allocator, module_scales);
    try buf.appendSlice(allocator, ",\n  \"alpha\": ");
    try appendFloatSlice(&buf, allocator, model.alpha);
    try buf.appendSlice(allocator, ",\n  \"beta\": ");
    try appendFloatSlice(&buf, allocator, model.beta);
    try buf.appendSlice(allocator, ",\n  \"diffusion\": ");
    try appendFloatSlice(&buf, allocator, diffusion);
    try buf.appendSlice(allocator, ",\n  \"conf_rate\": ");
    try appendFloatSlice(&buf, allocator, model.conf_rate);
    try buf.appendSlice(allocator, ",\n  \"conf_center\": ");
    try appendFloatSlice(&buf, allocator, model.conf_center);
    try buf.appendSlice(allocator, ",\n  \"conf_scale\": ");
    try appendFloatSlice(&buf, allocator, model.conf_scale);

    try buf.appendSlice(allocator, ",\n  \"g_matrix\": [\n");
    for (0..k) |i| {
        try buf.appendSlice(allocator, "    ");
        try appendFloatSlice(&buf, allocator, model.g_matrix[i * d .. (i + 1) * d]);
        if (i + 1 < k) try buf.append(allocator, ',');
        try buf.append(allocator, '\n');
    }
    try buf.appendSlice(allocator, "  ],\n  \"h_matrix\": [\n");
    for (0..k) |i| {
        try buf.appendSlice(allocator, "    ");
        try appendFloatSlice(&buf, allocator, model.h_matrix[i * d .. (i + 1) * d]);
        if (i + 1 < k) try buf.append(allocator, ',');
        try buf.append(allocator, '\n');
    }
    try buf.appendSlice(allocator, "  ],\n  \"metrics\": {\n");
    const mtxt = try std.fmt.bufPrint(
        &ftmp,
        "    \"weak_rmse\": {d:.8},\n    \"persistence_w1\": {d:.8},\n    \"predicted_w1\": {d:.8},\n    \"growth_scale\": {d:.8},\n    \"adapt_rate\": {d:.8}\n",
        .{ met.weak_rmse, met.persistence_w1, met.predicted_w1, met.growth_scale, met.adapt_rate },
    );
    try buf.appendSlice(allocator, mtxt);
    try buf.appendSlice(allocator, "  }\n}\n");

    try writeFileBytes(allocator, path, buf.items);
}

pub fn writeMatrixCsv(
    allocator: std.mem.Allocator,
    path: []const u8,
    row_names: []const []const u8,
    col_names: []const []const u8,
    mat: []const f64,
    n_rows: usize,
    n_cols: usize,
) !void {
    var buf = std.ArrayListUnmanaged(u8).empty;
    defer buf.deinit(allocator);
    var ftmp: [64]u8 = undefined;

    try buf.appendSlice(allocator, "target");
    for (col_names) |cn| {
        try buf.append(allocator, ',');
        try buf.appendSlice(allocator, cn);
    }
    try buf.append(allocator, '\n');

    for (0..n_rows) |r| {
        try buf.appendSlice(allocator, row_names[r]);
        for (0..n_cols) |c| {
            const cell = try std.fmt.bufPrint(&ftmp, ",{d:.8}", .{mat[r * n_cols + c]});
            try buf.appendSlice(allocator, cell);
        }
        try buf.append(allocator, '\n');
    }
    try writeFileBytes(allocator, path, buf.items);
}

pub fn writeCellsCsv(
    allocator: std.mem.Allocator,
    path: []const u8,
    col_names: []const []const u8,
    states_aos: []const f64,
    n_cells: usize,
    d_dim: usize,
) !void {
    var buf = std.ArrayListUnmanaged(u8).empty;
    defer buf.deinit(allocator);
    var ftmp: [64]u8 = undefined;

    for (col_names, 0..) |cn, j| {
        if (j > 0) try buf.append(allocator, ',');
        try buf.appendSlice(allocator, cn);
    }
    try buf.append(allocator, '\n');

    for (0..n_cells) |c| {
        for (0..d_dim) |j| {
            if (j > 0) try buf.append(allocator, ',');
            const txt = try std.fmt.bufPrint(&ftmp, "{d:.8}", .{states_aos[c * d_dim + j]});
            try buf.appendSlice(allocator, txt);
        }
        try buf.append(allocator, '\n');
    }
    try writeFileBytes(allocator, path, buf.items);
}

pub const LoadedJsonModel = struct {
    allocator: std.mem.Allocator,
    model: SSystem,
    module_names: [][]u8,
    anchor_names: [][]u8,
    module_scales: []f64,
    diffusion: []f64,
    adapt_rate: f64,

    pub fn deinit(self: *LoadedJsonModel) void {
        self.model.deinit();
        for (self.module_names) |nm| self.allocator.free(nm);
        self.allocator.free(self.module_names);
        for (self.anchor_names) |nm| self.allocator.free(nm);
        self.allocator.free(self.anchor_names);
        self.allocator.free(self.module_scales);
        self.allocator.free(self.diffusion);
    }
};

const JsonModelSchema = struct {
    num_modules: usize,
    num_anchors: usize,
    reg_floor: f64,
    module_names: []const []const u8,
    anchor_names: []const []const u8,
    module_scales: []const f64,
    alpha: []const f64,
    beta: []const f64,
    diffusion: []const f64,
    conf_rate: []const f64,
    conf_center: []const f64,
    conf_scale: []const f64,
    g_matrix: []const []const f64,
    h_matrix: []const []const f64,
    metrics: ?struct {
        adapt_rate: f64 = 0.0,
    } = null,
};

pub fn readModelJson(allocator: std.mem.Allocator, path: []const u8) !LoadedJsonModel {
    const raw = try readFileBytes(allocator, path);
    defer allocator.free(raw);

    const parsed = try std.json.parseFromSlice(JsonModelSchema, allocator, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const s = parsed.value;
    const k = s.num_modules;
    const p = s.num_anchors;
    const d = k + p;
    if (s.alpha.len != k or s.beta.len != k or s.g_matrix.len != k or s.h_matrix.len != k) return error.InvalidModelJson;

    var model = try SSystem.initRegularized(allocator, k, p, s.reg_floor);
    errdefer model.deinit();
    @memcpy(model.alpha, s.alpha);
    @memcpy(model.beta, s.beta);
    if (s.conf_rate.len == k) @memcpy(model.conf_rate, s.conf_rate);
    if (s.conf_center.len == k) @memcpy(model.conf_center, s.conf_center);
    if (s.conf_scale.len == k) @memcpy(model.conf_scale, s.conf_scale);
    for (0..k) |i| {
        if (s.g_matrix[i].len != d or s.h_matrix[i].len != d) return error.InvalidModelJson;
        @memcpy(model.g_matrix[i * d .. (i + 1) * d], s.g_matrix[i]);
        @memcpy(model.h_matrix[i * d .. (i + 1) * d], s.h_matrix[i]);
    }

    const mod_names = try allocator.alloc([]u8, k);
    errdefer allocator.free(mod_names);
    for (0..k) |i| {
        mod_names[i] = try allocator.dupe(u8, if (i < s.module_names.len) s.module_names[i] else "Mod");
    }
    const anc_names = try allocator.alloc([]u8, p);
    errdefer allocator.free(anc_names);
    for (0..p) |i| {
        anc_names[i] = try allocator.dupe(u8, if (i < s.anchor_names.len) s.anchor_names[i] else "Anc");
    }
    const scales = try allocator.alloc(f64, k);
    errdefer allocator.free(scales);
    if (s.module_scales.len == k) @memcpy(scales, s.module_scales) else @memset(scales, 1.0);

    const diff = try allocator.alloc(f64, k);
    errdefer allocator.free(diff);
    if (s.diffusion.len == k) @memcpy(diff, s.diffusion) else @memset(diff, 0.0);

    return LoadedJsonModel{
        .allocator = allocator,
        .model = model,
        .module_names = mod_names,
        .anchor_names = anc_names,
        .module_scales = scales,
        .diffusion = diff,
        .adapt_rate = if (s.metrics) |m| m.adapt_rate else 0.0,
    };
}

pub const PerturbSpec = struct {
    target: []const u8,
    value: f64,
};

pub fn resolveDimIndex(target: []const u8, mod_names: []const []const u8, anc_names: []const []const u8) ?usize {
    for (mod_names, 0..) |nm, i| {
        if (std.mem.eql(u8, nm, target)) return i;
    }
    for (anc_names, 0..) |nm, i| {
        if (std.mem.eql(u8, nm, target)) return mod_names.len + i;
    }
    if (std.fmt.parseInt(usize, target, 10)) |idx| {
        if (idx < mod_names.len + anc_names.len) return idx;
    } else |_| {}
    return null;
}

/// Applies `--knockout <name>` (zeroes synthesis flux alpha_i) and `--perturb <name>=<val>` (clamps SoA state).
pub fn applyInterventions(
    model: *SSystem,
    states_soa: []f64,
    n_cells: usize,
    mod_names: []const []const u8,
    anc_names: []const []const u8,
    knockouts: []const []const u8,
    perturbs: []const PerturbSpec,
) !void {
    for (knockouts) |ko| {
        const idx = resolveDimIndex(ko, mod_names, anc_names) orelse return error.UnknownInterventionTarget;
        if (idx >= model.num_modules) return error.CannotKnockoutStaticAnchor;
        model.alpha[idx] = 0.0;
    }
    for (perturbs) |pt| {
        const idx = resolveDimIndex(pt.target, mod_names, anc_names) orelse return error.UnknownInterventionTarget;
        @memset(states_soa[idx * n_cells .. (idx + 1) * n_cells], pt.value);
    }
}
