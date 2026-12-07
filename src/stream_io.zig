const std = @import("std");
const math = std.math;
const flate = std.compress.flate;
const Io = std.Io;
const Reader = Io.Reader;
const Writer = Io.Writer;
const Limit = Io.Limit;

// Minimal C stdio bindings (built into already-linked libc) for universal buffered file streaming.
const FILE = opaque {};
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *FILE) usize;
extern "c" fn fclose(stream: *FILE) c_int;
extern "c" fn feof(stream: *FILE) c_int;

pub const CFileByteReader = struct {
    fp: *FILE,
    reader: Reader,

    const vtable: Reader.VTable = .{
        .stream = streamFn,
    };

    pub fn init(path_z: [*:0]const u8, buf: []u8) !CFileByteReader {
        const fp = fopen(path_z, "rb") orelse return error.FileOpenFailed;
        return CFileByteReader{
            .fp = fp,
            .reader = .{
                .vtable = &vtable,
                .buffer = buf,
                .seek = 0,
                .end = 0,
            },
        };
    }

    pub fn deinit(self: *CFileByteReader) void {
        _ = fclose(self.fp);
    }

    fn streamFn(r: *Reader, w: *Writer, limit: Limit) Reader.StreamError!usize {
        const self: *CFileByteReader = @fieldParentPtr("reader", r);
        const cap = @min(@intFromEnum(limit), 65536);
        if (cap == 0) return 0;
        const slice = w.writableSliceGreedy(1) catch return error.WriteFailed;
        const to_read = @min(slice.len, cap);
        const n = fread(slice.ptr, 1, to_read, self.fp);
        if (n == 0) {
            if (feof(self.fp) != 0) return error.EndOfStream;
            return error.ReadFailed;
        }
        w.advance(n);
        return n;
    }
};

/// Streaming text reader supporting raw files and gzip-compressed streams (`.gz`)
/// without writing uncompressed artifacts to disk or loading the full file into memory.
pub const AutoLineStream = struct {
    allocator: std.mem.Allocator,
    path_z: [:0]u8,
    raw_buf: []u8,
    window_buf: []u8,
    chunk_buf: []u8,
    cfile: CFileByteReader,
    is_gzip: bool,
    decomp: flate.Decompress,
    chunk_pos: usize,
    chunk_len: usize,
    eof: bool,

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !*AutoLineStream {
        const self = try allocator.create(AutoLineStream);
        errdefer allocator.destroy(self);

        const path_z = try allocator.dupeZ(u8, path);
        errdefer allocator.free(path_z);

        const raw_buf = try allocator.alloc(u8, 65536);
        errdefer allocator.free(raw_buf);
        const window_buf = try allocator.alloc(u8, flate.max_window_len);
        errdefer allocator.free(window_buf);
        const chunk_buf = try allocator.alloc(u8, 65536);
        errdefer allocator.free(chunk_buf);

        var cfile = try CFileByteReader.init(path_z.ptr, raw_buf);
        errdefer cfile.deinit();

        const is_gzip = std.mem.endsWith(u8, path, ".gz");
        self.* = .{
            .allocator = allocator,
            .path_z = path_z,
            .raw_buf = raw_buf,
            .window_buf = window_buf,
            .chunk_buf = chunk_buf,
            .cfile = cfile,
            .is_gzip = is_gzip,
            .decomp = undefined,
            .chunk_pos = 0,
            .chunk_len = 0,
            .eof = false,
        };
        if (is_gzip) {
            self.decomp = flate.Decompress.init(&self.cfile.reader, .gzip, self.window_buf);
        }
        return self;
    }

    pub fn close(self: *AutoLineStream) void {
        self.cfile.deinit();
        self.allocator.free(self.chunk_buf);
        self.allocator.free(self.window_buf);
        self.allocator.free(self.raw_buf);
        self.allocator.free(self.path_z);
        self.allocator.destroy(self);
    }

    fn refill(self: *AutoLineStream) !bool {
        if (self.eof) return false;
        const r: *Reader = if (self.is_gzip) &self.decomp.reader else &self.cfile.reader;
        const n = r.readSliceShort(self.chunk_buf) catch |err| {
            return err;
        };
        self.chunk_pos = 0;
        self.chunk_len = n;
        if (n == 0) {
            self.eof = true;
            return false;
        }
        return true;
    }

    /// Reads the next `\n`-terminated line (stripping `\r`) into caller-owned `out_line`.
    /// Handles arbitrarily long scRNA-seq matrix rows without intermediate disk storage.
    pub fn nextLine(self: *AutoLineStream, out_line: *std.ArrayListUnmanaged(u8)) !?[]const u8 {
        out_line.clearRetainingCapacity();
        while (true) {
            if (self.chunk_pos < self.chunk_len) {
                const rem = self.chunk_buf[self.chunk_pos..self.chunk_len];
                if (std.mem.indexOfScalar(u8, rem, '\n')) |nl| {
                    try out_line.appendSlice(self.allocator, rem[0..nl]);
                    self.chunk_pos += nl + 1;
                    var slice = out_line.items;
                    if (slice.len > 0 and slice[slice.len - 1] == '\r') {
                        slice = slice[0 .. slice.len - 1];
                    }
                    return slice;
                } else {
                    try out_line.appendSlice(self.allocator, rem);
                    self.chunk_pos = self.chunk_len;
                }
            }
            if (!try self.refill()) {
                if (out_line.items.len == 0) return null;
                var slice = out_line.items;
                if (slice.len > 0 and slice[slice.len - 1] == '\r') {
                    slice = slice[0 .. slice.len - 1];
                }
                return slice;
            }
        }
    }
};

pub fn stripQuotes(s: []const u8) []const u8 {
    var out = std.mem.trim(u8, s, " \t\r");
    if (out.len >= 2 and out[0] == '"' and out[out.len - 1] == '"') {
        out = out[1 .. out.len - 1];
    }
    return out;
}

pub const ModuleSpec = struct {
    name: []const u8,
    genes: []const []const u8,
};

pub const TimeLabelSpec = struct {
    label: []const u8,
    time: f64,
};

pub const PreprocOptions = struct {
    lib_scale: f64 = 1e4,
    use_log1p: bool = true,
    use_expm1: bool = false,
    /// Labels used to compute scaling mean (zero target-holdout leakage). Null uses all labels.
    scale_train_labels: ?[]const []const u8 = null,
    /// Optional metadata / .obs column names loaded as static covariates P > 0
    anchor_cols: []const []const u8 = &.{},
    /// Optional metadata / .obs column name loaded as per-cell division/growth rate
    growth_col: ?[]const u8 = null,
};

pub const LoadedCohort = struct {
    allocator: std.mem.Allocator,
    num_modules: usize,
    num_anchors: usize,
    total_dim: usize,
    num_timepoints: usize,
    times: []f64,
    cell_counts: []usize,
    /// Row-major [N_total x total_dim] states grouped by `times` order
    states: []f64,
    /// Structure-of-Arrays [total_dim x N_total] contiguous per dimension
    soa_states: []f64,
    module_scales: []f64,
    growth_rates: ?[]f64 = null,

    pub fn totalCells(self: *const LoadedCohort) usize {
        var s: usize = 0;
        for (self.cell_counts) |c| s += c;
        return s;
    }

    pub fn deinit(self: *LoadedCohort) void {
        self.allocator.free(self.times);
        self.allocator.free(self.cell_counts);
        self.allocator.free(self.states);
        self.allocator.free(self.soa_states);
        self.allocator.free(self.module_scales);
        if (self.growth_rates) |gr| self.allocator.free(gr);
    }
};

const MarkerHit = struct {
    mod_idx: usize,
    marker_slot: usize,
};

const GeneLookup = struct {
    map: std.StringHashMapUnmanaged(std.ArrayListUnmanaged(usize)),
    total_markers: usize,
    marker_to_mod: []usize,
    mod_gene_counts: []usize,
    allocator: std.mem.Allocator,

    fn init(allocator: std.mem.Allocator, modules: []const ModuleSpec) !GeneLookup {
        var map = std.StringHashMapUnmanaged(std.ArrayListUnmanaged(usize)){};
        errdefer map.deinit(allocator);
        var mod_counts = try allocator.alloc(usize, modules.len);
        errdefer allocator.free(mod_counts);

        var total: usize = 0;
        for (modules, 0..) |m, m_i| {
            mod_counts[m_i] = m.genes.len;
            total += m.genes.len;
        }
        var marker_to_mod = try allocator.alloc(usize, total);
        errdefer allocator.free(marker_to_mod);

        var slot: usize = 0;
        for (modules, 0..) |m, m_i| {
            for (m.genes) |g| {
                marker_to_mod[slot] = m_i;
                const gop = try map.getOrPut(allocator, g);
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                try gop.value_ptr.append(allocator, slot);
                slot += 1;
            }
        }
        return .{
            .map = map,
            .total_markers = total,
            .marker_to_mod = marker_to_mod,
            .mod_gene_counts = mod_counts,
            .allocator = allocator,
        };
    }

    fn deinit(self: *GeneLookup) void {
        var it = self.map.valueIterator();
        while (it.next()) |list| list.deinit(self.allocator);
        self.map.deinit(self.allocator);
        self.allocator.free(self.marker_to_mod);
        self.allocator.free(self.mod_gene_counts);
    }
};

const CellMetaEntry = struct {
    tp_idx: usize,
    lib_size: f64,
    has_lib: bool,
    sorted_slot: usize,
};

fn buildFinalCohort(
    allocator: std.mem.Allocator,
    k_mod: usize,
    p_anc: usize,
    time_specs: []const TimeLabelSpec,
    cell_tp_idx: []const ?usize,
    cell_lib: []const f64,
    raw_markers: []const f64, // [total_markers x n_raw_cells] or [k_mod x n_raw_cells] if prenormalized
    anchors: ?[]const f64, // optional [n_raw_cells x p_anc]
    growth_raw: ?[]const f64, // optional [n_raw_cells]
    lookup: *const GeneLookup,
    n_raw_cells: usize,
    is_mod_accum: bool, // true if raw_markers already normalized & accumulated directly into k_mod
    opts: PreprocOptions,
) !LoadedCohort {
    const m_tp = time_specs.len;
    const d_dim = k_mod + p_anc;
    const times = try allocator.alloc(f64, m_tp);
    errdefer allocator.free(times);
    const counts = try allocator.alloc(usize, m_tp);
    errdefer allocator.free(counts);
    @memset(counts, 0);
    for (time_specs, 0..) |ts, ti| times[ti] = ts.time;

    for (cell_tp_idx) |maybe_tp| {
        if (maybe_tp) |ti| counts[ti] += 1;
    }

    var n_kept: usize = 0;
    for (counts) |c| n_kept += c;
    if (n_kept == 0) return error.NoMatchingCells;

    const offsets = try allocator.alloc(usize, m_tp + 1);
    defer allocator.free(offsets);
    offsets[0] = 0;
    for (0..m_tp) |ti| offsets[ti + 1] = offsets[ti] + counts[ti];

    const cursor = try allocator.alloc(usize, m_tp);
    defer allocator.free(cursor);
    @memcpy(cursor, offsets[0..m_tp]);

    const states = try allocator.alloc(f64, n_kept * d_dim);
    errdefer allocator.free(states);
    @memset(states, 0.0);

    const soa_states = try allocator.alloc(f64, d_dim * n_kept);
    errdefer allocator.free(soa_states);
    @memset(soa_states, 0.0);

    const scales = try allocator.alloc(f64, k_mod);
    errdefer allocator.free(scales);
    @memset(scales, 0.0);

    const sorted_growth: ?[]f64 = if (growth_raw != null) try allocator.alloc(f64, n_kept) else null;
    errdefer if (sorted_growth) |sg| allocator.free(sg);

    // Map each kept raw cell to grouped sorted slot, compute normalized module averages
    for (0..n_raw_cells) |rc| {
        const ti = cell_tp_idx[rc] orelse continue;
        const dst_c = cursor[ti];
        cursor[ti] += 1;
        if (sorted_growth) |sg| sg[dst_c] = growth_raw.?[rc];

        if (is_mod_accum) {
            for (0..k_mod) |mi| {
                const val = raw_markers[mi * n_raw_cells + rc];
                states[dst_c * d_dim + mi] = val;
            }
        } else {
            const inv_lib = if (opts.lib_scale > 0.0) opts.lib_scale / @max(cell_lib[rc], 1.0) else 1.0;
            for (0..lookup.total_markers) |slot| {
                const raw_v = raw_markers[slot * n_raw_cells + rc];
                var norm_v = raw_v * inv_lib;
                if (opts.use_log1p) norm_v = @log(1.0 + norm_v);
                if (opts.use_expm1) norm_v = math.expm1(@min(norm_v, 12.0));
                const mi = lookup.marker_to_mod[slot];
                states[dst_c * d_dim + mi] += norm_v;
            }
            for (0..k_mod) |mi| {
                const cnt = @max(lookup.mod_gene_counts[mi], 1);
                states[dst_c * d_dim + mi] /= @as(f64, @floatFromInt(cnt));
            }
        }
        if (anchors) |anc| {
            for (0..p_anc) |pi| {
                states[dst_c * d_dim + k_mod + pi] = anc[rc * p_anc + pi];
            }
        }
    }

    // Compute scale factors strictly over `scale_train_labels` (if given) to guarantee zero holdout leakage
    var scale_n: usize = 0;
    for (0..m_tp) |ti| {
        var include = true;
        if (opts.scale_train_labels) |lbls| {
            include = false;
            for (lbls) |tl| {
                if (std.mem.eql(u8, tl, time_specs[ti].label)) {
                    include = true;
                    break;
                }
            }
        }
        if (!include) continue;
        for (offsets[ti]..offsets[ti + 1]) |c| {
            for (0..k_mod) |mi| scales[mi] += states[c * d_dim + mi];
            scale_n += 1;
        }
    }
    if (scale_n > 0) {
        for (0..k_mod) |mi| {
            scales[mi] = @max(scales[mi] / @as(f64, @floatFromInt(scale_n)), 1e-6);
        }
    } else {
        @memset(scales, 1.0);
    }

    for (0..n_kept) |c| {
        for (0..k_mod) |mi| {
            const v = states[c * d_dim + mi] / scales[mi];
            states[c * d_dim + mi] = v;
            soa_states[mi * n_kept + c] = v;
        }
        for (0..p_anc) |pi| {
            soa_states[(k_mod + pi) * n_kept + c] = states[c * d_dim + k_mod + pi];
        }
    }

    return LoadedCohort{
        .allocator = allocator,
        .num_modules = k_mod,
        .num_anchors = p_anc,
        .total_dim = d_dim,
        .num_timepoints = m_tp,
        .times = times,
        .cell_counts = counts,
        .states = states,
        .soa_states = soa_states,
        .module_scales = scales,
        .growth_rates = sorted_growth,
    };
}

const MetaRec = struct {
    tp_idx: usize,
    lib: f64,
    has_lib: bool,
    growth: f64,
    anc_offset: usize,
};

const MetaLookupTable = struct {
    allocator: std.mem.Allocator,
    map: std.StringHashMapUnmanaged(MetaRec),
    anc_storage: std.ArrayListUnmanaged(f64),
    has_lib_col: bool,
    has_growth_col: bool,
    num_anchors: usize,

    fn deinit(self: *MetaLookupTable) void {
        var it = self.map.keyIterator();
        while (it.next()) |kp| self.allocator.free(kp.*);
        self.map.deinit(self.allocator);
        self.anc_storage.deinit(self.allocator);
    }
};

fn streamMetadataMap(
    allocator: std.mem.Allocator,
    meta_csv_path: []const u8,
    time_col_name: []const u8,
    lib_col_name: ?[]const u8,
    opts: PreprocOptions,
    time_map: *const std.StringHashMapUnmanaged(usize),
) !MetaLookupTable {
    var meta_map = std.StringHashMapUnmanaged(MetaRec){};
    errdefer {
        var it = meta_map.keyIterator();
        while (it.next()) |kp| allocator.free(kp.*);
        meta_map.deinit(allocator);
    }
    var anc_storage = std.ArrayListUnmanaged(f64).empty;
    errdefer anc_storage.deinit(allocator);

    const p_anc = opts.anchor_cols.len;
    const anc_col_idx = try allocator.alloc(?usize, p_anc);
    defer allocator.free(anc_col_idx);
    @memset(anc_col_idx, null);
    const anc_tmp = try allocator.alloc(f64, p_anc);
    defer allocator.free(anc_tmp);

    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);

    var m_stream = try AutoLineStream.open(allocator, meta_csv_path);
    defer m_stream.close();

    var time_col_idx: ?usize = null;
    var lib_col_idx: ?usize = null;
    var growth_col_idx: ?usize = null;
    var sep: u8 = ',';

    if (try m_stream.nextLine(&line_buf)) |hdr| {
        if (std.mem.indexOfScalar(u8, hdr, ',') == null and std.mem.indexOfScalar(u8, hdr, '\t') != null) sep = '\t';
        var col_it = std.mem.splitScalar(u8, hdr, sep);
        var c_i: usize = 0;
        while (col_it.next()) |raw_tok| : (c_i += 1) {
            const tok = stripQuotes(raw_tok);
            if (std.mem.eql(u8, tok, time_col_name)) time_col_idx = c_i;
            if (lib_col_name) |lc| {
                if (std.mem.eql(u8, tok, lc)) lib_col_idx = c_i;
            }
            if (opts.growth_col) |gc| {
                if (std.mem.eql(u8, tok, gc)) growth_col_idx = c_i;
            }
            for (opts.anchor_cols, 0..) |ac, ai| {
                if (std.mem.eql(u8, tok, ac)) anc_col_idx[ai] = c_i;
            }
        }
    }
    _ = time_col_idx orelse return error.MetadataTimeColumnMissing;
    if (opts.growth_col != null and growth_col_idx == null) return error.MetadataGrowthColumnMissing;
    for (anc_col_idx) |ac| {
        if (ac == null) return error.MetadataAnchorColumnMissing;
    }

    const t_col = time_col_idx.?;
    while (try m_stream.nextLine(&line_buf)) |row| {
        if (row.len == 0) continue;
        var cell_id: []const u8 = "";
        var tp_val: ?usize = null;
        var lib_val: f64 = 0.0;
        var has_lib = false;
        var growth_val: f64 = 0.0;
        @memset(anc_tmp, 0.0);

        var col_it = std.mem.splitScalar(u8, row, sep);
        var c_i: usize = 0;
        while (col_it.next()) |raw_tok| : (c_i += 1) {
            const tok = stripQuotes(raw_tok);
            if (c_i == 0) {
                cell_id = tok;
            } else if (c_i == t_col) {
                tp_val = time_map.get(tok);
            } else if (lib_col_idx != null and c_i == lib_col_idx.?) {
                lib_val = std.fmt.parseFloat(f64, tok) catch 0.0;
                if (lib_val > 0.0) has_lib = true;
            } else if (growth_col_idx != null and c_i == growth_col_idx.?) {
                growth_val = std.fmt.parseFloat(f64, tok) catch 0.0;
            }
            for (anc_col_idx, 0..) |maybe_ac, ai| {
                if (maybe_ac != null and c_i == maybe_ac.?) {
                    anc_tmp[ai] = std.fmt.parseFloat(f64, tok) catch 0.0;
                }
            }
        }
        if (tp_val) |ti| {
            if (cell_id.len > 0) {
                const owned = try allocator.dupe(u8, cell_id);
                const gop = try meta_map.getOrPut(allocator, owned);
                if (gop.found_existing) {
                    allocator.free(owned);
                } else {
                    const anc_off = anc_storage.items.len;
                    if (p_anc > 0) try anc_storage.appendSlice(allocator, anc_tmp);
                    gop.value_ptr.* = .{ .tp_idx = ti, .lib = lib_val, .has_lib = has_lib, .growth = growth_val, .anc_offset = anc_off };
                }
            }
        }
    }

    return MetaLookupTable{
        .allocator = allocator,
        .map = meta_map,
        .anc_storage = anc_storage,
        .has_lib_col = (lib_col_idx != null),
        .has_growth_col = (growth_col_idx != null),
        .num_anchors = p_anc,
    };
}

/// Streams a metadata CSV/TSV(.gz) + `genes x cells` UMI CSV(.gz) matrix directly from compressed bytes.
/// Uses true 1-pass O(K*N) streaming if `lib_col_name` (e.g., `nCount_RNA`) is present in metadata,
/// or a single decompression pass with O(num_markers * N) scratch when computing exact library totals on the fly.
pub fn loadCsvCohort(
    allocator: std.mem.Allocator,
    umi_csv_path: []const u8,
    meta_csv_path: []const u8,
    time_col_name: []const u8,
    lib_col_name: ?[]const u8,
    modules: []const ModuleSpec,
    time_specs: []const TimeLabelSpec,
    opts: PreprocOptions,
) !LoadedCohort {
    var lookup = try GeneLookup.init(allocator, modules);
    defer lookup.deinit();

    var time_map = std.StringHashMapUnmanaged(usize){};
    defer time_map.deinit(allocator);
    for (time_specs, 0..) |ts, idx| try time_map.put(allocator, ts.label, idx);

    var meta_tbl = try streamMetadataMap(allocator, meta_csv_path, time_col_name, lib_col_name, opts, &time_map);
    defer meta_tbl.deinit();

    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);

    // 2. Stream UMI matrix header to map kept cell columns `[0..n_kept)`
    var u_stream = try AutoLineStream.open(allocator, umi_csv_path);
    defer u_stream.close();

    const hdr_line = (try u_stream.nextLine(&line_buf)) orelse return error.EmptyMatrix;
    var u_sep: u8 = ',';
    if (std.mem.indexOfScalar(u8, hdr_line, ',') == null and std.mem.indexOfScalar(u8, hdr_line, '\t') != null) u_sep = '\t';

    const p_anc = meta_tbl.num_anchors;
    var col_to_kept = std.ArrayListUnmanaged(?usize).empty;
    defer col_to_kept.deinit(allocator);
    var kept_tp = std.ArrayListUnmanaged(?usize).empty;
    defer kept_tp.deinit(allocator);
    var kept_lib = std.ArrayListUnmanaged(f64).empty;
    defer kept_lib.deinit(allocator);
    var kept_anc = std.ArrayListUnmanaged(f64).empty;
    defer kept_anc.deinit(allocator);
    var kept_growth = std.ArrayListUnmanaged(f64).empty;
    defer kept_growth.deinit(allocator);

    var all_have_lib = meta_tbl.has_lib_col;
    var h_it = std.mem.splitScalar(u8, hdr_line, u_sep);
    var col_idx: usize = 0;
    while (h_it.next()) |raw_tok| : (col_idx += 1) {
        if (col_idx == 0) {
            try col_to_kept.append(allocator, null);
            continue;
        }
        const tok = stripQuotes(raw_tok);
        if (meta_tbl.map.get(tok)) |rec| {
            const slot_id = kept_tp.items.len;
            try col_to_kept.append(allocator, slot_id);
            try kept_tp.append(allocator, rec.tp_idx);
            try kept_lib.append(allocator, if (rec.has_lib) rec.lib else 0.0);
            if (!rec.has_lib) all_have_lib = false;
            if (p_anc > 0) try kept_anc.appendSlice(allocator, meta_tbl.anc_storage.items[rec.anc_offset .. rec.anc_offset + p_anc]);
            if (meta_tbl.has_growth_col) try kept_growth.append(allocator, rec.growth);
        } else {
            try col_to_kept.append(allocator, null);
        }
    }

    const n_kept = kept_tp.items.len;
    if (n_kept == 0) return error.NoMatchingCells;

    // 1-pass mode if exact library depth already known from metadata; otherwise collect marker rows + sum total depth
    const mod_accum: []f64 = if (all_have_lib) try allocator.alloc(f64, modules.len * n_kept) else &.{};
    defer if (all_have_lib) allocator.free(mod_accum);
    if (all_have_lib) @memset(mod_accum, 0.0);

    const marker_buf: []f64 = if (!all_have_lib) try allocator.alloc(f64, lookup.total_markers * n_kept) else &.{};
    defer if (!all_have_lib) allocator.free(marker_buf);
    if (!all_have_lib) @memset(marker_buf, 0.0);

    // 3. Single streaming decompression pass over all gene rows
    while (try u_stream.nextLine(&line_buf)) |row| {
        if (row.len == 0) continue;
        const first_comma = std.mem.indexOfScalar(u8, row, u_sep) orelse continue;
        const gene_name = stripQuotes(row[0..first_comma]);
        const maybe_slots = lookup.map.get(gene_name);

        if (all_have_lib and maybe_slots == null) continue; // True 1-pass skip of non-marker rows!

        var rest = row[first_comma + 1 ..];
        var c_ptr: usize = 1;
        while (c_ptr < col_to_kept.items.len) : (c_ptr += 1) {
            const next_d = std.mem.indexOfScalar(u8, rest, u_sep);
            const tok_raw = if (next_d) |d| rest[0..d] else rest;
            if (col_to_kept.items[c_ptr]) |k_slot| {
                const tok = stripQuotes(tok_raw);
                // Fast ASCII integer/float check avoiding parsing overhead on zeros
                if (!(tok.len == 1 and tok[0] == '0')) {
                    const val = std.fmt.parseFloat(f64, tok) catch 0.0;
                    if (val != 0.0) {
                        if (all_have_lib) {
                            const inv_l = if (opts.lib_scale > 0.0) opts.lib_scale / @max(kept_lib.items[k_slot], 1.0) else 1.0;
                            var nv = val * inv_l;
                            if (opts.use_log1p) nv = @log(1.0 + nv);
                            if (opts.use_expm1) nv = math.expm1(@min(nv, 12.0));
                            for (maybe_slots.?.items) |m_slot| {
                                const mi = lookup.marker_to_mod[m_slot];
                                mod_accum[mi * n_kept + k_slot] += nv / @as(f64, @floatFromInt(@max(lookup.mod_gene_counts[mi], 1)));
                            }
                        } else {
                            kept_lib.items[k_slot] += val;
                            if (maybe_slots) |sl| {
                                for (sl.items) |m_slot| {
                                    marker_buf[m_slot * n_kept + k_slot] = val;
                                }
                            }
                        }
                    }
                }
            }
            if (next_d) |d| {
                rest = rest[d + 1 ..];
            } else {
                break;
            }
        }
    }

    return buildFinalCohort(
        allocator,
        modules.len,
        p_anc,
        time_specs,
        kept_tp.items,
        kept_lib.items,
        if (all_have_lib) mod_accum else marker_buf,
        if (p_anc > 0) kept_anc.items else null,
        if (meta_tbl.has_growth_col) kept_growth.items else null,
        &lookup,
        n_kept,
        all_have_lib,
        opts,
    );
}

/// Streams a sparse 10x Matrix Market file (`.mtx` or `.mtx.gz`) directly into module SoA memory.
/// Never expands dense transcriptomes: tracks `lib_size` per cell while buffering only marker hits.
pub fn loadMtxCohort(
    allocator: std.mem.Allocator,
    mtx_path: []const u8,
    features_path: []const u8,
    barcodes_path: []const u8,
    meta_csv_path: []const u8,
    time_col_name: []const u8,
    modules: []const ModuleSpec,
    time_specs: []const TimeLabelSpec,
    opts: PreprocOptions,
) !LoadedCohort {
    var lookup = try GeneLookup.init(allocator, modules);
    defer lookup.deinit();

    var time_map = std.StringHashMapUnmanaged(usize){};
    defer time_map.deinit(allocator);
    for (time_specs, 0..) |ts, idx| try time_map.put(allocator, ts.label, idx);

    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);

    var meta_tbl = try streamMetadataMap(allocator, meta_csv_path, time_col_name, null, opts, &time_map);
    defer meta_tbl.deinit();

    const p_anc = meta_tbl.num_anchors;
    var mtx_col_to_kept = std.ArrayListUnmanaged(?usize).empty;
    defer mtx_col_to_kept.deinit(allocator);
    var kept_tp = std.ArrayListUnmanaged(?usize).empty;
    defer kept_tp.deinit(allocator);
    var kept_anc = std.ArrayListUnmanaged(f64).empty;
    defer kept_anc.deinit(allocator);
    var kept_growth = std.ArrayListUnmanaged(f64).empty;
    defer kept_growth.deinit(allocator);
    {
        var b_stream = try AutoLineStream.open(allocator, barcodes_path);
        defer b_stream.close();
        while (try b_stream.nextLine(&line_buf)) |row| {
            if (row.len == 0) continue;
            const sep_pos = std.mem.indexOfAny(u8, row, ",\t");
            const bc = stripQuotes(if (sep_pos) |sp| row[0..sp] else row);
            if (meta_tbl.map.get(bc)) |rec| {
                try mtx_col_to_kept.append(allocator, kept_tp.items.len);
                try kept_tp.append(allocator, rec.tp_idx);
                if (p_anc > 0) try kept_anc.appendSlice(allocator, meta_tbl.anc_storage.items[rec.anc_offset .. rec.anc_offset + p_anc]);
                if (meta_tbl.has_growth_col) try kept_growth.append(allocator, rec.growth);
            } else {
                try mtx_col_to_kept.append(allocator, null);
            }
        }
    }
    const n_kept = kept_tp.items.len;
    if (n_kept == 0) return error.NoMatchingCells;

    // 3. Features (1-based MTX rows -> optional marker slots)
    var row_marker_slots = std.ArrayListUnmanaged(?[]const usize).empty;
    defer row_marker_slots.deinit(allocator);
    {
        var f_stream = try AutoLineStream.open(allocator, features_path);
        defer f_stream.close();
        while (try f_stream.nextLine(&line_buf)) |row| {
            if (row.len == 0) continue;
            // Support either 1-col gene names or 10x multi-col (ens_id \t gene_symbol [\t type])
            var gname: []const u8 = stripQuotes(row);
            if (std.mem.indexOfAny(u8, row, "\t,")) |sp1| {
                const rest = row[sp1 + 1 ..];
                const sp2 = std.mem.indexOfAny(u8, rest, "\t,");
                gname = stripQuotes(if (sp2) |s2| rest[0..s2] else rest);
            }
            if (lookup.map.get(gname)) |sl| {
                try row_marker_slots.append(allocator, sl.items);
            } else {
                try row_marker_slots.append(allocator, null);
            }
        }
    }

    const kept_lib = try allocator.alloc(f64, n_kept);
    defer allocator.free(kept_lib);
    @memset(kept_lib, 0.0);
    const marker_buf = try allocator.alloc(f64, lookup.total_markers * n_kept);
    defer allocator.free(marker_buf);
    @memset(marker_buf, 0.0);

    // 4. Stream COO triples
    var x_stream = try AutoLineStream.open(allocator, mtx_path);
    defer x_stream.close();
    var saw_dims = false;
    while (try x_stream.nextLine(&line_buf)) |row| {
        const tr = std.mem.trim(u8, row, " \t\r");
        if (tr.len == 0 or tr[0] == '%') continue;
        var it = std.mem.tokenizeAny(u8, tr, " \t");
        if (!saw_dims) {
            saw_dims = true;
            continue;
        }
        const r_1 = std.fmt.parseInt(usize, it.next() orelse continue, 10) catch continue;
        const c_1 = std.fmt.parseInt(usize, it.next() orelse continue, 10) catch continue;
        const val = std.fmt.parseFloat(f64, it.next() orelse "1.0") catch 0.0;
        if (r_1 == 0 or c_1 == 0 or val == 0.0) continue;
        if (c_1 - 1 >= mtx_col_to_kept.items.len or r_1 - 1 >= row_marker_slots.items.len) continue;
        const k_slot = mtx_col_to_kept.items[c_1 - 1] orelse continue;
        kept_lib[k_slot] += val;
        if (row_marker_slots.items[r_1 - 1]) |slots| {
            for (slots) |m_slot| marker_buf[m_slot * n_kept + k_slot] += val;
        }
    }

    return buildFinalCohort(
        allocator,
        modules.len,
        p_anc,
        time_specs,
        kept_tp.items,
        kept_lib,
        marker_buf,
        if (p_anc > 0) kept_anc.items else null,
        if (meta_tbl.has_growth_col) kept_growth.items else null,
        &lookup,
        n_kept,
        false,
        opts,
    );
}

// =========================================================================
// Read-Only HDF5 / .h5ad Streaming Reader via Dynamic libhdf5.dylib (0-Copy)
// =========================================================================

const Hdf5Api = struct {
    lib: std.DynLib,
    t_double: i64,
    t_int64: i64,
    t_cs1: i64,

    H5open: *const fn () callconv(.c) c_int,
    H5Fopen: *const fn ([*:0]const u8, c_uint, i64) callconv(.c) i64,
    H5Fclose: *const fn (i64) callconv(.c) c_int,
    H5Gopen2: *const fn (i64, [*:0]const u8, i64) callconv(.c) i64,
    H5Gclose: *const fn (i64) callconv(.c) c_int,
    H5Gget_num_objs: *const fn (i64, *u64) callconv(.c) c_int,
    H5Gget_objname_by_idx: *const fn (i64, u64, [*]u8, usize) callconv(.c) isize,
    H5Lexists: *const fn (i64, [*:0]const u8, i64) callconv(.c) c_int,
    H5Dopen2: *const fn (i64, [*:0]const u8, i64) callconv(.c) i64,
    H5Dclose: *const fn (i64) callconv(.c) c_int,
    H5Dget_space: *const fn (i64) callconv(.c) i64,
    H5Dget_type: *const fn (i64) callconv(.c) i64,
    H5Dread: *const fn (i64, i64, i64, i64, i64, *anyopaque) callconv(.c) c_int,
    H5Dvlen_reclaim: *const fn (i64, i64, i64, *anyopaque) callconv(.c) c_int,
    H5Sget_simple_extent_ndims: *const fn (i64) callconv(.c) c_int,
    H5Sget_simple_extent_dims: *const fn (i64, [*]u64, ?[*]u64) callconv(.c) c_int,
    H5Screate_simple: *const fn (c_int, [*]const u64, ?[*]const u64) callconv(.c) i64,
    H5Sselect_hyperslab: *const fn (i64, c_int, [*]const u64, ?[*]const u64, [*]const u64, ?[*]const u64) callconv(.c) c_int,
    H5Sclose: *const fn (i64) callconv(.c) c_int,
    H5Tcopy: *const fn (i64) callconv(.c) i64,
    H5Tclose: *const fn (i64) callconv(.c) c_int,
    H5Tset_size: *const fn (i64, usize) callconv(.c) c_int,
    H5Tset_cset: *const fn (i64, c_int) callconv(.c) c_int,
    H5Tget_size: *const fn (i64) callconv(.c) usize,
    H5Tis_variable_str: *const fn (i64) callconv(.c) c_int,
    H5Eset_auto2: *const fn (i64, ?*const anyopaque, ?*anyopaque) callconv(.c) c_int,

    fn load() !Hdf5Api {
        const candidates = [_][]const u8{
            "/opt/homebrew/opt/hdf5/lib/libhdf5.dylib",
            "/usr/local/opt/hdf5/lib/libhdf5.dylib",
            "libhdf5.dylib",
            "libhdf5.so",
        };
        var dyn_opt: ?std.DynLib = null;
        for (candidates) |p| {
            if (std.DynLib.open(p)) |dl| {
                dyn_opt = dl;
                break;
            } else |_| {}
        }
        var lib = dyn_opt orelse return error.Hdf5LibraryNotFound;
        errdefer lib.close();

        var api = Hdf5Api{
            .lib = lib,
            .t_double = 0,
            .t_int64 = 0,
            .t_cs1 = 0,
            .H5open = lib.lookup(*const fn () callconv(.c) c_int, "H5open") orelse return error.Hdf5SymbolMissing,
            .H5Fopen = lib.lookup(*const fn ([*:0]const u8, c_uint, i64) callconv(.c) i64, "H5Fopen") orelse return error.Hdf5SymbolMissing,
            .H5Fclose = lib.lookup(*const fn (i64) callconv(.c) c_int, "H5Fclose") orelse return error.Hdf5SymbolMissing,
            .H5Gopen2 = lib.lookup(*const fn (i64, [*:0]const u8, i64) callconv(.c) i64, "H5Gopen2") orelse return error.Hdf5SymbolMissing,
            .H5Gclose = lib.lookup(*const fn (i64) callconv(.c) c_int, "H5Gclose") orelse return error.Hdf5SymbolMissing,
            .H5Gget_num_objs = lib.lookup(*const fn (i64, *u64) callconv(.c) c_int, "H5Gget_num_objs") orelse return error.Hdf5SymbolMissing,
            .H5Gget_objname_by_idx = lib.lookup(*const fn (i64, u64, [*]u8, usize) callconv(.c) isize, "H5Gget_objname_by_idx") orelse return error.Hdf5SymbolMissing,
            .H5Lexists = lib.lookup(*const fn (i64, [*:0]const u8, i64) callconv(.c) c_int, "H5Lexists") orelse return error.Hdf5SymbolMissing,
            .H5Dopen2 = lib.lookup(*const fn (i64, [*:0]const u8, i64) callconv(.c) i64, "H5Dopen2") orelse return error.Hdf5SymbolMissing,
            .H5Dclose = lib.lookup(*const fn (i64) callconv(.c) c_int, "H5Dclose") orelse return error.Hdf5SymbolMissing,
            .H5Dget_space = lib.lookup(*const fn (i64) callconv(.c) i64, "H5Dget_space") orelse return error.Hdf5SymbolMissing,
            .H5Dget_type = lib.lookup(*const fn (i64) callconv(.c) i64, "H5Dget_type") orelse return error.Hdf5SymbolMissing,
            .H5Dread = lib.lookup(*const fn (i64, i64, i64, i64, i64, *anyopaque) callconv(.c) c_int, "H5Dread") orelse return error.Hdf5SymbolMissing,
            .H5Dvlen_reclaim = lib.lookup(*const fn (i64, i64, i64, *anyopaque) callconv(.c) c_int, "H5Dvlen_reclaim") orelse return error.Hdf5SymbolMissing,
            .H5Sget_simple_extent_ndims = lib.lookup(*const fn (i64) callconv(.c) c_int, "H5Sget_simple_extent_ndims") orelse return error.Hdf5SymbolMissing,
            .H5Sget_simple_extent_dims = lib.lookup(*const fn (i64, [*]u64, ?[*]u64) callconv(.c) c_int, "H5Sget_simple_extent_dims") orelse return error.Hdf5SymbolMissing,
            .H5Screate_simple = lib.lookup(*const fn (c_int, [*]const u64, ?[*]const u64) callconv(.c) i64, "H5Screate_simple") orelse return error.Hdf5SymbolMissing,
            .H5Sselect_hyperslab = lib.lookup(*const fn (i64, c_int, [*]const u64, ?[*]const u64, [*]const u64, ?[*]const u64) callconv(.c) c_int, "H5Sselect_hyperslab") orelse return error.Hdf5SymbolMissing,
            .H5Sclose = lib.lookup(*const fn (i64) callconv(.c) c_int, "H5Sclose") orelse return error.Hdf5SymbolMissing,
            .H5Tcopy = lib.lookup(*const fn (i64) callconv(.c) i64, "H5Tcopy") orelse return error.Hdf5SymbolMissing,
            .H5Tclose = lib.lookup(*const fn (i64) callconv(.c) c_int, "H5Tclose") orelse return error.Hdf5SymbolMissing,
            .H5Tset_size = lib.lookup(*const fn (i64, usize) callconv(.c) c_int, "H5Tset_size") orelse return error.Hdf5SymbolMissing,
            .H5Tset_cset = lib.lookup(*const fn (i64, c_int) callconv(.c) c_int, "H5Tset_cset") orelse return error.Hdf5SymbolMissing,
            .H5Tget_size = lib.lookup(*const fn (i64) callconv(.c) usize, "H5Tget_size") orelse return error.Hdf5SymbolMissing,
            .H5Tis_variable_str = lib.lookup(*const fn (i64) callconv(.c) c_int, "H5Tis_variable_str") orelse return error.Hdf5SymbolMissing,
            .H5Eset_auto2 = lib.lookup(*const fn (i64, ?*const anyopaque, ?*anyopaque) callconv(.c) c_int, "H5Eset_auto2") orelse return error.Hdf5SymbolMissing,
        };
        _ = api.H5open();
        _ = api.H5Eset_auto2(0, null, null);
        api.t_double = (lib.lookup(*const i64, "H5T_NATIVE_DOUBLE_g") orelse return error.Hdf5SymbolMissing).*;
        api.t_int64 = (lib.lookup(*const i64, "H5T_NATIVE_INT64_g") orelse return error.Hdf5SymbolMissing).*;
        api.t_cs1 = (lib.lookup(*const i64, "H5T_C_S1_g") orelse return error.Hdf5SymbolMissing).*;
        return api;
    }

    fn close(self: *Hdf5Api) void {
        self.lib.close();
    }

    fn readStringList(self: *const Hdf5Api, alloc: std.mem.Allocator, file_id: i64, path_z: [*:0]const u8) ![][:0]u8 {
        const dset = self.H5Dopen2(file_id, path_z, 0);
        if (dset < 0) return error.Hdf5DatasetOpenFailed;
        defer _ = self.H5Dclose(dset);

        const fspace = self.H5Dget_space(dset);
        if (fspace < 0) return error.Hdf5SpaceFailed;
        defer _ = self.H5Sclose(fspace);

        var dims = [1]u64{0};
        _ = self.H5Sget_simple_extent_dims(fspace, &dims, null);
        const n = @as(usize, @intCast(dims[0]));

        const dtype = self.H5Dget_type(dset);
        defer _ = self.H5Tclose(dtype);

        const out = try alloc.alloc([:0]u8, n);
        errdefer alloc.free(out);
        var filled: usize = 0;
        errdefer for (out[0..filled]) |s| alloc.free(s);

        if (self.H5Tis_variable_str(dtype) > 0) {
            const mtype = self.H5Tcopy(self.t_cs1);
            defer _ = self.H5Tclose(mtype);
            _ = self.H5Tset_size(mtype, math.maxInt(usize)); // H5T_VARIABLE = SIZE_MAX
            _ = self.H5Tset_cset(mtype, 1); // H5T_CSET_UTF8

            const ptrs = try alloc.alloc(?[*:0]u8, n);
            defer alloc.free(ptrs);
            if (self.H5Dread(dset, mtype, 0, 0, 0, @ptrCast(ptrs.ptr)) < 0) return error.Hdf5ReadFailed;
            defer _ = self.H5Dvlen_reclaim(mtype, fspace, 0, @ptrCast(ptrs.ptr));

            for (0..n) |i| {
                const slice = if (ptrs[i]) |p| std.mem.span(p) else "";
                out[i] = try alloc.dupeZ(u8, slice);
                filled = i + 1;
            }
        } else {
            const fsize = self.H5Tget_size(dtype);
            const raw = try alloc.alloc(u8, n * fsize);
            defer alloc.free(raw);
            if (self.H5Dread(dset, dtype, 0, 0, 0, raw.ptr) < 0) return error.Hdf5ReadFailed;
            for (0..n) |i| {
                const seg = raw[i * fsize .. (i + 1) * fsize];
                const trim_end = std.mem.indexOfScalar(u8, seg, 0) orelse seg.len;
                out[i] = try alloc.dupeZ(u8, seg[0..trim_end]);
                filled = i + 1;
            }
        }
        return out;
    }

    fn read1DI64(self: *const Hdf5Api, alloc: std.mem.Allocator, file_id: i64, path_z: [*:0]const u8) ![]i64 {
        const dset = self.H5Dopen2(file_id, path_z, 0);
        if (dset < 0) return error.Hdf5DatasetOpenFailed;
        defer _ = self.H5Dclose(dset);
        const fspace = self.H5Dget_space(dset);
        defer _ = self.H5Sclose(fspace);
        var dims = [1]u64{0};
        _ = self.H5Sget_simple_extent_dims(fspace, &dims, null);
        const n = @as(usize, @intCast(dims[0]));
        const out = try alloc.alloc(i64, n);
        errdefer alloc.free(out);
        if (self.H5Dread(dset, self.t_int64, 0, 0, 0, out.ptr) < 0) return error.Hdf5ReadFailed;
        return out;
    }

    fn read1DF64(self: *const Hdf5Api, alloc: std.mem.Allocator, file_id: i64, path_z: [*:0]const u8) ![]f64 {
        const dset = self.H5Dopen2(file_id, path_z, 0);
        if (dset < 0) return error.Hdf5DatasetOpenFailed;
        defer _ = self.H5Dclose(dset);
        const fspace = self.H5Dget_space(dset);
        defer _ = self.H5Sclose(fspace);
        var dims = [1]u64{0};
        _ = self.H5Sget_simple_extent_dims(fspace, &dims, null);
        const n = @as(usize, @intCast(dims[0]));
        const out = try alloc.alloc(f64, n);
        errdefer alloc.free(out);
        if (self.H5Dread(dset, self.t_double, 0, 0, 0, out.ptr) < 0) return error.Hdf5ReadFailed;
        return out;
    }
};

/// Reads an `.h5ad` file strictly read-only (`H5F_ACC_RDONLY`) via dynamically loaded `libhdf5`.
/// Streams `/X` CSR sparse matrix in 512-cell hyperslab chunks directly into module SoA arrays
/// without expanding the dense transcriptome or writing anything to disk.
pub fn loadH5adCohortReadOnly(
    allocator: std.mem.Allocator,
    h5ad_path: []const u8,
    obs_time_col: []const u8,
    modules: []const ModuleSpec,
    time_specs: []const TimeLabelSpec,
    opts: PreprocOptions,
) !LoadedCohort {
    var api = try Hdf5Api.load();
    defer api.close();

    const path_z = try allocator.dupeZ(u8, h5ad_path);
    defer allocator.free(path_z);

    const file_id = api.H5Fopen(path_z.ptr, 0, 0); // H5F_ACC_RDONLY = 0, H5P_DEFAULT = 0
    if (file_id < 0) return error.Hdf5OpenFailed;
    defer _ = api.H5Fclose(file_id);

    var lookup = try GeneLookup.init(allocator, modules);
    defer lookup.deinit();

    var time_map = std.StringHashMapUnmanaged(usize){};
    defer time_map.deinit(allocator);
    for (time_specs, 0..) |ts, idx| try time_map.put(allocator, ts.label, idx);

    // 1. Read /var/_index to map gene columns -> marker slots
    const var_names = try api.readStringList(allocator, file_id, "/var/_index");
    defer {
        for (var_names) |s| allocator.free(s);
        allocator.free(var_names);
    }
    const gene_marker_slots = try allocator.alloc(?[]const usize, var_names.len);
    defer allocator.free(gene_marker_slots);
    for (var_names, 0..) |gn, gi| {
        gene_marker_slots[gi] = if (lookup.map.get(gn)) |sl| sl.items else null;
    }

    // 2. Read categorical obs time column (supports both AnnData 0.7 /obs/__categories/<col> & 0.8+ /obs/<col>/{codes,categories})
    const cat_v07_z = try std.fmt.allocPrintSentinel(allocator, "/obs/__categories/{s}", .{obs_time_col}, 0);
    defer allocator.free(cat_v07_z);
    const obs_col_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}", .{obs_time_col}, 0);
    defer allocator.free(obs_col_z);
    const cat_v08_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}/categories", .{obs_time_col}, 0);
    defer allocator.free(cat_v08_z);
    const codes_v08_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}/codes", .{obs_time_col}, 0);
    defer allocator.free(codes_v08_z);

    var cat_strs: [][:0]u8 = &.{};
    var cat_codes: []i64 = &.{};
    defer {
        for (cat_strs) |s| allocator.free(s);
        if (cat_strs.len > 0) allocator.free(cat_strs);
        if (cat_codes.len > 0) allocator.free(cat_codes);
    }

    if (api.H5Lexists(file_id, cat_v07_z.ptr, 0) > 0) {
        cat_strs = try api.readStringList(allocator, file_id, cat_v07_z.ptr);
        cat_codes = try api.read1DI64(allocator, file_id, obs_col_z.ptr);
    } else if (api.H5Lexists(file_id, cat_v08_z.ptr, 0) > 0) {
        cat_strs = try api.readStringList(allocator, file_id, cat_v08_z.ptr);
        cat_codes = try api.read1DI64(allocator, file_id, codes_v08_z.ptr);
    } else {
        // Direct string vector in /obs/<col>
        const raw_strs = try api.readStringList(allocator, file_id, obs_col_z.ptr);
        defer {
            for (raw_strs) |s| allocator.free(s);
            allocator.free(raw_strs);
        }
        cat_codes = try allocator.alloc(i64, raw_strs.len);
        for (raw_strs, 0..) |rs, i| {
            cat_codes[i] = if (time_map.get(rs)) |ti| @as(i64, @intCast(ti)) else -1;
        }
    }

    const n_cells = cat_codes.len;
    const cell_tp_idx = try allocator.alloc(?usize, n_cells);
    defer allocator.free(cell_tp_idx);
    if (cat_strs.len > 0) {
        const code_to_tp = try allocator.alloc(?usize, cat_strs.len);
        defer allocator.free(code_to_tp);
        for (cat_strs, 0..) |cs, ci| code_to_tp[ci] = time_map.get(cs);
        for (cat_codes, 0..) |cd, ci| {
            cell_tp_idx[ci] = if (cd >= 0 and @as(usize, @intCast(cd)) < code_to_tp.len) code_to_tp[@as(usize, @intCast(cd))] else null;
        }
    } else {
        for (cat_codes, 0..) |cd, ci| cell_tp_idx[ci] = if (cd >= 0) @as(usize, @intCast(cd)) else null;
    }

    // 3. Stream /X CSR matrix in cell batches of 512 using H5Sselect_hyperslab
    const indptr = try api.read1DI64(allocator, file_id, "/X/indptr");
    defer allocator.free(indptr);

    const dset_data = api.H5Dopen2(file_id, "/X/data", 0);
    if (dset_data < 0) return error.Hdf5DatasetOpenFailed;
    defer _ = api.H5Dclose(dset_data);
    const dset_indices = api.H5Dopen2(file_id, "/X/indices", 0);
    if (dset_indices < 0) return error.Hdf5DatasetOpenFailed;
    defer _ = api.H5Dclose(dset_indices);

    const fspace_data = api.H5Dget_space(dset_data);
    defer _ = api.H5Sclose(fspace_data);
    const fspace_idx = api.H5Dget_space(dset_indices);
    defer _ = api.H5Sclose(fspace_idx);

    const cell_lib = try allocator.alloc(f64, n_cells);
    defer allocator.free(cell_lib);
    @memset(cell_lib, 0.0);
    const marker_buf = try allocator.alloc(f64, lookup.total_markers * n_cells);
    defer allocator.free(marker_buf);
    @memset(marker_buf, 0.0);

    var val_chunk = std.ArrayListUnmanaged(f64).empty;
    defer val_chunk.deinit(allocator);
    var idx_chunk = std.ArrayListUnmanaged(i64).empty;
    defer idx_chunk.deinit(allocator);

    const batch_cells: usize = 512;
    var c0: usize = 0;
    while (c0 < n_cells) {
        const c1 = @min(c0 + batch_cells, n_cells);
        const p0 = @as(u64, @intCast(indptr[c0]));
        const p1 = @as(u64, @intCast(indptr[c1]));
        const nnz = @as(usize, @intCast(p1 - p0));
        if (nnz > 0) {
            try val_chunk.resize(allocator, nnz);
            try idx_chunk.resize(allocator, nnz);

            const start_arr = [1]u64{p0};
            const count_arr = [1]u64{@as(u64, @intCast(nnz))};
            const mem_space = api.H5Screate_simple(1, &count_arr, null);
            defer _ = api.H5Sclose(mem_space);

            _ = api.H5Sselect_hyperslab(fspace_data, 0, &start_arr, null, &count_arr, null);
            _ = api.H5Sselect_hyperslab(fspace_idx, 0, &start_arr, null, &count_arr, null);
            if (api.H5Dread(dset_data, api.t_double, mem_space, fspace_data, 0, val_chunk.items.ptr) < 0) return error.Hdf5ReadFailed;
            if (api.H5Dread(dset_indices, api.t_int64, mem_space, fspace_idx, 0, idx_chunk.items.ptr) < 0) return error.Hdf5ReadFailed;

            for (c0..c1) |c| {
                const rel0 = @as(usize, @intCast(indptr[c] - indptr[c0]));
                const rel1 = @as(usize, @intCast(indptr[c + 1] - indptr[c0]));
                for (rel0..rel1) |pos| {
                    const v = val_chunk.items[pos];
                    if (v == 0.0) continue;
                    cell_lib[c] += v;
                    const g_i = @as(usize, @intCast(idx_chunk.items[pos]));
                    if (g_i < gene_marker_slots.len) {
                        if (gene_marker_slots[g_i]) |slots| {
                            for (slots) |m_slot| marker_buf[m_slot * n_cells + c] += v;
                        }
                    }
                }
            }
        }
        c0 = c1;
    }

    const p_anc = opts.anchor_cols.len;
    const h5_anchors: ?[]f64 = if (p_anc > 0) try allocator.alloc(f64, n_cells * p_anc) else null;
    defer if (h5_anchors) |ha| allocator.free(ha);
    if (p_anc > 0) {
        for (opts.anchor_cols, 0..) |ac, ai| {
            const p_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}", .{ac}, 0);
            defer allocator.free(p_z);
            const col_vals = try api.read1DF64(allocator, file_id, p_z.ptr);
            defer allocator.free(col_vals);
            if (col_vals.len != n_cells) return error.AnchorLengthMismatch;
            for (0..n_cells) |ci| h5_anchors.?[ci * p_anc + ai] = col_vals[ci];
        }
    }

    var h5_growth: ?[]f64 = null;
    defer if (h5_growth) |hg| allocator.free(hg);
    if (opts.growth_col) |gc| {
        const p_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}", .{gc}, 0);
        defer allocator.free(p_z);
        h5_growth = try api.read1DF64(allocator, file_id, p_z.ptr);
        if (h5_growth.?.len != n_cells) return error.GrowthLengthMismatch;
    }

    return buildFinalCohort(
        allocator,
        modules.len,
        p_anc,
        time_specs,
        cell_tp_idx,
        cell_lib,
        marker_buf,
        h5_anchors,
        h5_growth,
        &lookup,
        n_cells,
        false,
        opts,
    );
}

pub const AutoModuleResult = struct {
    allocator: std.mem.Allocator,
    specs: []ModuleSpec,
    owned_names: [][]u8,

    pub fn deinit(self: *AutoModuleResult) void {
        for (self.specs) |sp| {
            self.allocator.free(sp.name);
            self.allocator.free(sp.genes);
        }
        self.allocator.free(self.specs);
        for (self.owned_names) |gn| self.allocator.free(gn);
        self.allocator.free(self.owned_names);
    }
};

fn clusterGenesFromStats(
    allocator: std.mem.Allocator,
    gene_names: []const []const u8,
    gene_sums: []const f64, // [n_genes * m_tr]
    gene_sqs: []const f64, // [n_genes * m_tr]
    tr_counts: []const usize,
    k_prog: usize,
) !AutoModuleResult {
    const n_genes = gene_names.len;
    const m_tr = tr_counts.len;
    if (n_genes < k_prog or m_tr == 0 or k_prog == 0) return error.InsufficientGenesForAutoK;

    var total_tr: usize = 0;
    for (tr_counts) |c| total_tr += c;
    if (total_tr == 0) return error.NoMatchingCells;

    const GeneScore = struct { idx: usize, f_stat: f64 };
    var scored = std.ArrayListUnmanaged(GeneScore).empty;
    defer scored.deinit(allocator);

    for (0..n_genes) |g| {
        var g_tot_sum: f64 = 0.0;
        for (0..m_tr) |m| g_tot_sum += gene_sums[g * m_tr + m];
        const gm = g_tot_sum / @as(f64, @floatFromInt(total_tr));
        if (gm < 1e-6) continue;

        var ss_between: f64 = 0.0;
        var ss_within: f64 = 0.0;
        for (0..m_tr) |m| {
            const cnt_f = @as(f64, @floatFromInt(@max(tr_counts[m], 1)));
            const mean_m = gene_sums[g * m_tr + m] / cnt_f;
            const d_b = mean_m - gm;
            ss_between += cnt_f * d_b * d_b;
            ss_within += @max(gene_sqs[g * m_tr + m] - cnt_f * mean_m * mean_m, 0.0);
        }
        const f_val = ss_between / @max(ss_within, 1e-6);
        try scored.append(allocator, .{ .idx = g, .f_stat = f_val });
    }
    if (scored.items.len < k_prog) return error.InsufficientGenesForAutoK;

    std.mem.sort(GeneScore, scored.items, {}, struct {
        fn lessThan(_: void, a: GeneScore, b: GeneScore) bool {
            return a.f_stat > b.f_stat;
        }
    }.lessThan);

    const n_top = @min(scored.items.len, @max(k_prog * 20, 120));
    const prof = try allocator.alloc(f64, n_top * m_tr);
    defer allocator.free(prof);

    for (0..n_top) |ti| {
        const g = scored.items[ti].idx;
        var row_mean: f64 = 0.0;
        for (0..m_tr) |m| {
            const val = gene_sums[g * m_tr + m] / @as(f64, @floatFromInt(@max(tr_counts[m], 1)));
            prof[ti * m_tr + m] = val;
            row_mean += val;
        }
        row_mean /= @as(f64, @floatFromInt(m_tr));
        var row_var: f64 = 0.0;
        for (0..m_tr) |m| {
            const d = prof[ti * m_tr + m] - row_mean;
            row_var += d * d;
        }
        const row_std = @max(math.sqrt(row_var / @as(f64, @floatFromInt(m_tr))), 1e-6);
        for (0..m_tr) |m| prof[ti * m_tr + m] = (prof[ti * m_tr + m] - row_mean) / row_std;
    }

    // Deterministic farthest-point seeding + 20-iter K-Means on standardized temporal trajectories
    const centroids = try allocator.alloc(f64, k_prog * m_tr);
    defer allocator.free(centroids);
    const new_c = try allocator.alloc(f64, k_prog * m_tr);
    defer allocator.free(new_c);
    const c_cnts = try allocator.alloc(usize, k_prog);
    defer allocator.free(c_cnts);
    const assign = try allocator.alloc(usize, n_top);
    defer allocator.free(assign);
    const min_d2 = try allocator.alloc(f64, n_top);
    defer allocator.free(min_d2);
    @memset(min_d2, math.inf(f64));

    var seed_idx: usize = 0;
    for (0..k_prog) |c_k| {
        @memcpy(centroids[c_k * m_tr .. (c_k + 1) * m_tr], prof[seed_idx * m_tr .. (seed_idx + 1) * m_tr]);
        var next_seed: usize = 0;
        var best_d2: f64 = -1.0;
        for (0..n_top) |ti| {
            var d2: f64 = 0.0;
            for (0..m_tr) |m| {
                const df = prof[ti * m_tr + m] - centroids[c_k * m_tr + m];
                d2 += df * df;
            }
            if (d2 < min_d2[ti]) min_d2[ti] = d2;
            if (min_d2[ti] > best_d2) {
                best_d2 = min_d2[ti];
                next_seed = ti;
            }
        }
        seed_idx = next_seed;
    }

    @memset(assign, 0);
    for (0..20) |_| {
        var changed = false;
        @memset(new_c, 0.0);
        @memset(c_cnts, 0);
        for (0..n_top) |ti| {
            var best_k: usize = 0;
            var best_d: f64 = math.inf(f64);
            for (0..k_prog) |ck| {
                var d2: f64 = 0.0;
                for (0..m_tr) |m| {
                    const df = prof[ti * m_tr + m] - centroids[ck * m_tr + m];
                    d2 += df * df;
                }
                if (d2 < best_d) {
                    best_d = d2;
                    best_k = ck;
                }
            }
            if (assign[ti] != best_k) {
                assign[ti] = best_k;
                changed = true;
            }
            c_cnts[best_k] += 1;
            for (0..m_tr) |m| new_c[best_k * m_tr + m] += prof[ti * m_tr + m];
        }
        for (0..k_prog) |ck| {
            if (c_cnts[ck] > 0) {
                const inv_c = 1.0 / @as(f64, @floatFromInt(c_cnts[ck]));
                for (0..m_tr) |m| centroids[ck * m_tr + m] = new_c[ck * m_tr + m] * inv_c;
            }
        }
        if (!changed) break;
    }

    // Guarantee every cluster has >= 1 gene by assigning largest-distance member if needed
    @memset(c_cnts, 0);
    for (assign) |ak| c_cnts[ak] += 1;
    for (0..k_prog) |ck| {
        if (c_cnts[ck] == 0) {
            var donor: usize = 0;
            for (0..n_top) |ti| {
                if (c_cnts[assign[ti]] > 1) {
                    donor = ti;
                    break;
                }
            }
            c_cnts[assign[donor]] -= 1;
            assign[donor] = ck;
            c_cnts[ck] = 1;
        }
    }

    const specs = try allocator.alloc(ModuleSpec, k_prog);
    errdefer allocator.free(specs);
    const owned_names = try allocator.alloc([]u8, n_top);
    errdefer allocator.free(owned_names);
    const buckets = try allocator.alloc(std.ArrayListUnmanaged([]const u8), k_prog);
    defer {
        for (buckets) |*b| b.deinit(allocator);
        allocator.free(buckets);
    }
    for (buckets) |*b| b.* = .empty;

    for (0..n_top) |ti| {
        owned_names[ti] = try allocator.dupe(u8, gene_names[scored.items[ti].idx]);
        try buckets[assign[ti]].append(allocator, owned_names[ti]);
    }
    for (0..k_prog) |ck| {
        const nm = try std.fmt.allocPrint(allocator, "Prog_{d}", .{ck});
        specs[ck] = .{ .name = nm, .genes = try buckets[ck].toOwnedSlice(allocator) };
    }
    return AutoModuleResult{ .allocator = allocator, .specs = specs, .owned_names = owned_names };
}

pub fn discoverAutoModulesCsv(
    allocator: std.mem.Allocator,
    umi_csv_path: []const u8,
    meta_csv_path: []const u8,
    time_col_name: []const u8,
    lib_col_name: ?[]const u8,
    train_labels: []const []const u8,
    k_prog: usize,
    opts: PreprocOptions,
) !AutoModuleResult {
    var time_map = std.StringHashMapUnmanaged(usize){};
    defer time_map.deinit(allocator);
    for (train_labels, 0..) |lbl, idx| try time_map.put(allocator, lbl, idx);

    var meta_tbl = try streamMetadataMap(allocator, meta_csv_path, time_col_name, lib_col_name, .{ .scale_train_labels = train_labels }, &time_map);
    defer meta_tbl.deinit();

    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);

    var u_stream = try AutoLineStream.open(allocator, umi_csv_path);
    defer u_stream.close();
    const hdr_line = (try u_stream.nextLine(&line_buf)) orelse return error.EmptyMatrix;
    var u_sep: u8 = ',';
    if (std.mem.indexOfScalar(u8, hdr_line, ',') == null and std.mem.indexOfScalar(u8, hdr_line, '\t') != null) u_sep = '\t';

    const m_tr = train_labels.len;
    const tr_counts = try allocator.alloc(usize, m_tr);
    defer allocator.free(tr_counts);
    @memset(tr_counts, 0);

    var col_to_kept = std.ArrayListUnmanaged(?usize).empty;
    defer col_to_kept.deinit(allocator);
    var kept_tp = std.ArrayListUnmanaged(usize).empty;
    defer kept_tp.deinit(allocator);
    var kept_lib = std.ArrayListUnmanaged(f64).empty;
    defer kept_lib.deinit(allocator);

    var h_it = std.mem.splitScalar(u8, hdr_line, u_sep);
    var col_idx: usize = 0;
    while (h_it.next()) |raw_tok| : (col_idx += 1) {
        if (col_idx == 0) {
            try col_to_kept.append(allocator, null);
            continue;
        }
        const tok = stripQuotes(raw_tok);
        if (meta_tbl.map.get(tok)) |rec| {
            try col_to_kept.append(allocator, kept_tp.items.len);
            try kept_tp.append(allocator, rec.tp_idx);
            tr_counts[rec.tp_idx] += 1;
            try kept_lib.append(allocator, if (rec.has_lib) rec.lib else 1e4);
        } else {
            try col_to_kept.append(allocator, null);
        }
    }

    var gene_names = std.ArrayListUnmanaged([]const u8).empty;
    defer {
        for (gene_names.items) |gn| allocator.free(gn);
        gene_names.deinit(allocator);
    }
    var gene_sums = std.ArrayListUnmanaged(f64).empty;
    defer gene_sums.deinit(allocator);
    var gene_sqs = std.ArrayListUnmanaged(f64).empty;
    defer gene_sqs.deinit(allocator);

    const row_sums = try allocator.alloc(f64, m_tr);
    defer allocator.free(row_sums);
    const row_sqs = try allocator.alloc(f64, m_tr);
    defer allocator.free(row_sqs);

    while (try u_stream.nextLine(&line_buf)) |row| {
        if (row.len == 0) continue;
        const first_comma = std.mem.indexOfScalar(u8, row, u_sep) orelse continue;
        const gname = stripQuotes(row[0..first_comma]);
        @memset(row_sums, 0.0);
        @memset(row_sqs, 0.0);

        var rest = row[first_comma + 1 ..];
        var c_ptr: usize = 1;
        while (c_ptr < col_to_kept.items.len) : (c_ptr += 1) {
            const next_d = std.mem.indexOfScalar(u8, rest, u_sep);
            const tok_raw = if (next_d) |d| rest[0..d] else rest;
            if (col_to_kept.items[c_ptr]) |k_slot| {
                const tok = stripQuotes(tok_raw);
                if (!(tok.len == 1 and tok[0] == '0')) {
                    const val = std.fmt.parseFloat(f64, tok) catch 0.0;
                    if (val != 0.0) {
                        const inv_l = if (opts.lib_scale > 0.0) opts.lib_scale / @max(kept_lib.items[k_slot], 1.0) else 1.0;
                        var nv = val * inv_l;
                        if (opts.use_log1p) nv = @log(1.0 + nv);
                        if (opts.use_expm1) nv = math.expm1(@min(nv, 12.0));
                        const tp = kept_tp.items[k_slot];
                        row_sums[tp] += nv;
                        row_sqs[tp] += nv * nv;
                    }
                }
            }
            if (next_d) |d| rest = rest[d + 1 ..] else break;
        }
        try gene_names.append(allocator, try allocator.dupe(u8, gname));
        try gene_sums.appendSlice(allocator, row_sums);
        try gene_sqs.appendSlice(allocator, row_sqs);
    }

    return clusterGenesFromStats(allocator, gene_names.items, gene_sums.items, gene_sqs.items, tr_counts, k_prog);
}

pub fn discoverAutoModulesMtx(
    allocator: std.mem.Allocator,
    mtx_path: []const u8,
    features_path: []const u8,
    barcodes_path: []const u8,
    meta_csv_path: []const u8,
    time_col_name: []const u8,
    train_labels: []const []const u8,
    k_prog: usize,
    opts: PreprocOptions,
) !AutoModuleResult {
    var time_map = std.StringHashMapUnmanaged(usize){};
    defer time_map.deinit(allocator);
    for (train_labels, 0..) |lbl, idx| try time_map.put(allocator, lbl, idx);

    var meta_tbl = try streamMetadataMap(allocator, meta_csv_path, time_col_name, null, .{ .scale_train_labels = train_labels }, &time_map);
    defer meta_tbl.deinit();

    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);

    const m_tr = train_labels.len;
    const tr_counts = try allocator.alloc(usize, m_tr);
    defer allocator.free(tr_counts);
    @memset(tr_counts, 0);

    var col_to_kept = std.ArrayListUnmanaged(?usize).empty;
    defer col_to_kept.deinit(allocator);
    var kept_tp = std.ArrayListUnmanaged(usize).empty;
    defer kept_tp.deinit(allocator);
    {
        var b_stream = try AutoLineStream.open(allocator, barcodes_path);
        defer b_stream.close();
        while (try b_stream.nextLine(&line_buf)) |row| {
            if (row.len == 0) continue;
            const sp = std.mem.indexOfAny(u8, row, ",\t");
            const bc = stripQuotes(if (sp) |s| row[0..s] else row);
            if (meta_tbl.map.get(bc)) |rec| {
                try col_to_kept.append(allocator, kept_tp.items.len);
                try kept_tp.append(allocator, rec.tp_idx);
                tr_counts[rec.tp_idx] += 1;
            } else {
                try col_to_kept.append(allocator, null);
            }
        }
    }

    var gene_names = std.ArrayListUnmanaged([]const u8).empty;
    defer {
        for (gene_names.items) |gn| allocator.free(gn);
        gene_names.deinit(allocator);
    }
    {
        var f_stream = try AutoLineStream.open(allocator, features_path);
        defer f_stream.close();
        while (try f_stream.nextLine(&line_buf)) |row| {
            if (row.len == 0) continue;
            var gname: []const u8 = stripQuotes(row);
            if (std.mem.indexOfAny(u8, row, "\t,")) |sp1| {
                const rest = row[sp1 + 1 ..];
                const sp2 = std.mem.indexOfAny(u8, rest, "\t,");
                gname = stripQuotes(if (sp2) |s2| rest[0..s2] else rest);
            }
            try gene_names.append(allocator, try allocator.dupe(u8, gname));
        }
    }

    const n_genes = gene_names.items.len;
    const n_kept = kept_tp.items.len;
    const kept_lib = try allocator.alloc(f64, n_kept);
    defer allocator.free(kept_lib);
    @memset(kept_lib, 0.0);

    // Pass 1 computes library sizes if lib_scale > 0; Pass 2 accumulates normalized F-stats
    if (opts.lib_scale > 0.0) {
        var x_stream = try AutoLineStream.open(allocator, mtx_path);
        defer x_stream.close();
        var saw_dims = false;
        while (try x_stream.nextLine(&line_buf)) |row| {
            const tr = std.mem.trim(u8, row, " \t\r");
            if (tr.len == 0 or tr[0] == '%') continue;
            var it = std.mem.tokenizeAny(u8, tr, " \t");
            if (!saw_dims) {
                saw_dims = true;
                continue;
            }
            _ = it.next() orelse continue;
            const c_1 = std.fmt.parseInt(usize, it.next() orelse continue, 10) catch continue;
            const val = std.fmt.parseFloat(f64, it.next() orelse "1.0") catch 0.0;
            if (c_1 == 0 or c_1 - 1 >= col_to_kept.items.len) continue;
            if (col_to_kept.items[c_1 - 1]) |ks| kept_lib[ks] += val;
        }
    }

    const gene_sums = try allocator.alloc(f64, n_genes * m_tr);
    defer allocator.free(gene_sums);
    @memset(gene_sums, 0.0);
    const gene_sqs = try allocator.alloc(f64, n_genes * m_tr);
    defer allocator.free(gene_sqs);
    @memset(gene_sqs, 0.0);

    {
        var x_stream = try AutoLineStream.open(allocator, mtx_path);
        defer x_stream.close();
        var saw_dims = false;
        while (try x_stream.nextLine(&line_buf)) |row| {
            const tr = std.mem.trim(u8, row, " \t\r");
            if (tr.len == 0 or tr[0] == '%') continue;
            var it = std.mem.tokenizeAny(u8, tr, " \t");
            if (!saw_dims) {
                saw_dims = true;
                continue;
            }
            const r_1 = std.fmt.parseInt(usize, it.next() orelse continue, 10) catch continue;
            const c_1 = std.fmt.parseInt(usize, it.next() orelse continue, 10) catch continue;
            const val = std.fmt.parseFloat(f64, it.next() orelse "1.0") catch 0.0;
            if (r_1 == 0 or c_1 == 0 or val == 0.0) continue;
            if (r_1 - 1 >= n_genes or c_1 - 1 >= col_to_kept.items.len) continue;
            const ks = col_to_kept.items[c_1 - 1] orelse continue;
            const inv_l = if (opts.lib_scale > 0.0) opts.lib_scale / @max(kept_lib[ks], 1.0) else 1.0;
            var nv = val * inv_l;
            if (opts.use_log1p) nv = @log(1.0 + nv);
            if (opts.use_expm1) nv = math.expm1(@min(nv, 12.0));
            const tp = kept_tp.items[ks];
            const gi = r_1 - 1;
            gene_sums[gi * m_tr + tp] += nv;
            gene_sqs[gi * m_tr + tp] += nv * nv;
        }
    }

    return clusterGenesFromStats(allocator, gene_names.items, gene_sums, gene_sqs, tr_counts, k_prog);
}

pub fn discoverAutoModulesH5ad(
    allocator: std.mem.Allocator,
    h5ad_path: []const u8,
    obs_time_col: []const u8,
    train_labels: []const []const u8,
    k_prog: usize,
    opts: PreprocOptions,
) !AutoModuleResult {
    var api = try Hdf5Api.load();
    defer api.close();

    const path_z = try allocator.dupeZ(u8, h5ad_path);
    defer allocator.free(path_z);
    const file_id = api.H5Fopen(path_z.ptr, 0, 0);
    if (file_id < 0) return error.Hdf5OpenFailed;
    defer _ = api.H5Fclose(file_id);

    var time_map = std.StringHashMapUnmanaged(usize){};
    defer time_map.deinit(allocator);
    for (train_labels, 0..) |lbl, idx| try time_map.put(allocator, lbl, idx);

    const var_names_z = try api.readStringList(allocator, file_id, "/var/_index");
    defer {
        for (var_names_z) |s| allocator.free(s);
        allocator.free(var_names_z);
    }
    const var_names = try allocator.alloc([]const u8, var_names_z.len);
    defer allocator.free(var_names);
    for (var_names_z, 0..) |vz, i| var_names[i] = vz;

    const cat_v07_z = try std.fmt.allocPrintSentinel(allocator, "/obs/__categories/{s}", .{obs_time_col}, 0);
    defer allocator.free(cat_v07_z);
    const obs_col_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}", .{obs_time_col}, 0);
    defer allocator.free(obs_col_z);
    const cat_v08_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}/categories", .{obs_time_col}, 0);
    defer allocator.free(cat_v08_z);
    const codes_v08_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}/codes", .{obs_time_col}, 0);
    defer allocator.free(codes_v08_z);

    var cat_strs: [][:0]u8 = &.{};
    var cat_codes: []i64 = &.{};
    defer {
        for (cat_strs) |s| allocator.free(s);
        if (cat_strs.len > 0) allocator.free(cat_strs);
        if (cat_codes.len > 0) allocator.free(cat_codes);
    }
    if (api.H5Lexists(file_id, cat_v07_z.ptr, 0) > 0) {
        cat_strs = try api.readStringList(allocator, file_id, cat_v07_z.ptr);
        cat_codes = try api.read1DI64(allocator, file_id, obs_col_z.ptr);
    } else if (api.H5Lexists(file_id, cat_v08_z.ptr, 0) > 0) {
        cat_strs = try api.readStringList(allocator, file_id, cat_v08_z.ptr);
        cat_codes = try api.read1DI64(allocator, file_id, codes_v08_z.ptr);
    } else {
        const raw_strs = try api.readStringList(allocator, file_id, obs_col_z.ptr);
        defer {
            for (raw_strs) |s| allocator.free(s);
            allocator.free(raw_strs);
        }
        cat_codes = try allocator.alloc(i64, raw_strs.len);
        for (raw_strs, 0..) |rs, i| cat_codes[i] = if (time_map.get(rs)) |ti| @as(i64, @intCast(ti)) else -1;
    }

    const n_cells = cat_codes.len;
    const cell_tp_idx = try allocator.alloc(?usize, n_cells);
    defer allocator.free(cell_tp_idx);
    const m_tr = train_labels.len;
    const tr_counts = try allocator.alloc(usize, m_tr);
    defer allocator.free(tr_counts);
    @memset(tr_counts, 0);

    if (cat_strs.len > 0) {
        const code_to_tp = try allocator.alloc(?usize, cat_strs.len);
        defer allocator.free(code_to_tp);
        for (cat_strs, 0..) |cs, ci| code_to_tp[ci] = time_map.get(cs);
        for (cat_codes, 0..) |cd, ci| {
            const tp = if (cd >= 0 and @as(usize, @intCast(cd)) < code_to_tp.len) code_to_tp[@as(usize, @intCast(cd))] else null;
            cell_tp_idx[ci] = tp;
            if (tp) |t| tr_counts[t] += 1;
        }
    } else {
        for (cat_codes, 0..) |cd, ci| {
            const tp: ?usize = if (cd >= 0) @as(usize, @intCast(cd)) else null;
            cell_tp_idx[ci] = tp;
            if (tp) |t| tr_counts[t] += 1;
        }
    }

    const indptr = try api.read1DI64(allocator, file_id, "/X/indptr");
    defer allocator.free(indptr);
    const dset_data = api.H5Dopen2(file_id, "/X/data", 0);
    if (dset_data < 0) return error.Hdf5DatasetOpenFailed;
    defer _ = api.H5Dclose(dset_data);
    const dset_indices = api.H5Dopen2(file_id, "/X/indices", 0);
    if (dset_indices < 0) return error.Hdf5DatasetOpenFailed;
    defer _ = api.H5Dclose(dset_indices);
    const fspace_data = api.H5Dget_space(dset_data);
    defer _ = api.H5Sclose(fspace_data);
    const fspace_idx = api.H5Dget_space(dset_indices);
    defer _ = api.H5Sclose(fspace_idx);

    const n_genes = var_names.len;
    const gene_sums = try allocator.alloc(f64, n_genes * m_tr);
    defer allocator.free(gene_sums);
    @memset(gene_sums, 0.0);
    const gene_sqs = try allocator.alloc(f64, n_genes * m_tr);
    defer allocator.free(gene_sqs);
    @memset(gene_sqs, 0.0);

    var val_chunk = std.ArrayListUnmanaged(f64).empty;
    defer val_chunk.deinit(allocator);
    var idx_chunk = std.ArrayListUnmanaged(i64).empty;
    defer idx_chunk.deinit(allocator);

    var c0: usize = 0;
    while (c0 < n_cells) {
        const c1 = @min(c0 + 512, n_cells);
        const p0 = @as(u64, @intCast(indptr[c0]));
        const p1 = @as(u64, @intCast(indptr[c1]));
        const nnz = @as(usize, @intCast(p1 - p0));
        if (nnz > 0) {
            try val_chunk.resize(allocator, nnz);
            try idx_chunk.resize(allocator, nnz);
            const start_arr = [1]u64{p0};
            const count_arr = [1]u64{@as(u64, @intCast(nnz))};
            const mem_space = api.H5Screate_simple(1, &count_arr, null);
            defer _ = api.H5Sclose(mem_space);
            _ = api.H5Sselect_hyperslab(fspace_data, 0, &start_arr, null, &count_arr, null);
            _ = api.H5Sselect_hyperslab(fspace_idx, 0, &start_arr, null, &count_arr, null);
            if (api.H5Dread(dset_data, api.t_double, mem_space, fspace_data, 0, val_chunk.items.ptr) < 0) return error.Hdf5ReadFailed;
            if (api.H5Dread(dset_indices, api.t_int64, mem_space, fspace_idx, 0, idx_chunk.items.ptr) < 0) return error.Hdf5ReadFailed;

            for (c0..c1) |c| {
                const tp = cell_tp_idx[c] orelse continue;
                const rel0 = @as(usize, @intCast(indptr[c] - indptr[c0]));
                const rel1 = @as(usize, @intCast(indptr[c + 1] - indptr[c0]));
                var row_lib: f64 = 0.0;
                if (opts.lib_scale > 0.0) {
                    for (rel0..rel1) |pos| row_lib += val_chunk.items[pos];
                }
                const inv_l = if (opts.lib_scale > 0.0) opts.lib_scale / @max(row_lib, 1.0) else 1.0;
                for (rel0..rel1) |pos| {
                    const v = val_chunk.items[pos];
                    if (v == 0.0) continue;
                    const g_i = @as(usize, @intCast(idx_chunk.items[pos]));
                    if (g_i >= n_genes) continue;
                    var nv = v * inv_l;
                    if (opts.use_log1p) nv = @log(1.0 + nv);
                    if (opts.use_expm1) nv = math.expm1(@min(nv, 12.0));
                    gene_sums[g_i * m_tr + tp] += nv;
                    gene_sqs[g_i * m_tr + tp] += nv * nv;
                }
            }
        }
        c0 = c1;
    }

    return clusterGenesFromStats(allocator, var_names, gene_sums, gene_sqs, tr_counts, k_prog);
}

pub const TabularMatrix = struct {
    allocator: std.mem.Allocator,
    col_names: [][]u8,
    num_rows: usize,
    num_cols: usize,
    /// Row-major [num_rows x num_cols] numeric values
    data: []f64,

    pub fn findColumn(self: *const TabularMatrix, name: []const u8) ?usize {
        for (self.col_names, 0..) |cn, ci| {
            if (std.mem.eql(u8, cn, name)) return ci;
        }
        return null;
    }

    pub fn deinit(self: *TabularMatrix) void {
        for (self.col_names) |cn| self.allocator.free(cn);
        self.allocator.free(self.col_names);
        self.allocator.free(self.data);
    }
};

/// Loads a numeric cells x columns CSV/TSV(.gz) matrix with header names.
pub fn loadTabularMatrix(allocator: std.mem.Allocator, path: []const u8) !TabularMatrix {
    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);
    var stream = try AutoLineStream.open(allocator, path);
    defer stream.close();

    const hdr = (try stream.nextLine(&line_buf)) orelse return error.EmptyMatrix;
    var sep: u8 = ',';
    if (std.mem.indexOfScalar(u8, hdr, ',') == null and std.mem.indexOfScalar(u8, hdr, '\t') != null) sep = '\t';

    var col_names = std.ArrayListUnmanaged([]u8).empty;
    errdefer {
        for (col_names.items) |cn| allocator.free(cn);
        col_names.deinit(allocator);
    }
    var h_it = std.mem.splitScalar(u8, hdr, sep);
    while (h_it.next()) |raw| try col_names.append(allocator, try allocator.dupe(u8, stripQuotes(raw)));
    const n_cols = col_names.items.len;
    if (n_cols == 0) return error.EmptyMatrix;

    var values = std.ArrayListUnmanaged(f64).empty;
    defer values.deinit(allocator);
    var n_rows: usize = 0;

    while (try stream.nextLine(&line_buf)) |row| {
        if (row.len == 0) continue;
        var it = std.mem.splitScalar(u8, row, sep);
        var c_i: usize = 0;
        while (c_i < n_cols) : (c_i += 1) {
            const raw = it.next() orelse "0";
            const v = std.fmt.parseFloat(f64, stripQuotes(raw)) catch 0.0;
            try values.append(allocator, v);
        }
        n_rows += 1;
    }
    if (n_rows == 0) return error.EmptyMatrix;

    return TabularMatrix{
        .allocator = allocator,
        .col_names = try col_names.toOwnedSlice(allocator),
        .num_rows = n_rows,
        .num_cols = n_cols,
        .data = try values.toOwnedSlice(allocator),
    };
}

/// Loads a pre-extracted `[cells x features]` CSV/TSV(.gz) table grouped by `time_col_name`.
pub fn loadTabularCohort(
    allocator: std.mem.Allocator,
    table_path: []const u8,
    time_col_name: []const u8,
    module_cols: []const []const u8,
    time_specs: []const TimeLabelSpec,
    opts: PreprocOptions,
) !LoadedCohort {
    var time_map = std.StringHashMapUnmanaged(usize){};
    defer time_map.deinit(allocator);
    for (time_specs, 0..) |ts, idx| try time_map.put(allocator, ts.label, idx);

    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);
    var stream = try AutoLineStream.open(allocator, table_path);
    defer stream.close();

    const hdr = (try stream.nextLine(&line_buf)) orelse return error.EmptyMatrix;
    var sep: u8 = ',';
    if (std.mem.indexOfScalar(u8, hdr, ',') == null and std.mem.indexOfScalar(u8, hdr, '\t') != null) sep = '\t';

    const k_mod = module_cols.len;
    const p_anc = opts.anchor_cols.len;
    var t_col_idx: ?usize = null;
    var g_col_idx: ?usize = null;
    const mod_idx = try allocator.alloc(?usize, k_mod);
    defer allocator.free(mod_idx);
    @memset(mod_idx, null);
    const anc_idx = try allocator.alloc(?usize, p_anc);
    defer allocator.free(anc_idx);
    @memset(anc_idx, null);

    var h_it = std.mem.splitScalar(u8, hdr, sep);
    var col_i: usize = 0;
    while (h_it.next()) |raw| : (col_i += 1) {
        const tok = stripQuotes(raw);
        if (std.mem.eql(u8, tok, time_col_name)) t_col_idx = col_i;
        if (opts.growth_col) |gc| {
            if (std.mem.eql(u8, tok, gc)) g_col_idx = col_i;
        }
        for (module_cols, 0..) |mc, mi| {
            if (std.mem.eql(u8, tok, mc)) mod_idx[mi] = col_i;
        }
        for (opts.anchor_cols, 0..) |ac, ai| {
            if (std.mem.eql(u8, tok, ac)) anc_idx[ai] = col_i;
        }
    }
    const tc = t_col_idx orelse return error.MetadataTimeColumnMissing;
    for (mod_idx) |mi| {
        if (mi == null) return error.ModuleColumnMissing;
    }
    if (opts.growth_col != null and g_col_idx == null) return error.MetadataGrowthColumnMissing;
    for (anc_idx) |ai| {
        if (ai == null) return error.MetadataAnchorColumnMissing;
    }

    var row_tps = std.ArrayListUnmanaged(?usize).empty;
    defer row_tps.deinit(allocator);
    var row_vals = std.ArrayListUnmanaged(f64).empty;
    defer row_vals.deinit(allocator);
    var row_ancs = std.ArrayListUnmanaged(f64).empty;
    defer row_ancs.deinit(allocator);
    var row_gr = std.ArrayListUnmanaged(f64).empty;
    defer row_gr.deinit(allocator);

    const tmp_m = try allocator.alloc(f64, k_mod);
    defer allocator.free(tmp_m);
    const tmp_a = try allocator.alloc(f64, p_anc);
    defer allocator.free(tmp_a);

    while (try stream.nextLine(&line_buf)) |row| {
        if (row.len == 0) continue;
        var tp_val: ?usize = null;
        var g_val: f64 = 0.0;
        @memset(tmp_m, 0.0);
        @memset(tmp_a, 0.0);

        var it = std.mem.splitScalar(u8, row, sep);
        var ci: usize = 0;
        while (it.next()) |raw| : (ci += 1) {
            const tok = stripQuotes(raw);
            if (ci == tc) {
                tp_val = time_map.get(tok);
            } else {
                const fv = std.fmt.parseFloat(f64, tok) catch 0.0;
                if (g_col_idx != null and ci == g_col_idx.?) g_val = fv;
                for (mod_idx, 0..) |mi, k| {
                    if (ci == mi.?) tmp_m[k] = if (opts.use_log1p) @log(1.0 + @max(fv, 0.0)) else fv;
                }
                for (anc_idx, 0..) |ai, p| {
                    if (ci == ai.?) tmp_a[p] = fv;
                }
            }
        }
        if (tp_val) |ti| {
            try row_tps.append(allocator, ti);
            try row_vals.appendSlice(allocator, tmp_m);
            if (p_anc > 0) try row_ancs.appendSlice(allocator, tmp_a);
            if (g_col_idx != null) try row_gr.append(allocator, g_val);
        }
    }

    const n_raw = row_tps.items.len;
    if (n_raw == 0) return error.NoMatchingCells;
    const raw_soa = try allocator.alloc(f64, k_mod * n_raw);
    defer allocator.free(raw_soa);
    const dummy_lib = try allocator.alloc(f64, n_raw);
    defer allocator.free(dummy_lib);
    @memset(dummy_lib, 1.0);
    for (0..n_raw) |c| {
        for (0..k_mod) |mi| raw_soa[mi * n_raw + c] = row_vals.items[c * k_mod + mi];
    }

    var dummy_lookup = try GeneLookup.init(allocator, &.{});
    defer dummy_lookup.deinit();

    return buildFinalCohort(
        allocator,
        k_mod,
        p_anc,
        time_specs,
        row_tps.items,
        dummy_lib,
        raw_soa,
        if (p_anc > 0) row_ancs.items else null,
        if (g_col_idx != null) row_gr.items else null,
        &dummy_lookup,
        n_raw,
        true,
        opts,
    );
}

pub const InspectReport = struct {
    allocator: std.mem.Allocator,
    format_label: []const u8,
    num_cells: usize,
    num_genes: usize,
    nnz: ?usize = null,
    meta_rows: usize = 0,
    columns: [][]u8,
    sample_genes: [][]u8,
    time_col_found: ?[]u8 = null,
    time_labels: [][]u8,
    time_counts: []usize,

    pub fn deinit(self: *InspectReport) void {
        for (self.columns) |c| self.allocator.free(c);
        self.allocator.free(self.columns);
        for (self.sample_genes) |g| self.allocator.free(g);
        self.allocator.free(self.sample_genes);
        if (self.time_col_found) |tc| self.allocator.free(tc);
        for (self.time_labels) |tl| self.allocator.free(tl);
        self.allocator.free(self.time_labels);
        self.allocator.free(self.time_counts);
    }
};

fn countTimeLabel(
    allocator: std.mem.Allocator,
    lbl: []const u8,
    lbl_idx_map: *std.StringHashMapUnmanaged(usize),
    labels: *std.ArrayListUnmanaged([]u8),
    counts: *std.ArrayListUnmanaged(usize),
) !void {
    if (lbl.len == 0) return;
    if (lbl_idx_map.get(lbl)) |idx| {
        counts.items[idx] += 1;
    } else {
        const owned = try allocator.dupe(u8, lbl);
        try lbl_idx_map.put(allocator, owned, labels.items.len);
        try labels.append(allocator, owned);
        try counts.append(allocator, 1);
    }
}

fn inspectMetaCsv(
    allocator: std.mem.Allocator,
    meta_path: []const u8,
    time_col_opt: ?[]const u8,
    out_cols: *std.ArrayListUnmanaged([]u8),
    out_t_labels: *std.ArrayListUnmanaged([]u8),
    out_t_counts: *std.ArrayListUnmanaged(usize),
    out_time_col: *?[]u8,
    out_rows: *usize,
) !void {
    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);
    var stream = try AutoLineStream.open(allocator, meta_path);
    defer stream.close();

    const hdr = (try stream.nextLine(&line_buf)) orelse return error.EmptyMatrix;
    var sep: u8 = ',';
    if (std.mem.indexOfScalar(u8, hdr, ',') == null and std.mem.indexOfScalar(u8, hdr, '\t') != null) sep = '\t';

    var t_idx: ?usize = null;
    var it = std.mem.splitScalar(u8, hdr, sep);
    var ci: usize = 0;
    while (it.next()) |raw| : (ci += 1) {
        const tok = stripQuotes(raw);
        if (ci == 0 and tok.len == 0) {
            try out_cols.append(allocator, try allocator.dupe(u8, "<index>"));
        } else {
            try out_cols.append(allocator, try allocator.dupe(u8, tok));
        }
        if (time_col_opt) |tc| {
            if (std.mem.eql(u8, tok, tc)) t_idx = ci;
        } else if (t_idx == null and (std.mem.eql(u8, tok, "Time") or std.mem.eql(u8, tok, "time") or std.mem.eql(u8, tok, "time_info"))) {
            t_idx = ci;
        }
    }
    if (t_idx) |ti| {
        out_time_col.* = try allocator.dupe(u8, out_cols.items[ti]);
    }

    var lbl_map = std.StringHashMapUnmanaged(usize){};
    defer lbl_map.deinit(allocator);
    while (try stream.nextLine(&line_buf)) |row| {
        if (row.len == 0) continue;
        out_rows.* += 1;
        if (t_idx) |ti| {
            var rit = std.mem.splitScalar(u8, row, sep);
            var col_j: usize = 0;
            while (rit.next()) |raw| : (col_j += 1) {
                if (col_j == ti) {
                    try countTimeLabel(allocator, stripQuotes(raw), &lbl_map, out_t_labels, out_t_counts);
                    break;
                }
            }
        }
    }
}

pub fn inspectCsv(
    allocator: std.mem.Allocator,
    csv_path: []const u8,
    meta_path_opt: ?[]const u8,
    time_col_opt: ?[]const u8,
    sample_limit: usize,
) !InspectReport {
    var cols = std.ArrayListUnmanaged([]u8).empty;
    var genes = std.ArrayListUnmanaged([]u8).empty;
    var t_lbls = std.ArrayListUnmanaged([]u8).empty;
    var t_cnts = std.ArrayListUnmanaged(usize).empty;
    var t_col_found: ?[]u8 = null;
    var meta_rows: usize = 0;

    if (meta_path_opt) |mp| {
        try inspectMetaCsv(allocator, mp, time_col_opt, &cols, &t_lbls, &t_cnts, &t_col_found, &meta_rows);
    }

    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);
    var u_stream = try AutoLineStream.open(allocator, csv_path);
    defer u_stream.close();

    const hdr = (try u_stream.nextLine(&line_buf)) orelse return error.EmptyMatrix;
    var sep: u8 = ',';
    if (std.mem.indexOfScalar(u8, hdr, ',') == null and std.mem.indexOfScalar(u8, hdr, '\t') != null) sep = '\t';

    var n_cells: usize = 0;
    var h_it = std.mem.splitScalar(u8, hdr, sep);
    var h_i: usize = 0;
    while (h_it.next()) |_| : (h_i += 1) {
        if (h_i > 0) n_cells += 1;
    }

    var n_genes: usize = 0;
    while (try u_stream.nextLine(&line_buf)) |row| {
        if (row.len == 0) continue;
        n_genes += 1;
        if (genes.items.len < sample_limit) {
            const first_c = std.mem.indexOfScalar(u8, row, sep) orelse row.len;
            try genes.append(allocator, try allocator.dupe(u8, stripQuotes(row[0..first_c])));
        }
    }

    return InspectReport{
        .allocator = allocator,
        .format_label = "csv",
        .num_cells = n_cells,
        .num_genes = n_genes,
        .meta_rows = meta_rows,
        .columns = try cols.toOwnedSlice(allocator),
        .sample_genes = try genes.toOwnedSlice(allocator),
        .time_col_found = t_col_found,
        .time_labels = try t_lbls.toOwnedSlice(allocator),
        .time_counts = try t_cnts.toOwnedSlice(allocator),
    };
}

pub fn inspectMtx(
    allocator: std.mem.Allocator,
    mtx_path: []const u8,
    features_path: []const u8,
    barcodes_path: []const u8,
    meta_path_opt: ?[]const u8,
    time_col_opt: ?[]const u8,
    sample_limit: usize,
) !InspectReport {
    var cols = std.ArrayListUnmanaged([]u8).empty;
    var genes = std.ArrayListUnmanaged([]u8).empty;
    var t_lbls = std.ArrayListUnmanaged([]u8).empty;
    var t_cnts = std.ArrayListUnmanaged(usize).empty;
    var t_col_found: ?[]u8 = null;
    var meta_rows: usize = 0;

    if (meta_path_opt) |mp| {
        try inspectMetaCsv(allocator, mp, time_col_opt, &cols, &t_lbls, &t_cnts, &t_col_found, &meta_rows);
    }

    var line_buf = std.ArrayListUnmanaged(u8).empty;
    defer line_buf.deinit(allocator);

    var n_cells: usize = 0;
    {
        var b_stream = try AutoLineStream.open(allocator, barcodes_path);
        defer b_stream.close();
        while (try b_stream.nextLine(&line_buf)) |row| {
            if (row.len > 0) n_cells += 1;
        }
    }

    var n_genes: usize = 0;
    {
        var f_stream = try AutoLineStream.open(allocator, features_path);
        defer f_stream.close();
        while (try f_stream.nextLine(&line_buf)) |row| {
            if (row.len == 0) continue;
            n_genes += 1;
            if (genes.items.len < sample_limit) {
                var gname: []const u8 = stripQuotes(row);
                if (std.mem.indexOfAny(u8, row, "\t,")) |sp1| {
                    const rest = row[sp1 + 1 ..];
                    const sp2 = std.mem.indexOfAny(u8, rest, "\t,");
                    gname = stripQuotes(if (sp2) |s2| rest[0..s2] else rest);
                }
                try genes.append(allocator, try allocator.dupe(u8, gname));
            }
        }
    }

    var nnz_opt: ?usize = null;
    {
        var x_stream = try AutoLineStream.open(allocator, mtx_path);
        defer x_stream.close();
        while (try x_stream.nextLine(&line_buf)) |row| {
            const tr = std.mem.trim(u8, row, " \t\r");
            if (tr.len == 0 or tr[0] == '%') continue;
            var it = std.mem.tokenizeAny(u8, tr, " \t");
            _ = it.next();
            _ = it.next();
            if (it.next()) |nnz_tok| {
                nnz_opt = std.fmt.parseInt(usize, nnz_tok, 10) catch null;
            }
            break;
        }
    }

    return InspectReport{
        .allocator = allocator,
        .format_label = "mtx",
        .num_cells = n_cells,
        .num_genes = n_genes,
        .nnz = nnz_opt,
        .meta_rows = meta_rows,
        .columns = try cols.toOwnedSlice(allocator),
        .sample_genes = try genes.toOwnedSlice(allocator),
        .time_col_found = t_col_found,
        .time_labels = try t_lbls.toOwnedSlice(allocator),
        .time_counts = try t_cnts.toOwnedSlice(allocator),
    };
}

pub fn inspectH5ad(
    allocator: std.mem.Allocator,
    h5ad_path: []const u8,
    time_col_opt: ?[]const u8,
    sample_limit: usize,
) !InspectReport {
    var api = try Hdf5Api.load();
    defer api.close();

    const path_z = try allocator.dupeZ(u8, h5ad_path);
    defer allocator.free(path_z);
    const file_id = api.H5Fopen(path_z.ptr, 0, 0);
    if (file_id < 0) return error.Hdf5OpenFailed;
    defer _ = api.H5Fclose(file_id);

    const var_names = try api.readStringList(allocator, file_id, "/var/_index");
    defer {
        for (var_names) |s| allocator.free(s);
        allocator.free(var_names);
    }

    var cols = std.ArrayListUnmanaged([]u8).empty;
    const obs_gid = api.H5Gopen2(file_id, "/obs", 0);
    if (obs_gid >= 0) {
        defer _ = api.H5Gclose(obs_gid);
        var n_objs: u64 = 0;
        if (api.H5Gget_num_objs(obs_gid, &n_objs) >= 0) {
            var name_buf: [256]u8 = undefined;
            for (0..@as(usize, @intCast(n_objs))) |oi| {
                const sz = api.H5Gget_objname_by_idx(obs_gid, @as(u64, @intCast(oi)), &name_buf, name_buf.len);
                if (sz > 0) {
                    const nlen = @min(@as(usize, @intCast(sz)), name_buf.len - 1);
                    const cname = name_buf[0..nlen];
                    if (std.mem.eql(u8, cname, "__categories") or std.mem.eql(u8, cname, "_index")) continue;
                    try cols.append(allocator, try allocator.dupe(u8, cname));
                }
            }
        }
    }

    const indptr = try api.read1DI64(allocator, file_id, "/X/indptr");
    defer allocator.free(indptr);
    const n_cells: usize = if (indptr.len > 0) indptr.len - 1 else 0;
    const nnz: usize = if (indptr.len > 0) @as(usize, @intCast(indptr[indptr.len - 1])) else 0;

    var t_lbls = std.ArrayListUnmanaged([]u8).empty;
    var t_cnts = std.ArrayListUnmanaged(usize).empty;
    var t_col_found: ?[]u8 = null;

    var chosen_tcol: ?[]const u8 = time_col_opt;
    if (chosen_tcol == null) {
        for (cols.items) |cn| {
            if (std.mem.eql(u8, cn, "Time") or std.mem.eql(u8, cn, "time") or std.mem.eql(u8, cn, "time_info")) {
                chosen_tcol = cn;
                break;
            }
        }
    }

    if (chosen_tcol) |tc| {
        const cat_v07_z = try std.fmt.allocPrintSentinel(allocator, "/obs/__categories/{s}", .{tc}, 0);
        defer allocator.free(cat_v07_z);
        const obs_col_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}", .{tc}, 0);
        defer allocator.free(obs_col_z);
        const cat_v08_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}/categories", .{tc}, 0);
        defer allocator.free(cat_v08_z);
        const codes_v08_z = try std.fmt.allocPrintSentinel(allocator, "/obs/{s}/codes", .{tc}, 0);
        defer allocator.free(codes_v08_z);

        var lbl_map = std.StringHashMapUnmanaged(usize){};
        defer lbl_map.deinit(allocator);

        if (api.H5Lexists(file_id, cat_v07_z.ptr, 0) > 0) {
            const cstrs = try api.readStringList(allocator, file_id, cat_v07_z.ptr);
            defer {
                for (cstrs) |s| allocator.free(s);
                allocator.free(cstrs);
            }
            const codes = try api.read1DI64(allocator, file_id, obs_col_z.ptr);
            defer allocator.free(codes);
            t_col_found = try allocator.dupe(u8, tc);
            for (codes) |cd| {
                if (cd >= 0 and @as(usize, @intCast(cd)) < cstrs.len) {
                    try countTimeLabel(allocator, cstrs[@as(usize, @intCast(cd))], &lbl_map, &t_lbls, &t_cnts);
                }
            }
        } else if (api.H5Lexists(file_id, cat_v08_z.ptr, 0) > 0) {
            const cstrs = try api.readStringList(allocator, file_id, cat_v08_z.ptr);
            defer {
                for (cstrs) |s| allocator.free(s);
                allocator.free(cstrs);
            }
            const codes = try api.read1DI64(allocator, file_id, codes_v08_z.ptr);
            defer allocator.free(codes);
            t_col_found = try allocator.dupe(u8, tc);
            for (codes) |cd| {
                if (cd >= 0 and @as(usize, @intCast(cd)) < cstrs.len) {
                    try countTimeLabel(allocator, cstrs[@as(usize, @intCast(cd))], &lbl_map, &t_lbls, &t_cnts);
                }
            }
        } else if (api.H5Lexists(file_id, obs_col_z.ptr, 0) > 0) {
            const raw_strs = api.readStringList(allocator, file_id, obs_col_z.ptr) catch null;
            if (raw_strs) |rs| {
                defer {
                    for (rs) |s| allocator.free(s);
                    allocator.free(rs);
                }
                t_col_found = try allocator.dupe(u8, tc);
                for (rs) |sv| try countTimeLabel(allocator, sv, &lbl_map, &t_lbls, &t_cnts);
            }
        }
    }

    const n_samp = @min(sample_limit, var_names.len);
    const sample_g = try allocator.alloc([]u8, n_samp);
    for (0..n_samp) |gi| sample_g[gi] = try allocator.dupe(u8, var_names[gi]);

    return InspectReport{
        .allocator = allocator,
        .format_label = "h5ad",
        .num_cells = n_cells,
        .num_genes = var_names.len,
        .nnz = nnz,
        .meta_rows = n_cells,
        .columns = try cols.toOwnedSlice(allocator),
        .sample_genes = sample_g,
        .time_col_found = t_col_found,
        .time_labels = try t_lbls.toOwnedSlice(allocator),
        .time_counts = try t_cnts.toOwnedSlice(allocator),
    };
}

pub fn inspectTable(
    allocator: std.mem.Allocator,
    table_path: []const u8,
    time_col_opt: ?[]const u8,
    sample_limit: usize,
) !InspectReport {
    var cols = std.ArrayListUnmanaged([]u8).empty;
    var t_lbls = std.ArrayListUnmanaged([]u8).empty;
    var t_cnts = std.ArrayListUnmanaged(usize).empty;
    var t_col_found: ?[]u8 = null;
    var n_rows: usize = 0;

    try inspectMetaCsv(allocator, table_path, time_col_opt, &cols, &t_lbls, &t_cnts, &t_col_found, &n_rows);

    const n_samp = @min(sample_limit, cols.items.len);
    const sample_g = try allocator.alloc([]u8, n_samp);
    for (0..n_samp) |i| sample_g[i] = try allocator.dupe(u8, cols.items[i]);

    return InspectReport{
        .allocator = allocator,
        .format_label = "table",
        .num_cells = n_rows,
        .num_genes = cols.items.len,
        .meta_rows = n_rows,
        .columns = try cols.toOwnedSlice(allocator),
        .sample_genes = sample_g,
        .time_col_found = t_col_found,
        .time_labels = try t_lbls.toOwnedSlice(allocator),
        .time_counts = try t_cnts.toOwnedSlice(allocator),
    };
}
