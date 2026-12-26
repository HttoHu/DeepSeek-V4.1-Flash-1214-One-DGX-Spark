//! Native embedded Streaming BF16 CUDA Vision encoder for DeepSeek-V4.1 (0086).
//!
//! Runs inside `tensorfold-dsv41` using the existing CUDA context, cuBLASLt, `glue.cu` vision
//! kernels, and `core.picture` (PNG/JPEG/WebP + Pillow resampling). Eliminates the Python/PyTorch
//! `dsv41-vision` sidecar container completely:
//!   - Idle GPU memory: 0 MiB
//!   - Idle host RAM:   < 1 MiB (safetensors header offsets only)
//!   - Active transient: ~183 MiB GPU + ~25 MiB host staging during encode, freed immediately on return.
const std = @import("std");
const Allocator = std.mem.Allocator;
const api = @import("engine_api");
const core = @import("core");
const picture = core.picture;
const cuda = @import("cuda");
const lt_mod = cuda.cublaslt;
const dk = @import("dsv41_kernels");

const log = std.log.scoped(.dsv41);

const malloc_trim_fn = @extern(?*const fn (usize) callconv(.c) c_int, .{ .name = "malloc_trim", .linkage = .weak });
const posix_fadvise_fn = @extern(?*const fn (c_int, i64, i64, c_int) callconv(.c) c_int, .{ .name = "posix_fadvise", .linkage = .weak });
const POSIX_FADV_DONTNEED: c_int = 4;

fn nowMs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}

fn h2dAsync(d: *const cuda.Driver, dst: u64, src: []const u8, stream: cuda.abi.Stream) !void {
    if (src.len == 0) return;
    try d.check(d.api.cuMemcpyHtoDAsync_v2(dst, src.ptr, src.len, stream), "cuMemcpyHtoDAsync");
}

fn d2hAsync(d: *const cuda.Driver, dst: []u8, src: u64, stream: cuda.abi.Stream) !void {
    if (dst.len == 0) return;
    try d.check(d.api.cuMemcpyDtoHAsync_v2(dst.ptr, src, dst.len, stream), "cuMemcpyDtoHAsync");
}

pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_VISION_NATIVE", false);
}

pub const VisionConfig = struct {
    layers: u32 = 32,
    dim: u32 = 1024,
    heads: u32 = 16,
    inter: u32 = 2816,
    patch: u32 = 14,
    theta: f64 = 10000.0,
    ratio: u32 = 3,
    max_tokens: u32 = 1024,
    min_pixels: u32 = 295936,
    max_wh_ratio: ?u32 = null,
    out_dim: u32 = 5120,
    image_token_id: u32 = 129264,
    eps: f32 = 1e-6,

    pub fn headDim(c: VisionConfig) u32 {
        return c.dim / c.heads;
    }
    pub fn patchValues(c: VisionConfig) u32 {
        return 3 * c.patch * c.patch;
    }
    pub fn alignIn(c: VisionConfig) u32 {
        return c.dim * c.ratio * c.ratio;
    }

    pub fn parse(a: Allocator, text: []const u8, out_dim: u32) !?VisionConfig {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), text, .{});
        if (root != .object) return null;
        const v = root.object.get("vision_config") orelse return null;
        if (v != .object) return null;
        var c: VisionConfig = .{ .out_dim = out_dim };
        const H = struct {
            fn num(o: std.json.ObjectMap, key: []const u8) ?f64 {
                const x = o.get(key) orelse return null;
                return switch (x) {
                    .integer => |i| @floatFromInt(i),
                    .float => |f| f,
                    else => null,
                };
            }
        };
        if (H.num(v.object, "num_hidden_layers")) |x| c.layers = @intFromFloat(x);
        if (H.num(v.object, "hidden_size")) |x| c.dim = @intFromFloat(x);
        if (H.num(v.object, "num_attention_heads")) |x| c.heads = @intFromFloat(x);
        if (H.num(v.object, "intermediate_size")) |x| c.inter = @intFromFloat(x);
        if (H.num(v.object, "patch_size")) |x| c.patch = @intFromFloat(x);
        if (H.num(v.object, "rope_theta")) |x| c.theta = x;
        if (H.num(v.object, "downsample_ratio")) |x| c.ratio = @intFromFloat(x);
        if (H.num(v.object, "max_image_tokens")) |x| c.max_tokens = @intFromFloat(x);
        if (H.num(v.object, "min_pixels")) |x| c.min_pixels = @intFromFloat(x);
        if (H.num(v.object, "max_wh_ratio")) |x| c.max_wh_ratio = @intFromFloat(x);
        if (H.num(root.object, "image_token_id")) |x| c.image_token_id = @intFromFloat(x);
        if (c.heads == 0 or c.dim % c.heads != 0 or c.headDim() != 64 or c.layers == 0 or c.patch == 0 or c.inter == 0 or c.ratio < 2)
            return error.UnsupportedVision;
        return c;
    }
};

// Exact DeepSeek image_processor.py geometry & BF16 patchification (matching metal/vision_prep.zig).
const Plan = struct { height: u32, width: u32, vit_h: u32, vit_w: u32, llm_h: u32, llm_w: u32 };

fn llmGrid(gh: u32, gw: u32, ratio: u32) [2]u32 {
    return .{ (gh + ratio - 1) / ratio, (gw + ratio - 1) / ratio };
}

fn spanTokens(lh: u32, lw: u32) u32 {
    return lh * (lw + 1) + 2;
}

fn solveGrid(height: f64, width: f64, patch: u32, ratio: u32, max_n: u32) [2]u32 {
    const r = height / width;
    const max_w = @sqrt(@as(f64, @floatFromInt(max_n - 2)) / r + 0.25) - 0.5;
    const max_h = max_w * r;
    const cell: u32 = patch * ratio;
    if (max_w < 1.0) return .{ (max_n - 2) / 2 * cell, cell };
    if (max_h < 1.0) return .{ cell, (max_n - 3) * cell };
    const c: f64 = @floatFromInt(cell);
    const beta = @min(@floor(max_w) * c / width, @floor(max_h) * c / height);
    const p: f64 = @floatFromInt(patch);
    return .{ @as(u32, @intFromFloat(@floor(height * beta / p))) * patch, @as(u32, @intFromFloat(@floor(width * beta / p))) * patch };
}

fn planImage(width_in: u32, height_in: u32, cfg: VisionConfig) Plan {
    var w: f64 = @floatFromInt(width_in);
    var h: f64 = @floatFromInt(height_in);
    if (cfg.max_wh_ratio) |r| if (w > h * @as(f64, @floatFromInt(r))) {
        w = h * @as(f64, @floatFromInt(r));
    };
    if (w * h > 0 and w * h < @as(f64, @floatFromInt(cfg.min_pixels))) {
        const ratio = @sqrt(@as(f64, @floatFromInt(cfg.min_pixels)) / (w * h));
        w = @floatFromInt(@as(u64, @intFromFloat(w * ratio)));
        h = @floatFromInt(@as(u64, @intFromFloat(h * ratio)));
    }
    const p = cfg.patch;
    var bw: u32 = @as(u32, @intFromFloat(@ceil(w / @as(f64, @floatFromInt(p))))) * p;
    var bh: u32 = @as(u32, @intFromFloat(@ceil(h / @as(f64, @floatFromInt(p))))) * p;
    var g = llmGrid(bh / p, bw / p, cfg.ratio);
    if (spanTokens(g[0], g[1]) > cfg.max_tokens) {
        const s = solveGrid(h, w, p, cfg.ratio, cfg.max_tokens);
        bh = s[0];
        bw = s[1];
        g = llmGrid(bh / p, bw / p, cfg.ratio);
    }
    return .{ .height = bh, .width = bw, .vit_h = bh / p, .vit_w = bw / p, .llm_h = g[0], .llm_w = g[1] };
}

fn roundEven(x: f64) u32 {
    const f = @floor(x);
    const d = x - f;
    const i: u32 = @intFromFloat(f);
    if (d > 0.5) return i + 1;
    if (d < 0.5) return i;
    return if (i % 2 == 0) i else i + 1;
}

fn contain(w: u32, h: u32, bw: u32, bh: u32) [2]u32 {
    const im: f64 = @as(f64, @floatFromInt(w)) / @as(f64, @floatFromInt(h));
    const dest: f64 = @as(f64, @floatFromInt(bw)) / @as(f64, @floatFromInt(bh));
    if (im == dest) return .{ bw, bh };
    if (im > dest) {
        const nh = @max(1, roundEven(@as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(w)) * @as(f64, @floatFromInt(bw))));
        return .{ bw, nh };
    }
    const nw = @max(1, roundEven(@as(f64, @floatFromInt(w)) / @as(f64, @floatFromInt(h)) * @as(f64, @floatFromInt(bh))));
    return .{ nw, bh };
}

fn bf16Round(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7f80_0000) == 0x7f80_0000) return @truncate(bits >> 16);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits + 0x7fff + lsb) >> 16);
}

fn makePatchesBf16(rgb: []const u8, height: u32, width: u32, p: u32, out: []u16) void {
    const nh = height / p;
    const nw = width / p;
    for (0..nh) |by| for (0..nw) |bx| for (0..3) |c| for (0..p) |y| for (0..p) |x| {
        const v: f32 = @floatFromInt(rgb[((by * p + y) * width + bx * p + x) * 3 + c]);
        const t = ((v / 255.0) - 0.5) / 0.5;
        out[((by * nw + bx) * 3 + c) * p * p + y * p + x] = bf16Round(t);
    };
}

fn ropeTable2D(out: [][2]f32, nh: u32, nw: u32, hd: u32, theta: f64) void {
    const half = hd / 2;
    const m = half / 2;
    var inv: [32]f32 = undefined;
    for (0..m) |i| inv[i] = @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(half))));
    for (0..nh) |h| for (0..nw) |w| for (0..half) |j| {
        const pos: f32 = @floatFromInt(if (j < m) h else w);
        const angle: f64 = pos * inv[j % m];
        out[(h * nw + w) * half + j] = .{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) };
    };
}

const TensorLoc = struct {
    shard_idx: u16,
    file_off: u64,
    nbytes: u64,
};

const GemmCache = struct {
    const max_entries = 16;
    const Key = struct { m: u64, n: u64, k: u64, x_rs: u64 };
    const Entry = struct { key: Key, gemm: lt_mod.Gemm };

    lt: *const lt_mod.Library,
    handle: lt_mod.Handle,
    ws_ptr: u64,
    ws_len: usize,
    entries: [max_entries]Entry = undefined,
    len: usize = 0,

    fn deinit(self: *GemmCache) void {
        for (self.entries[0..self.len]) |*e| e.gemm.deinit();
        self.len = 0;
    }

    /// Row-major ACC[m, n] (f32, stride n) = X[m, k] (bf16, stride x_rs) @ W[n, k]^T (bf16, stride k).
    fn runF32(self: *GemmCache, stream: cuda.Stream, x: u64, w: u64, acc: u64, m: u64, n: u64, k: u64, x_rs: u64) !void {
        const key: Key = .{ .m = m, .n = n, .k = k, .x_rs = x_rs };
        for (self.entries[0..self.len]) |*e| {
            if (std.meta.eql(e.key, key)) {
                return e.gemm.run(1.0, w, x, 0.0, acc, self.ws_ptr, self.ws_len, stream.handle);
            }
        }
        var g = try lt_mod.Gemm.init(self.lt, self.handle, .{
            .ta = .t,
            .tb = .n,
            .m = n,
            .n = m,
            .k = k,
            .a = .bf16,
            .b = .bf16,
            .c = .f32,
            .lda = k,
            .ldb = x_rs,
            .ldc = n,
        }, self.ws_len);
        if (self.len < max_entries) {
            self.entries[self.len] = .{ .key = key, .gemm = g };
            self.len += 1;
            return self.entries[self.len - 1].gemm.run(1.0, w, x, 0.0, acc, self.ws_ptr, self.ws_len, stream.handle);
        }
        defer g.deinit();
        return g.run(1.0, w, x, 0.0, acc, self.ws_ptr, self.ws_len, stream.handle);
    }
};

fn readFileSmall(gpa: Allocator, path: []const u8, limit: usize) ![]u8 {
    const path_z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(path_z);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end <= 0 or @as(usize, @intCast(end)) > limit) return error.FileTooBig;
    const len: usize = @intCast(end);
    const buf = try gpa.alloc(u8, len);
    errdefer gpa.free(buf);
    var got: usize = 0;
    while (got < len) {
        const n = std.c.pread(fd, buf.ptr + got, len - got, @intCast(got));
        if (n <= 0) return error.FileReadFailed;
        got += @intCast(n);
    }
    return buf;
}

fn preadExact(fd: std.c.fd_t, out: []u8, off: u64) !void {
    var got: usize = 0;
    while (got < out.len) {
        const n = std.c.pread(fd, out.ptr + got, out.len - got, @intCast(off + got));
        if (n <= 0) return error.VisionReadFailed;
        got += @intCast(n);
    }
}

pub const NativeVision = struct {
    gpa: Allocator,
    io: std.Io,
    driver: *const cuda.Driver,
    ctx: cuda.Context,
    kernels: *const dk.Kernels,
    cfg: VisionConfig,
    max_images: u32,
    max_rows: u32,
    shard_paths: [][:0]u8,
    tensors: std.StringHashMapUnmanaged(TensorLoc) = .empty,
    lock: std.atomic.Mutex = .unlocked,

    pub fn init(
        gpa: Allocator,
        io: std.Io,
        dir: []const u8,
        driver: *const cuda.Driver,
        ctx: cuda.Context,
        kernels: *const dk.Kernels,
        out_dim: u32,
        max_images: u32,
        max_rows: u32,
    ) !?*NativeVision {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = readFileSmall(gpa, cfg_path, 4 << 20) catch return null;
        defer gpa.free(cfg_bytes);
        const cfg = (try VisionConfig.parse(gpa, cfg_bytes, out_dim)) orelse return null;

        const idx_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors.index.json" });
        defer gpa.free(idx_path);
        const idx_bytes = readFileSmall(gpa, idx_path, 64 << 20) catch return null;
        defer gpa.free(idx_bytes);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const aa = arena.allocator();
        const idx_root = try std.json.parseFromSliceLeaky(std.json.Value, aa, idx_bytes, .{});
        if (idx_root != .object) return null;
        const wm_v = idx_root.object.get("weight_map") orelse return null;
        if (wm_v != .object) return null;

        var shard_names: std.ArrayList([]const u8) = .empty;
        var shard_map: std.StringHashMapUnmanaged(u16) = .empty;
        var want_count: usize = 0;

        var it = wm_v.object.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            if (!std.mem.startsWith(u8, k, "vision.") and
                !std.mem.startsWith(u8, k, "aligner.") and
                !std.mem.startsWith(u8, k, "image_")) continue;
            if (e.value_ptr.* != .string) continue;
            const rel = e.value_ptr.string;
            if (!shard_map.contains(rel)) {
                const sid: u16 = @intCast(shard_names.items.len);
                try shard_names.append(aa, rel);
                try shard_map.put(aa, rel, sid);
            }
            want_count += 1;
        }
        if (want_count == 0 or shard_names.items.len == 0) return null;

        const nv = try gpa.create(NativeVision);
        errdefer gpa.destroy(nv);
        const shard_paths = try gpa.alloc([:0]u8, shard_names.items.len);
        var paths_built: usize = 0;
        errdefer {
            for (shard_paths[0..paths_built]) |p| gpa.free(p);
            gpa.free(shard_paths);
        }
        for (shard_names.items, 0..) |rel, i| {
            const full = try std.fs.path.join(aa, &.{ dir, rel });
            shard_paths[i] = try gpa.dupeSentinel(u8, full, 0);
            paths_built += 1;
        }

        var tensors: std.StringHashMapUnmanaged(TensorLoc) = .empty;
        errdefer {
            var kit = tensors.keyIterator();
            while (kit.next()) |k| gpa.free(k.*);
            tensors.deinit(gpa);
        }

        for (shard_paths, 0..) |sp, sid| {
            const fd = std.c.open(sp.ptr, .{ .ACCMODE = .RDONLY });
            if (fd < 0) return error.VisionShardOpen;
            defer _ = std.c.close(fd);
            var hlen_buf: [8]u8 = undefined;
            try preadExact(fd, &hlen_buf, 0);
            const hlen: usize = @intCast(std.mem.readInt(u64, &hlen_buf, .little));
            if (hlen == 0 or hlen > (32 << 20)) return error.VisionBadHeader;
            const hdr_raw = try aa.alloc(u8, hlen);
            try preadExact(fd, hdr_raw, 8);
            const data_base: u64 = 8 + @as(u64, @intCast(hlen));
            const hdr_v = try std.json.parseFromSliceLeaky(std.json.Value, aa, hdr_raw, .{});
            if (hdr_v != .object) return error.VisionBadHeader;

            var hit = hdr_v.object.iterator();
            while (hit.next()) |entry| {
                const k = entry.key_ptr.*;
                if (!std.mem.startsWith(u8, k, "vision.") and
                    !std.mem.startsWith(u8, k, "aligner.") and
                    !std.mem.startsWith(u8, k, "image_")) continue;
                if (entry.value_ptr.* != .object) continue;
                const offs = entry.value_ptr.object.get("data_offsets") orelse continue;
                if (offs != .array or offs.array.items.len != 2) continue;
                const o0: u64 = @intCast(offs.array.items[0].integer);
                const o1: u64 = @intCast(offs.array.items[1].integer);
                if (o1 < o0) continue;
                const key_own = try gpa.dupe(u8, k);
                errdefer gpa.free(key_own);
                try tensors.put(gpa, key_own, .{
                    .shard_idx = @intCast(sid),
                    .file_off = data_base + o0,
                    .nbytes = o1 - o0,
                });
            }
        }

        nv.* = .{
            .gpa = gpa,
            .io = io,
            .driver = driver,
            .ctx = ctx,
            .kernels = kernels,
            .cfg = cfg,
            .max_images = max_images,
            .max_rows = max_rows,
            .shard_paths = shard_paths,
            .tensors = tensors,
        };
        log.info("dsv41 vision: native streaming BF16 CUDA encoder ({d} tensors across {d} shard(s), 0 MiB idle)", .{
            tensors.count(), shard_paths.len,
        });
        return nv;
    }

    pub fn deinit(self: *NativeVision) void {
        var kit = self.tensors.keyIterator();
        while (kit.next()) |k| self.gpa.free(k.*);
        self.tensors.deinit(self.gpa);
        for (self.shard_paths) |p| self.gpa.free(p);
        self.gpa.free(self.shard_paths);
        self.gpa.destroy(self);
    }

    fn tensorLoc(self: *const NativeVision, name: []const u8) !TensorLoc {
        return self.tensors.get(name) orelse error.VisionMissingTensor;
    }

    fn readTensor(self: *const NativeVision, fds: []const std.c.fd_t, name: []const u8, out: []u8) !void {
        const loc = try self.tensorLoc(name);
        if (loc.nbytes != out.len) return error.VisionTensorSize;
        try preadExact(fds[loc.shard_idx], out, loc.file_off);
    }

    fn readTensorSlice(self: *const NativeVision, fds: []const std.c.fd_t, name: []const u8, byte_off: u64, out: []u8) !void {
        const loc = try self.tensorLoc(name);
        if (byte_off + out.len > loc.nbytes) return error.VisionTensorSize;
        try preadExact(fds[loc.shard_idx], out, loc.file_off + byte_off);
    }

    /// `api.Vision.prepare` callback: decodes PNG/JPEG/WebP on CPU, streams ViT+Aligner on GPU,
    /// frees all temporary GPU/host buffers immediately, and returns packed BF16 rows in `PreparedImage.pixels`.
    pub fn prepare(ctx_ptr: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const self: *NativeVision = @ptrCast(@alignCast(ctx_ptr));
        const t0 = nowMs();

        var c = self.cfg;
        c.max_tokens = @min(@min(max_tokens, self.max_rows), self.cfg.max_tokens);
        if (c.max_tokens < 5) return error.TooFewTokens;

        // 1. CPU decode + Pillow resample + gray-127 pad + BF16 patchify (parallel across HTTP threads)
        var src = try picture.decode(self.io, self.gpa, bytes);
        defer src.deinit(self.gpa);
        const pl = planImage(@intCast(src.width), @intCast(src.height), c);
        const span_toks = spanTokens(pl.llm_h, pl.llm_w);
        if (span_toks > max_tokens) return error.TooManyRows;

        const canvas = try self.gpa.alloc(u8, @as(usize, pl.height) * pl.width * 3);
        defer self.gpa.free(canvas);
        const view = picture.resample.View.of(src.pixels, src.width, src.height);
        if (c.max_wh_ratio != null and src.width >= @as(usize, c.max_wh_ratio.?) * src.height) {
            try picture.resample.into(self.gpa, .pillow, view, pl.width, pl.height, canvas);
        } else {
            const fit = contain(@intCast(src.width), @intCast(src.height), pl.width, pl.height);
            @memset(canvas, 127);
            const resized = try self.gpa.alloc(u8, @as(usize, fit[0]) * fit[1] * 3);
            defer self.gpa.free(resized);
            try picture.resample.into(self.gpa, .pillow, view, fit[0], fit[1], resized);
            const x0: usize = if (fit[0] != pl.width) roundEven(@as(f64, @floatFromInt(pl.width - fit[0])) * 0.5) else 0;
            const y0: usize = if (fit[0] == pl.width and fit[1] != pl.height) roundEven(@as(f64, @floatFromInt(pl.height - fit[1])) * 0.5) else 0;
            for (0..fit[1]) |y| @memcpy(canvas[((y0 + y) * pl.width + x0) * 3 ..][0 .. fit[0] * 3], resized[y * fit[0] * 3 ..][0 .. fit[0] * 3]);
        }

        const n_patches: u32 = pl.vit_h * pl.vit_w;
        const pvals: u32 = c.patchValues();
        const patches_bf16 = try self.gpa.alloc(u16, @as(usize, n_patches) * pvals);
        defer self.gpa.free(patches_bf16);
        makePatchesBf16(canvas, pl.height, pl.width, c.patch, patches_bf16);

        const hd = c.headDim();
        const half_hd = hd / 2;
        const cs_host = try self.gpa.alloc([2]f32, @as(usize, n_patches) * half_hd);
        defer self.gpa.free(cs_host);
        ropeTable2D(cs_host, pl.vit_h, pl.vit_w, hd, c.theta);

        const hash = picture.identity.withGrid(picture.identity.ofBytes(0x6473_7634_3176, bytes), .{ pl.vit_h, pl.vit_w });

        // 2. Serialize GPU encode on a dedicated stream with transient scratch freed via defer (0 MiB idle)
        while (!self.lock.tryLock()) std.Thread.yield() catch {};
        defer self.lock.unlock();

        try self.ctx.makeCurrent();
        var stream = try cuda.Stream.init(self.driver, true);
        defer stream.deinit();

        var lt = try lt_mod.Library.open();
        defer lt.close();
        const lt_handle = try lt_mod.createHandle(&lt);
        defer _ = lt.api.cublasLtDestroy(lt_handle);

        const fds = try self.gpa.alloc(std.c.fd_t, self.shard_paths.len);
        defer self.gpa.free(fds);
        @memset(fds, -1);
        defer for (fds) |fd| if (fd >= 0) {
            if (@import("builtin").os.tag == .linux) {
                if (posix_fadvise_fn) |fa| _ = fa(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            _ = std.c.close(fd);
        };
        for (self.shard_paths, 0..) |sp, i| {
            fds[i] = std.c.open(sp.ptr, .{ .ACCMODE = .RDONLY });
            if (fds[i] < 0) return error.VisionShardOpen;
        }

        const D: usize = c.dim;
        const inter: usize = c.inter;
        const out_dim: usize = c.out_dim;
        const align_in: usize = c.alignIn();
        const N: usize = n_patches;
        const L: usize = @as(usize, pl.llm_h) * pl.llm_w;
        const chunk_rows: usize = 2048;
        const tile_out: usize = 1024;
        const ws_bytes: usize = 4 << 20;

        // Compute exact packed block weight layout (256-byte aligned)
        const align256 = struct {
            fn f(o: *usize, len: usize) usize {
                const at = std.mem.alignForward(usize, o.*, 256);
                o.* = at + len;
                return at;
            }
        }.f;

        var blk_bytes: usize = 0;
        const bo_norm1 = align256(&blk_bytes, D * 2);
        const bo_wqkv = align256(&blk_bytes, 3 * D * D * 2);
        const bo_bqkv = align256(&blk_bytes, 3 * D * 2);
        const bo_wo = align256(&blk_bytes, D * D * 2);
        const bo_bo = align256(&blk_bytes, D * 2);
        const bo_norm2 = align256(&blk_bytes, D * 2);
        const bo_w1 = align256(&blk_bytes, 2 * inter * D * 2);
        const bo_w2 = align256(&blk_bytes, D * inter * 2);

        const aligner_tile_bytes = tile_out * align_in * 2;
        const span_bytes: usize = @as(usize, span_toks) * out_dim * 2;
        const cs_bytes = N * half_hd * 8;
        const patches_bytes = N * @as(usize, pvals) * 2;
        const w_slot_bytes = @max(blk_bytes, aligner_tile_bytes + 4 * out_dim * 2 + 4096);
        const stage_bytes = @max(w_slot_bytes, @max(span_bytes, @max(patches_bytes, cs_bytes)));

        var host_stage_buf = try cuda.HostBuffer.alloc(self.driver, stage_bytes);
        defer {
            host_stage_buf.free();
            if (@import("builtin").os.tag == .linux) {
                if (malloc_trim_fn) |trim| _ = trim(0);
            }
        }
        const host_stage = host_stage_buf.bytes;

        // Single transient GPU buffer laid out cleanly (freed immediately on return)
        const aligner_region = std.mem.alignForward(usize, L * align_in * 2, 256) +
            std.mem.alignForward(usize, L * out_dim * 2, 256) +
            std.mem.alignForward(usize, L * out_dim * 2, 256) +
            std.mem.alignForward(usize, span_bytes, 256);
        const qkv_bytes = @max(N * 3 * D * 2, @max(patches_bytes, aligner_region));
        const cr: usize = @min(N, chunk_rows);
        const o_bytes = @max(N * D * 2, cr * inter * 2);
        const acc_bytes = @max(cr * 2 * inter, @max(cr * 3 * D, L * tile_out)) * 4;

        var gpu_total: usize = 0;
        const off_ws = align256(&gpu_total, ws_bytes);
        const off_w = align256(&gpu_total, w_slot_bytes);
        const off_x = align256(&gpu_total, N * D * 2);
        const off_xn = align256(&gpu_total, N * D * 2);
        const off_o = align256(&gpu_total, o_bytes);
        const off_qkv = align256(&gpu_total, qkv_bytes);
        const off_acc = align256(&gpu_total, acc_bytes);
        const off_cs = align256(&gpu_total, cs_bytes);

        var gpu_buf = try cuda.DeviceBuffer.alloc(self.driver, gpu_total);
        defer gpu_buf.free();

        const p_ws = gpu_buf.ptr + off_ws;
        const p_w = gpu_buf.ptr + off_w;
        const p_x = gpu_buf.ptr + off_x;
        const p_xn = gpu_buf.ptr + off_xn;
        const p_o = gpu_buf.ptr + off_o;
        const p_qkv = gpu_buf.ptr + off_qkv;
        const p_acc = gpu_buf.ptr + off_acc;
        const p_cs = gpu_buf.ptr + off_cs;

        var gcache: GemmCache = .{ .lt = &lt, .handle = lt_handle, .ws_ptr = p_ws, .ws_len = ws_bytes };
        defer gcache.deinit();

        const ops = self.kernels.others(stream);

        // Upload 2D RoPE and BF16 patches through pinned host_stage (0 retained spares)
        @memcpy(host_stage[0..cs_bytes], std.mem.sliceAsBytes(cs_host));
        try h2dAsync(self.driver, p_cs, host_stage[0..cs_bytes], stream.handle);
        try stream.synchronize();
        @memcpy(host_stage[0..patches_bytes], std.mem.sliceAsBytes(patches_bf16));
        try h2dAsync(self.driver, p_qkv, host_stage[0..patches_bytes], stream.handle);
        try stream.synchronize();

        // 2a. PatchEmbed: pin[N, pvals] @ patch_w[D, pvals]^T + patch_b -> x[N, D]
        {
            var pw_off: usize = 0;
            const o_pw = align256(&pw_off, D * @as(usize, pvals) * 2);
            const o_pb = align256(&pw_off, D * 2);
            try self.readTensor(fds, "vision.patch_embed.proj.weight", host_stage[o_pw..][0 .. D * pvals * 2]);
            try self.readTensor(fds, "vision.patch_embed.proj.bias", host_stage[o_pb..][0 .. D * 2]);
            try h2dAsync(self.driver, p_w, host_stage[0..pw_off], stream.handle);
            var r0: usize = 0;
            while (r0 < N) : (r0 += chunk_rows) {
                const rc: usize = @min(chunk_rows, N - r0);
                try gcache.runF32(stream, p_qkv + r0 * pvals * 2, p_w + o_pw, p_acc, rc, D, pvals, pvals);
                try ops.visEpi(p_acc, p_w + o_pb, 0, p_x + r0 * D * 2, @intCast(rc), @intCast(D), @intCast(D), 0, true, false, false);
            }
            try stream.synchronize();
        }

        // 2b. Stream all 32 ViT blocks one by one (24.5 MiB each)
        var kbuf: [96]u8 = undefined;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (0..c.layers) |layer_idx| {
            const k_n1 = try std.fmt.bufPrint(&kbuf, "vision.blocks.{d}.norm1.weight", .{layer_idx});
            try self.readTensor(fds, k_n1, host_stage[bo_norm1..][0 .. D * 2]);
            const k_wqkv = try std.fmt.bufPrint(&kbuf, "vision.blocks.{d}.attn.wqkv.weight", .{layer_idx});
            try self.readTensor(fds, k_wqkv, host_stage[bo_wqkv..][0 .. 3 * D * D * 2]);
            const k_bqkv = try std.fmt.bufPrint(&kbuf, "vision.blocks.{d}.attn.wqkv.bias", .{layer_idx});
            try self.readTensor(fds, k_bqkv, host_stage[bo_bqkv..][0 .. 3 * D * 2]);
            const k_wo = try std.fmt.bufPrint(&kbuf, "vision.blocks.{d}.attn.wo.weight", .{layer_idx});
            try self.readTensor(fds, k_wo, host_stage[bo_wo..][0 .. D * D * 2]);
            const k_bo = try std.fmt.bufPrint(&kbuf, "vision.blocks.{d}.attn.wo.bias", .{layer_idx});
            try self.readTensor(fds, k_bo, host_stage[bo_bo..][0 .. D * 2]);
            const k_n2 = try std.fmt.bufPrint(&kbuf, "vision.blocks.{d}.norm2.weight", .{layer_idx});
            try self.readTensor(fds, k_n2, host_stage[bo_norm2..][0 .. D * 2]);
            const k_w1 = try std.fmt.bufPrint(&kbuf, "vision.blocks.{d}.mlp.w1.weight", .{layer_idx});
            try self.readTensor(fds, k_w1, host_stage[bo_w1..][0 .. 2 * inter * D * 2]);
            const k_w2 = try std.fmt.bufPrint(&kbuf, "vision.blocks.{d}.mlp.w2.weight", .{layer_idx});
            try self.readTensor(fds, k_w2, host_stage[bo_w2..][0 .. D * inter * 2]);

            try h2dAsync(self.driver, p_w, host_stage[0..blk_bytes], stream.handle);

            // Attention
            try ops.visRmsNorm(p_x, p_w + bo_norm1, p_xn, @intCast(N), @intCast(D), c.eps);
            var r0: usize = 0;
            while (r0 < N) : (r0 += chunk_rows) {
                const rc: usize = @min(chunk_rows, N - r0);
                try gcache.runF32(stream, p_xn + r0 * D * 2, p_w + bo_wqkv, p_acc, rc, 3 * D, D, D);
                try ops.visQkv(p_acc, p_w + bo_bqkv, p_cs, p_qkv, @intCast(rc), @intCast(r0), c.heads, hd);
            }
            try ops.visAttn(p_qkv, p_o, @intCast(N), c.heads, attn_scale);
            r0 = 0;
            while (r0 < N) : (r0 += chunk_rows) {
                const rc: usize = @min(chunk_rows, N - r0);
                try gcache.runF32(stream, p_o + r0 * D * 2, p_w + bo_wo, p_acc, rc, D, D, D);
                try ops.visEpi(p_acc, p_w + bo_bo, p_x + r0 * D * 2, p_x + r0 * D * 2, @intCast(rc), @intCast(D), @intCast(D), 0, true, false, true);
            }

            // MLP (chunked over rows; reuses p_o for h[rc, inter])
            try ops.visRmsNorm(p_x, p_w + bo_norm2, p_xn, @intCast(N), @intCast(D), c.eps);
            r0 = 0;
            while (r0 < N) : (r0 += chunk_rows) {
                const rc: usize = @min(chunk_rows, N - r0);
                try gcache.runF32(stream, p_xn + r0 * D * 2, p_w + bo_w1, p_acc, rc, 2 * inter, D, D);
                try ops.visSwiglu(p_acc, p_o, @intCast(rc), @intCast(inter));
                try gcache.runF32(stream, p_o, p_w + bo_w2, p_acc, rc, D, inter, inter);
                try ops.visEpi(p_acc, 0, p_x + r0 * D * 2, p_x + r0 * D * 2, @intCast(rc), @intCast(D), @intCast(D), 0, false, false, true);
            }
            // Wait for block consumption before overwriting host_stage / p_w for the next block
            try stream.synchronize();
        }

        // 2c. Final RMSNorm + 3x3 Unshuffle into p_qkv subregion
        try self.readTensor(fds, "vision.norm.weight", host_stage[0 .. D * 2]);
        try h2dAsync(self.driver, p_w, host_stage[0 .. D * 2], stream.handle);
        try ops.visRmsNorm(p_x, p_w, p_xn, @intCast(N), @intCast(D), c.eps);

        var ar_off: usize = 0;
        const off_u = align256(&ar_off, L * align_in * 2);
        const off_t = align256(&ar_off, L * out_dim * 2);
        const off_feat = align256(&ar_off, L * out_dim * 2);
        const off_span = align256(&ar_off, span_bytes);
        const p_u = p_qkv + off_u;
        const p_t = p_qkv + off_t;
        const p_feat = p_qkv + off_feat;
        const p_span = p_qkv + off_span;

        try ops.visUnshuffle(p_xn, p_u, pl.vit_h, pl.vit_w, pl.llm_h, pl.llm_w, @intCast(D), c.ratio);
        try stream.synchronize();

        // 2d. Output-tiled Aligner W1 (18 MiB tiles) + GELU -> p_t[L, out_dim]
        {
            const b_off = std.mem.alignForward(usize, tile_out * align_in * 2, 256);
            try self.readTensor(fds, "aligner.w1.bias", host_stage[b_off..][0 .. out_dim * 2]);
            try h2dAsync(self.driver, p_w + b_off, host_stage[b_off..][0 .. out_dim * 2], stream.handle);
            try stream.synchronize();
            var col: usize = 0;
            while (col < out_dim) : (col += tile_out) {
                const tc: usize = @min(tile_out, out_dim - col);
                const tbytes = tc * align_in * 2;
                try self.readTensorSlice(fds, "aligner.w1.weight", @as(u64, col) * align_in * 2, host_stage[0..tbytes]);
                try h2dAsync(self.driver, p_w, host_stage[0..tbytes], stream.handle);
                try gcache.runF32(stream, p_u, p_w, p_acc, L, tc, align_in, align_in);
                try ops.visEpi(p_acc, p_w + b_off + col * 2, 0, p_t, @intCast(L), @intCast(tc), @intCast(out_dim), @intCast(col), true, true, false);
                try stream.synchronize();
            }
        }

        // 2e. Output-tiled Aligner W2 (10 MiB tiles) -> p_feat[L, out_dim]
        {
            const b_off = std.mem.alignForward(usize, tile_out * out_dim * 2, 256);
            try self.readTensor(fds, "aligner.w2.bias", host_stage[b_off..][0 .. out_dim * 2]);
            try h2dAsync(self.driver, p_w + b_off, host_stage[b_off..][0 .. out_dim * 2], stream.handle);
            try stream.synchronize();
            var col: usize = 0;
            while (col < out_dim) : (col += tile_out) {
                const tc: usize = @min(tile_out, out_dim - col);
                const tbytes = tc * out_dim * 2;
                try self.readTensorSlice(fds, "aligner.w2.weight", @as(u64, col) * out_dim * 2, host_stage[0..tbytes]);
                try h2dAsync(self.driver, p_w, host_stage[0..tbytes], stream.handle);
                try gcache.runF32(stream, p_t, p_w, p_acc, L, tc, out_dim, out_dim);
                try ops.visEpi(p_acc, p_w + b_off + col * 2, 0, p_feat, @intCast(L), @intCast(tc), @intCast(out_dim), @intCast(col), true, false, false);
                try stream.synchronize();
            }
        }

        // 2f. Delimiter merge -> p_span[span_toks, out_dim] BF16
        try self.readTensor(fds, "image_start", host_stage[0 .. out_dim * 2]);
        try self.readTensor(fds, "image_newline", host_stage[out_dim * 2 .. 2 * out_dim * 2]);
        try self.readTensor(fds, "image_end", host_stage[2 * out_dim * 2 .. 3 * out_dim * 2]);
        try h2dAsync(self.driver, p_w, host_stage[0 .. 3 * out_dim * 2], stream.handle);
        try ops.visSpan(p_feat, p_w, p_span, pl.llm_h, pl.llm_w, @intCast(out_dim));
        try d2hAsync(self.driver, host_stage[0..span_bytes], p_span, stream.handle);
        try stream.synchronize();

        const pixels = try a.alloc(f32, span_bytes / 4);
        errdefer a.free(pixels);
        @memcpy(std.mem.sliceAsBytes(pixels), host_stage[0..span_bytes]);

        const dt_ms = nowMs() - t0;
        log.info("dsv41 vision (native): {d} B -> {d}x{d} tokens ({d} rows, {d} patches) in {d} ms ({d} MiB transient freed)", .{
            bytes.len, pl.llm_h, pl.llm_w, span_toks, n_patches, dt_ms, gpu_total >> 20,
        });

        return .{
            .pixels = pixels,
            .gh = span_toks,
            .gw = @intCast(out_dim),
            .tokens = span_toks,
            .hash = hash,
        };
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.TooManyRows => "image exceeds maximum visual token budget",
            error.TooFewTokens => "request has too few tokens left for the image",
            error.VisionMissingTensor, error.VisionShardOpen, error.VisionReadFailed => "native vision encoder could not read vision.safetensors",
            else => null,
        };
    }
};
