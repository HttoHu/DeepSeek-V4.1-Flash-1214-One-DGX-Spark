//! Post-image prefix cache identity and safe snapshot/resume rules for DeepSeek-V4.1.
//!
//! Decouples:
//!   - Forward/compute IDs (`eff_ids`): image positions hold `VBASE + row_off + k` (`VBASE = 1 << 24`)
//!     for CUDA vision scatter (`vision_cuda.zig`), Engram dead-ID masking (`engram_host.zig`), and
//!     MoE `bias_vl` split/merge (`image_opts.zig`).
//!   - Prefix-cache/session-history IDs (`cache_ids`): image positions hold deterministic 31-bit
//!     positive integers in `[CACHE_IMG_BASE, maxInt(i32)]` derived from `(img.hash, gh, gw, tokens, row)`.
//!     They are strictly disjoint from vocab IDs (`0 .. 129,279`) and forward virtual IDs (`[1<<24, 1<<25)`),
//!     and satisfy `sessions_gpu.reserveAt` (`<= maxInt(i32)`).
//!
//! Safety rule for snapshots and resumes (`maxSafeSnapshotSpans` / `isSafeResumeSpans`):
//!   A cut point `s` is safe iff for every image `[at, end)` (`end = at + tokens`):
//!     - `s <= at` (strictly before the image), OR
//!     - `s >= end + keep` (the image lies completely outside the trailing CED replay window `keep`
//!       and Engram lookback window `max_ngram - 1`, so resuming at `s` only replays pure text).

const std = @import("std");
const Allocator = std.mem.Allocator;
const lanes = @import("lanes");
const image_opts = @import("image_opts.zig");
const ced = @import("ced.zig");

/// Base of deterministic vision cache token IDs inside the signed 31-bit `i32` session token space.
/// Disjoint from DeepSeek-V4.1 vocab (`< 1 << 18`) and forward virtual IDs (`[VBASE, 2*VBASE)`).
pub const CACHE_IMG_BASE: u32 = 1 << 25; // 0x0200_0000
pub const CACHE_IMG_SPAN: u64 = (@as(u64, std.math.maxInt(i32)) - CACHE_IMG_BASE) + 1;

comptime {
    std.debug.assert(CACHE_IMG_BASE > image_opts.VBASE);
    std.debug.assert(CACHE_IMG_BASE + @as(u64, CACHE_IMG_SPAN) - 1 == std.math.maxInt(i32));
}

pub const Span = struct {
    at: u32,
    tokens: u32,
};

/// 64-bit content identity for one image: prefers `im.hash` (set from encoded bytes + grid by the
/// vision encoder); falls back to hashing geometry + pixel payload when `im.hash == 0`.
pub fn imgIdentity(im: lanes.stream.Image) u64 {
    if (im.hash != 0) return im.hash;
    var h = std.hash.Wyhash.init(0x5649_5349_4f4e_4944); // "VISIONID"
    const meta = [3]u32{ im.gh, im.gw, im.tokens };
    h.update(std.mem.asBytes(&meta));
    h.update(std.mem.sliceAsBytes(im.pixels));
    const v = h.final();
    return if (v == 0) 1 else v;
}

/// Deterministic 31-bit positive cache token ID for row `row` (`0 .. tokens - 1`) of an image.
pub fn tokenForRow(identity: u64, gh: u32, gw: u32, tokens: u32, row: u32) u32 {
    const payload = [3]u64{
        identity,
        (@as(u64, gh) << 32) | gw,
        (@as(u64, tokens) << 32) | row,
    };
    const mixed = std.hash.Wyhash.hash(0x5649_5349_4f4e_4b56, std.mem.asBytes(&payload)); // "VISIONKV"
    return CACHE_IMG_BASE + @as(u32, @intCast(mixed % CACHE_IMG_SPAN));
}

/// Builds the session/prefix-cache ID sequence for `ids` with `images`: text positions keep their
/// vocab token IDs; image positions carry deterministic content-hashed cache IDs in `[CACHE_IMG_BASE, maxInt(i32)]`.
pub fn buildCacheIds(a: Allocator, ids: []const u32, images: []const lanes.stream.Image) ![]u32 {
    const out = try a.dupe(u32, ids);
    errdefer a.free(out);
    for (images) |im| {
        if (@as(u64, im.at) + im.tokens > out.len) return error.BadImageSpan;
        const id64 = imgIdentity(im);
        for (0..im.tokens) |k| {
            out[im.at + k] = tokenForRow(id64, im.gh, im.gw, im.tokens, @intCast(k));
        }
    }
    return out;
}

/// Builds the forward/compute ID sequence for a prompt resumed at `start_pos`:
/// - Images completely covered by the resumed prefix (`im.at + im.tokens <= start_pos`) are skipped
///   (their KV state is already in cache, so no `VBASE` ID or GPU vision row is needed).
/// - Images at or after `start_pos` (`im.at >= start_pos`) get sequential `VBASE + row_off + k`,
///   matching `vision_cuda.Rows.fromImagesFrom(..., start_pos)`.
/// - Returns `error.ImageSplitByResume` if `start_pos` falls strictly inside any image span.
pub fn buildVidIdsFrom(a: Allocator, ids: []const u32, images: []const lanes.stream.Image, start_pos: u64) ![]u32 {
    const out = try a.dupe(u32, ids);
    errdefer a.free(out);
    var row_off: u32 = 0;
    for (images) |im| {
        const at: u64 = im.at;
        const end: u64 = at + im.tokens;
        if (end > out.len) return error.BadImageSpan;
        if (end <= start_pos) continue;
        if (at < start_pos) return error.ImageSplitByResume;
        for (0..im.tokens) |k| {
            out[im.at + k] = image_opts.VBASE + row_off + @as(u32, @intCast(k));
        }
        row_off += im.tokens;
    }
    return out;
}

/// Extracts compact `(at, tokens)` spans for `images`.
pub fn spansOf(a: Allocator, images: []const lanes.stream.Image) ![]Span {
    const out = try a.alloc(Span, images.len);
    for (images, out) |im, *sp| sp.* = .{ .at = im.at, .tokens = im.tokens };
    return out;
}

/// True iff position `pos` neither cuts inside any image span nor leaves an image inside the
/// trailing `keep`-row CED replay window `(im.at, im.at + im.tokens + keep)`.
pub fn isSafeResumeSpans(pos: u64, spans: []const Span, keep: u64) bool {
    for (spans) |sp| {
        const at: u64 = sp.at;
        const end: u64 = at + sp.tokens;
        if (pos > at and pos < end + keep) return false;
    }
    return true;
}

/// Convenience wrapper over `lanes.stream.Image` slice.
pub fn isSafeResume(pos: u64, images: []const lanes.stream.Image, keep: u64) bool {
    for (images) |im| {
        const at: u64 = im.at;
        const end: u64 = at + im.tokens;
        if (pos > at and pos < end + keep) return false;
    }
    return true;
}

/// Largest `grid`-aligned snapshot position `< n` that satisfies `isSafeResumeSpans(..., keep)`.
///
/// - When all images end at least `keep` tokens before `snapshotPoint(n)`, returns `snapshotPoint(n)`
///   (enabling full post-image prefix caching!).
/// - When an image sits inside the trailing `keep` window (e.g., Turn 1 right after an image),
///   lowers to `<= im.at` (aligned down to `grid`), cascading across adjacent images until safe.
pub fn maxSafeSnapshotSpans(n: u64, spans: []const Span, keep: u64, grid: u64) u64 {
    var s: u64 = if (n > 0) (n - 1) / grid * grid else 0;
    while (true) {
        var lowered = false;
        for (spans) |sp| {
            const at: u64 = sp.at;
            const end: u64 = at + sp.tokens;
            if (s > at and s < end + keep) {
                const next_s = (at / grid) * grid;
                if (next_s < s) {
                    s = next_s;
                    lowered = true;
                }
            }
        }
        if (!lowered) break;
    }
    return s;
}

/// Safe prompt snapshot target given prompt length `n`, resumed position `start_pos`, and image spans.
pub fn savePointSpans(n: u64, start_pos: u64, spans: []const Span) ?u64 {
    const safe = maxSafeSnapshotSpans(n, spans, ced.keep, ced.grid);
    return if (safe > start_pos and safe >= ced.session_min) safe else null;
}

// --- Host unit tests ---

test "vision cache IDs: deterministic, in valid i32 range, disjoint from vocab and VBASE, image-sensitive" {
    const t = std.testing;
    const gpa = t.allocator;
    const base_prompt = [_]u32{ 10, 20, 30, 129264, 129264, 129264, 129264, 40, 50 };
    const img_a = [_]lanes.stream.Image{.{ .pixels = &.{}, .gh = 4, .gw = 5120, .at = 3, .tokens = 4, .hash = 0x1122_3344_5566_7788 }};
    const img_b = [_]lanes.stream.Image{.{ .pixels = &.{}, .gh = 4, .gw = 5120, .at = 3, .tokens = 4, .hash = 0x99aa_bbcc_ddee_ff00 }};

    const ca1 = try buildCacheIds(gpa, &base_prompt, &img_a);
    defer gpa.free(ca1);
    const ca2 = try buildCacheIds(gpa, &base_prompt, &img_a);
    defer gpa.free(ca2);
    const cb = try buildCacheIds(gpa, &base_prompt, &img_b);
    defer gpa.free(cb);

    try t.expectEqualSlices(u32, ca1, ca2);
    // Text tokens before and after are preserved verbatim.
    try t.expectEqualSlices(u32, base_prompt[0..3], ca1[0..3]);
    try t.expectEqualSlices(u32, base_prompt[7..], ca1[7..]);
    try t.expectEqualSlices(u32, ca1[0..3], cb[0..3]);
    try t.expectEqualSlices(u32, ca1[7..], cb[7..]);
    // Image tokens sit strictly in [CACHE_IMG_BASE, maxInt(i32)], distinct across rows and across images.
    for (3..7) |i| {
        try t.expect(ca1[i] >= CACHE_IMG_BASE and ca1[i] <= std.math.maxInt(i32));
        try t.expect(cb[i] >= CACHE_IMG_BASE and cb[i] <= std.math.maxInt(i32));
        try t.expect(ca1[i] != cb[i]);
        if (i > 3) try t.expect(ca1[i] != ca1[i - 1]);
    }
}

test "vision cache safe snapshot and resume rules: single, multi, and adjacent images" {
    const t = std.testing;
    const keep: u64 = ced.keep; // 127
    const grid: u64 = ced.grid; // 16

    // Turn 1: 352,000 text + 272 image + 50 user tokens -> image inside trailing keep window -> save at 352,000
    const sp1 = [_]Span{.{ .at = 352_000, .tokens = 272 }};
    try t.expectEqual(@as(u64, 352_000), maxSafeSnapshotSpans(352_322, &sp1, keep, grid));
    try t.expectEqual(@as(?u64, 352_000), savePointSpans(352_322, 0, &sp1));
    try t.expect(isSafeResumeSpans(352_000, &sp1, keep));
    try t.expect(!isSafeResumeSpans(352_016, &sp1, keep)); // mid-image
    try t.expect(!isSafeResumeSpans(352_272, &sp1, keep)); // image end, still inside keep
    try t.expect(!isSafeResumeSpans(352_384, &sp1, keep)); // 352272 + 112 < 352272 + 127
    try t.expect(isSafeResumeSpans(352_400, &sp1, keep)); // 352272 + 128 >= 352272 + 127

    // Turn 2: continued past last_img_end + ced.keep (352,272 + 127 = 352,399) -> full end-of-prompt save!
    try t.expectEqual(@as(u64, 352_496), maxSafeSnapshotSpans(352_500, &sp1, keep, grid));
    try t.expectEqual(@as(?u64, 352_496), savePointSpans(352_500, 352_000, &sp1));

    // Two images far apart: Image 1 at [1000, 1272), Image 2 at [6272, 6544), Turn 2 ends at 6584.
    // Image 2 is inside trailing keep, so safe snapshot falls back to 6272 (preserving Image 1 + 5000 tokens!).
    const sp_far = [_]Span{ .{ .at = 1000, .tokens = 272 }, .{ .at = 6272, .tokens = 272 } };
    try t.expectEqual(@as(u64, 6272), maxSafeSnapshotSpans(6584, &sp_far, keep, grid));

    // Two adjacent images: Image 1 at [1008, 1280), Image 2 at [1296, 1568), ends at 1600.
    // Lowering for Image 2 hits 1296, which is inside Image 1's keep window (1280 + 127 = 1407) -> cascades to 1008!
    const sp_adj = [_]Span{ .{ .at = 1008, .tokens = 272 }, .{ .at = 1296, .tokens = 272 } };
    try t.expectEqual(@as(u64, 1008), maxSafeSnapshotSpans(1600, &sp_adj, keep, grid));
    // Once extended past Image 2 + keep (1568 + 127 = 1695), full end-of-prompt snapshot is allowed!
    try t.expectEqual(@as(u64, 1712), maxSafeSnapshotSpans(1720, &sp_adj, keep, grid));
}

test "buildVidIdsFrom skips already-cached images and rejects mid-image resumes" {
    const t = std.testing;
    const gpa = t.allocator;
    var ids: [40]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(100 + i);
    const imgs = [_]lanes.stream.Image{
        .{ .pixels = &.{}, .gh = 2, .gw = 4, .at = 4, .tokens = 3, .hash = 1 },
        .{ .pixels = &.{}, .gh = 2, .gw = 4, .at = 20, .tokens = 2, .hash = 2 },
    };

    // Start at 0: both images get sequential VBASE offsets 0..2 and 3..4.
    const v0 = try buildVidIdsFrom(gpa, &ids, &imgs, 0);
    defer gpa.free(v0);
    try t.expectEqual(image_opts.VBASE + 0, v0[4]);
    try t.expectEqual(image_opts.VBASE + 2, v0[6]);
    try t.expectEqual(image_opts.VBASE + 3, v0[20]);
    try t.expectEqual(image_opts.VBASE + 4, v0[21]);

    // Resumed at 16 (past image 0, before image 1): image 0 untouched, image 1 starts at VBASE + 0!
    const v16 = try buildVidIdsFrom(gpa, &ids, &imgs, 16);
    defer gpa.free(v16);
    try t.expectEqual(ids[4], v16[4]);
    try t.expectEqual(image_opts.VBASE + 0, v16[20]);
    try t.expectEqual(image_opts.VBASE + 1, v16[21]);

    // Resumed at 32 (past both images): zero VBASE IDs!
    const v32 = try buildVidIdsFrom(gpa, &ids, &imgs, 32);
    defer gpa.free(v32);
    try t.expect(!image_opts.hasImage(v32));

    // Mid-image resume rejected!
    try t.expectError(error.ImageSplitByResume, buildVidIdsFrom(gpa, &ids, &imgs, 5));
}

test "vision cache end-to-end with real sessions.Store (RAM + NVMe spill/restore, swap isolation, system prompt change)" {
    const t = std.testing;
    const gpa = t.allocator;
    const kv = @import("kv");
    const sessions = kv.sessions;
    const pool_mod = sessions.pool;
    const disk_mod = sessions.disk;
    const store_mod = sessions.store;

    const DummyBounded = struct {
        gpa: Allocator,
        tag_val: u8,
        fn make(a: Allocator, tag_val: u8) !store_mod.Bounded {
            const p = try a.create(@This());
            p.* = .{ .gpa = a, .tag_val = tag_val };
            return .{ .ptr = p, .vtable = &vt, .logical_bytes = 256 };
        }
        const vt: store_mod.Bounded.VTable = .{ .nbytes = nbytes, .blobs = blobs, .release = release };
        fn nbytes(_: *anyopaque) u64 {
            return 256;
        }
        fn blobs(ptr: *anyopaque, a: Allocator) anyerror![]disk_mod.Blob {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const out = try a.alloc(disk_mod.Blob, 1);
            const data = try a.alloc(u8, 256);
            @memset(data, self.tag_val);
            out[0] = .{ .name = try a.dupe(u8, "state"), .bytes = data };
            return out;
        }
        fn release(ptr: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.gpa.destroy(self);
        }
    };

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(root);

    const page: u32 = 64;
    const fams = [_]pool_mod.Family{.{ .name = "comp.2", .ratio = 2, .row_bytes = 64 }};
    var pool = try pool_mod.Pool.init(gpa, .{ .families = &fams, .page = page }, 64 * page, 1, 0);
    defer pool.deinit();
    var host = try sessions.pagestore.HostPool.init(gpa, &pool);
    defer host.deinit();
    const disk = try disk_mod.Disk.open(gpa, t.io, .{ .root = root, .compat = @splat(9), .rank = 0, .world = 1, .chunk = 64 << 10, .staging = 4, .lanes = 2, .min_tokens = 64, .uring = false });
    defer disk.close();
    var store = try store_mod.Store.init(gpa, t.io, &pool, host.store(), disk, .{ .ram_bytes = 4 << 20 });
    defer store.deinit();

    // Build a 1024-token prompt: [0..256) pure text, [256..320) Image A (64 tokens), [320..1024) post-image text.
    var raw_t1: [350]u32 = undefined;
    var raw_t2: [640]u32 = undefined;
    var raw_t3: [900]u32 = undefined;
    for (0..raw_t3.len) |i| {
        const tok: u32 = if (i >= 256 and i < 320) 129264 else @intCast((i * 7 + 13) % 10000);
        raw_t3[i] = tok;
        if (i < raw_t2.len) raw_t2[i] = tok;
        if (i < raw_t1.len) raw_t1[i] = tok;
    }
    const img_a = [_]lanes.stream.Image{.{ .pixels = &.{}, .gh = 8, .gw = 8, .at = 256, .tokens = 64, .hash = 0xaaaa_1111_2222_3333 }};
    const img_b = [_]lanes.stream.Image{.{ .pixels = &.{}, .gh = 8, .gw = 8, .at = 256, .tokens = 64, .hash = 0xbbbb_4444_5555_6666 }};

    const c_t1 = try buildCacheIds(gpa, &raw_t1, &img_a);
    defer gpa.free(c_t1);
    const c_t2 = try buildCacheIds(gpa, &raw_t2, &img_a);
    defer gpa.free(c_t2);
    const c_t3 = try buildCacheIds(gpa, &raw_t3, &img_a);
    defer gpa.free(c_t3);
    const c_swap = try buildCacheIds(gpa, &raw_t3, &img_b);
    defer gpa.free(c_swap);

    const toI32 = struct {
        fn f(a: Allocator, u: []const u32) ![]i32 {
            const out = try a.alloc(i32, u.len);
            for (u, out) |x, *y| y.* = @intCast(x);
            return out;
        }
    }.f;

    // Turn 1: image at [256..320), len=350 -> end+keep = 320+127 = 447 > 336 -> safe save at 256 (pre-image)!
    const sp_a = try spansOf(gpa, &img_a);
    defer gpa.free(sp_a);
    const s1 = savePointSpans(raw_t1.len, 0, sp_a).?;
    try t.expectEqual(@as(u64, 256), s1);
    const slot = try pool.newSlot(4096);
    try slot.ensure(s1);
    const i_t1 = try toI32(gpa, c_t1[0..s1]);
    defer gpa.free(i_t1);
    _ = try store.save(slot, try DummyBounded.make(gpa, 1), i_t1, ced.tag, 1);
    _ = try slot.truncate(0);

    // Turn 2: len=640 -> resumes at 256, saves FULL post-image snapshot at 624!
    const i_t2_full = try toI32(gpa, c_t2);
    defer gpa.free(i_t2_full);
    const h2 = (try store.find(ced.tag, i_t2_full)).?;
    try t.expectEqual(@as(u64, 256), h2.pos);
    const s2 = savePointSpans(raw_t2.len, h2.pos, sp_a).?;
    try t.expectEqual(@as(u64, 624), s2);
    try slot.ensure(s2);
    const id2 = (try store.save(slot, try DummyBounded.make(gpa, 2), i_t2_full[0..s2], ced.tag, 1)).?;
    _ = try slot.truncate(0);

    // Turn 3 (RAM hit): len=900 with same Image A -> hits full post-image snapshot at 624!
    const i_t3 = try toI32(gpa, c_t3);
    defer gpa.free(i_t3);
    const h3_ram = (try store.find(ced.tag, i_t3)).?;
    try t.expectEqual(@as(u64, 624), h3_ram.pos);
    try t.expect(h3_ram.ram);
    try t.expect(isSafeResume(h3_ram.pos, &img_a, ced.keep));

    // Image swap with identical text prefix -> NEVER hits 624, cleanly falls back to pre-image 256!
    const i_swap = try toI32(gpa, c_swap);
    defer gpa.free(i_swap);
    const h_swap = (try store.find(ced.tag, i_swap)).?;
    try t.expectEqual(@as(u64, 256), h_swap.pos);

    // System prompt change at token 0 -> full cache miss!
    const i_sys = try gpa.dupe(i32, i_t3);
    defer gpa.free(i_sys);
    i_sys[0] += 1;
    try t.expectEqual(@as(?store_mod.Hit, null), try store.find(ced.tag, i_sys));

    // Spill Turn 2 entry to NVMe, verify find hits NVMe at 624 AND historyOf succeeds with cache_ids (no NotTheEntry)!
    if (try store.beginPark(id2)) |j| _ = try store.settle(j);
    const h3_nvme = (try store.find(ced.tag, i_t3)).?;
    try t.expectEqual(@as(u64, 624), h3_nvme.pos);
    try t.expect(!h3_nvme.ram);
    const rj = try store.beginRestore(h3_nvme.id, slot);
    var restored = (try store.settle(rj)).?;
    restored.deinit(gpa);
    const hist_out = try gpa.alloc(i32, 624);
    defer gpa.free(hist_out);
    try store.historyOf(h3_nvme.id, i_t3[0..624], hist_out);
    try t.expectEqualSlices(i32, i_t3[0..624], hist_out);
    // Swapped image IDs MUST be rejected by NVMe historyOf with error.NotTheEntry!
    try t.expectError(error.NotTheEntry, store.historyOf(h3_nvme.id, i_swap[0..624], hist_out));
    _ = try slot.truncate(0);
}
