//! Zero-fork /proc/meminfo 5-state hysteresis unified-memory pressure guard (2x GB10 calibrated).
const std = @import("std");
const errors = @import("errors.zig");
const Cx = errors.Cx;

pub const State = enum(u8) {
    normal = 0,
    warn = 1,
    protect = 2,
    drain = 3,
    critical = 4,

    pub fn rejectsNew(self: State) bool {
        return self == .drain or self == .critical;
    }
};

pub const Thresholds = struct {
    warn_enter_mib: u64 = 3584, // 3.5 GiB
    warn_exit_mib: u64 = 4096, // 4.0 GiB
    protect_enter_mib: u64 = 3072, // 3.0 GiB
    protect_exit_mib: u64 = 3482, // 3.4 GiB
    drain_enter_mib: u64 = 2458, // 2.4 GiB
    drain_exit_mib: u64 = 2867, // 2.8 GiB
    critical_enter_mib: u64 = 2048, // 2.0 GiB
    critical_exit_mib: u64 = 2458, // 2.4 GiB
};

/// Pure state transition with asymmetric enter/exit hysteresis bands.
pub fn transition(cur: State, avail_mib: u64, th: Thresholds) State {
    // Immediate escalation to the worst breached level.
    if (avail_mib < th.critical_enter_mib) return .critical;
    if (avail_mib < th.drain_enter_mib) return if (@intFromEnum(cur) > @intFromEnum(State.drain)) cur else .drain;
    if (avail_mib < th.protect_enter_mib) return if (@intFromEnum(cur) > @intFromEnum(State.protect)) cur else .protect;
    if (avail_mib < th.warn_enter_mib) return if (@intFromEnum(cur) > @intFromEnum(State.warn)) cur else .warn;

    // Stepwise / full recovery once above exit hysteresis bands.
    return switch (cur) {
        .normal => .normal,
        .warn => if (avail_mib >= th.warn_exit_mib) .normal else .warn,
        .protect => if (avail_mib >= th.warn_exit_mib) .normal else if (avail_mib >= th.protect_exit_mib) .warn else .protect,
        .drain => if (avail_mib >= th.warn_exit_mib) .normal else if (avail_mib >= th.protect_exit_mib) .warn else if (avail_mib >= th.drain_exit_mib) .protect else .drain,
        .critical => if (avail_mib >= th.warn_exit_mib) .normal else if (avail_mib >= th.protect_exit_mib) .warn else if (avail_mib >= th.drain_exit_mib) .protect else if (avail_mib >= th.critical_exit_mib) .drain else .critical,
    };
}

/// Parses `MemAvailable:` from Linux /proc/meminfo text into MiB.
pub fn parseMemAvailableMib(text: []const u8) ?u64 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var it = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t\r");
        const num = std.fmt.parseInt(u64, it.next() orelse return null, 10) catch return null;
        return num / 1024;
    }
    return null;
}

var current_state: std.atomic.Value(u8) = std.atomic.Value(u8).init(@intFromEnum(State.normal));
var cached_thresholds: Thresholds = .{};
var cached_enabled: bool = true;
var config_state: std.atomic.Value(u8) = std.atomic.Value(u8).init(0); // 0=uninit, 1=initing, 2=ready

fn ensureConfig() void {
    if (config_state.load(.acquire) == 2) return;
    if (config_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        initConfig();
        config_state.store(2, .release);
        return;
    }
    while (config_state.load(.acquire) != 2) std.atomic.spinLoopHint();
}

/// Validates and constructs thresholds from optional MiB overrides (critical < drain < protect < warn).
/// Returns null if any ordering constraint is violated.
pub fn resolveThresholds(warn: ?u64, protect: ?u64, drain: ?u64, critical: ?u64, hysteresis: ?u64) ?Thresholds {
    const def: Thresholds = .{};
    const w = warn orelse def.warn_enter_mib;
    const p = protect orelse def.protect_enter_mib;
    const d = drain orelse def.drain_enter_mib;
    const c = critical orelse def.critical_enter_mib;
    if (!(c < d and d < p and p < w)) return null;
    if (hysteresis) |h| {
        return .{
            .warn_enter_mib = w,
            .warn_exit_mib = w +| h,
            .protect_enter_mib = p,
            .protect_exit_mib = p +| h,
            .drain_enter_mib = d,
            .drain_exit_mib = d +| h,
            .critical_enter_mib = c,
            .critical_exit_mib = c +| h,
        };
    }
    const wh = def.warn_exit_mib - def.warn_enter_mib;
    const ph = def.protect_exit_mib - def.protect_enter_mib;
    const dh = def.drain_exit_mib - def.drain_enter_mib;
    const ch = def.critical_exit_mib - def.critical_enter_mib;
    return .{
        .warn_enter_mib = w,
        .warn_exit_mib = w +| wh,
        .protect_enter_mib = p,
        .protect_exit_mib = p +| ph,
        .drain_enter_mib = d,
        .drain_exit_mib = d +| dh,
        .critical_enter_mib = c,
        .critical_exit_mib = c +| ch,
    };
}

fn initConfig() void {
    const env = @import("sys").environment;
    if (env.rawText("TF_DSV41_MEMORY_GUARD")) |v| {
        const t = std.mem.trim(u8, v, " \t\r\n");
        if (std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) {
            cached_enabled = false;
            std.log.info("memory pressure guard: disabled (TF_DSV41_MEMORY_GUARD={s})", .{t});
            return;
        }
    }
    const names = .{
        "TF_DSV41_MEMORY_GUARD_WARN_MIB",
        "TF_DSV41_MEMORY_GUARD_PROTECT_MIB",
        "TF_DSV41_MEMORY_GUARD_DRAIN_MIB",
        "TF_DSV41_MEMORY_GUARD_CRITICAL_MIB",
        "TF_DSV41_MEMORY_GUARD_HYSTERESIS_MIB",
    };
    var any_set = false;
    var bad_parse = false;
    var vals: [5]?u64 = .{ null, null, null, null, null };
    inline for (names, 0..) |nm, i| {
        if (env.rawText(nm)) |raw| {
            const trimmed = std.mem.trim(u8, raw, " \t\r\n");
            if (trimmed.len > 0) {
                any_set = true;
                vals[i] = std.fmt.parseInt(u64, trimmed, 10) catch blk: {
                    bad_parse = true;
                    break :blk null;
                };
            }
        }
    }
    if (any_set) {
        if (!bad_parse) {
            if (resolveThresholds(vals[0], vals[1], vals[2], vals[3], vals[4])) |th| {
                cached_thresholds = th;
            } else {
                std.log.warn("memory pressure guard: invalid threshold ordering (need critical < drain < protect < warn); keeping defaults", .{});
            }
        } else {
            std.log.warn("memory pressure guard: invalid TF_DSV41_MEMORY_GUARD_*_MIB override; keeping defaults", .{});
        }
    }
    const th = cached_thresholds;
    std.log.info("memory pressure guard: enabled (warn={d} protect={d} drain={d} critical={d} MiB)", .{
        th.warn_enter_mib, th.protect_enter_mib, th.drain_enter_mib, th.critical_enter_mib,
    });
}

pub fn readMemAvailableMib(io: std.Io) ?u64 {
    const file = std.Io.Dir.cwd().openFile(io, "/proc/meminfo", .{}) catch return null;
    defer file.close(io);
    var buf: [2048]u8 = undefined;
    var r = file.reader(io, &buf);
    const slice = r.interface.peekGreedy(buf.len) catch |e| switch (e) {
        error.EndOfStream => r.interface.buffered(),
        else => return null,
    };
    return parseMemAvailableMib(slice);
}

/// Admission gate called before video expansion and prefill.
/// Controlled by TF_DSV41_MEMORY_GUARD (default 1 = enabled) and optional
/// TF_DSV41_MEMORY_GUARD_{WARN,PROTECT,DRAIN,CRITICAL,HYSTERESIS}_MIB overrides.
pub fn admit(io: std.Io, cx: *Cx) errors.Refused!void {
    ensureConfig();
    if (!cached_enabled) return;
    const avail_mib = readMemAvailableMib(io) orelse return;
    const prev: State = @enumFromInt(current_state.load(.acquire));
    const next = transition(prev, avail_mib, cached_thresholds);
    if (next != prev) {
        current_state.store(@intFromEnum(next), .release);
        std.log.warn("memory pressure guard: {s} -> {s} ({d} MiB available)", .{ @tagName(prev), @tagName(next), avail_mib });
    }
    if (next.rejectsNew()) {
        return cx.wait("memory_pressure", "server under unified-memory pressure ({s}: {d} MiB available); retry shortly", .{ @tagName(next), avail_mib });
    }
}

test "pressure: parseMemAvailableMib" {
    const sample =
        "MemTotal:       129156280 kB\n" ++
        "MemFree:          1420000 kB\n" ++
        "MemAvailable:     4915200 kB\n";
    try std.testing.expectEqual(@as(?u64, 4800), parseMemAvailableMib(sample));
    try std.testing.expectEqual(@as(?u64, null), parseMemAvailableMib("MemTotal: 100 kB\n"));
}

test "pressure: 5-state hysteresis escalation and recovery" {
    const th: Thresholds = .{};
    var st: State = .normal;
    st = transition(st, 5000, th);
    try std.testing.expectEqual(State.normal, st);
    st = transition(st, 3500, th);
    try std.testing.expectEqual(State.warn, st);
    // Inside warn hysteresis band (3584..4095) stays warn
    st = transition(st, 3800, th);
    try std.testing.expectEqual(State.warn, st);
    st = transition(st, 2900, th);
    try std.testing.expectEqual(State.protect, st);
    st = transition(st, 2400, th);
    try std.testing.expectEqual(State.drain, st);
    try std.testing.expect(st.rejectsNew());
    // Inside drain hysteresis band (2458..2866) stays drain
    st = transition(st, 2600, th);
    try std.testing.expectEqual(State.drain, st);
    st = transition(st, 1900, th);
    try std.testing.expectEqual(State.critical, st);
    try std.testing.expect(st.rejectsNew());
    // Recover step-by-step
    st = transition(st, 2500, th);
    try std.testing.expectEqual(State.drain, st);
    st = transition(st, 2900, th);
    try std.testing.expectEqual(State.protect, st);
    try std.testing.expect(!st.rejectsNew());
    st = transition(st, 3500, th);
    try std.testing.expectEqual(State.warn, st);
    st = transition(st, 4200, th);
    try std.testing.expectEqual(State.normal, st);
}

test "pressure: resolveThresholds validates ordering and hysteresis" {
    const custom = resolveThresholds(4096, 3072, 2048, 1536, 512).?;
    try std.testing.expectEqual(@as(u64, 4096), custom.warn_enter_mib);
    try std.testing.expectEqual(@as(u64, 4608), custom.warn_exit_mib);
    try std.testing.expectEqual(@as(u64, 1536), custom.critical_enter_mib);
    try std.testing.expectEqual(@as(u64, 2048), custom.critical_exit_mib);
    // Out-of-order or equal rejected
    try std.testing.expectEqual(@as(?Thresholds, null), resolveThresholds(3000, 3000, 2000, 1000, null));
    try std.testing.expectEqual(@as(?Thresholds, null), resolveThresholds(2000, 3000, 2500, 1000, null));
    try std.testing.expectEqual(@as(?Thresholds, null), resolveThresholds(4000, 3000, 2000, 2500, null));
}
