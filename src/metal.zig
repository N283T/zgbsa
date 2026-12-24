// Adapted from zfold/src/metal.zig (N283T/zfold, MIT License).
//! Self-contained Apple Metal compute layer via Objective-C runtime (`dlopen` +
//! `objc_msgSend`). Requires no Xcode SDK, no `metal` CLI tool, and no extra
//! link flags beyond libSystem: MSL shaders are compiled from source at runtime
//! via `newLibraryWithSource:options:error:`.
//!
//! On non-Apple-Silicon targets (`comptime !enabled`), all entry points return
//! `error.MetalUnavailable` so Linux and x86_64 builds fall back cleanly to CPU.

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

pub const Error = error{
    MetalUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

pub const Diag = struct {
    buf: [2048]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn set(self: *Diag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..];
        self.len = s.len;
    }
};

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
};

pub const Id = *anyopaque;
pub const Sel = *anyopaque;

const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0);

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true }) orelse return null;
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    return .{
        .msg_send = std.c.dlsym(objc, "objc_msgSend") orelse return null,
        .sel_register = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null)),
        .get_class = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_getClass") orelse return null)),
        .pool_push = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPush") orelse return null)),
        .pool_pop = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPop") orelse return null)),
        .create_device = @ptrCast(@alignCast(std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice") orelse return null)),
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(rt().msg_send));
}

fn sel(comptime name: [:0]const u8) Sel {
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = rt().sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}

fn class(comptime name: [:0]const u8) ?Id {
    return rt().get_class(name.ptr);
}

fn release(obj: Id) void {
    if (comptime !enabled) return;
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}

fn nsText(s: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const obj = s orelse return "";
    const p = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(obj, sel("UTF8String")) orelse return "";
    return std.mem.span(p);
}

fn nsString(text: [*:0]const u8) ?Id {
    if (comptime !enabled) return null;
    const cls = class("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(cls, sel("stringWithUTF8String:"), text);
}

fn errorText(err: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const e = err orelse return "no error object";
    return nsText(send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription")));
}

pub const AutoreleasePool = struct {
    token: ?*anyopaque,

    pub fn push() AutoreleasePool {
        if (comptime !enabled) return .{ .token = null };
        if (runtime_once.load(.acquire) != 2) return .{ .token = null };
        return .{ .token = rt().pool_push() };
    }

    pub fn pop(self: AutoreleasePool) void {
        if (comptime !enabled) return;
        if (self.token) |tok| rt().pool_pop(tok);
    }
};

pub const Buffer = struct {
    obj: ?Id = null,
    ptr: [*]u8,
    len: usize,

    pub fn deinit(self: Buffer) void {
        if (self.obj) |o| {
            if (comptime enabled) release(o);
        }
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0 .. self.len / @sizeOf(T)];
    }
};

pub const Pipeline = struct {
    obj: ?Id = null,
    max_threads: usize = 0,
    simd_width: usize = 0,

    pub fn deinit(self: Pipeline) void {
        if (self.obj) |o| {
            if (comptime enabled) release(o);
        }
    }
};

pub const Device = struct {
    obj: ?Id = null,
    queue: ?Id = null,
    library: ?Id = null,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    max_buffer: usize = 0,

    pub fn open(source: [:0]const u8, diag: *Diag) Error!Device {
        if (comptime !enabled) {
            diag.set("Metal requires Apple silicon macOS (aarch64-macos)", .{});
            return error.MetalUnavailable;
        }
        if (load() == null) {
            diag.set("cannot load Metal.framework or libobjc", .{});
            return error.MetalUnavailable;
        }
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const dev = rt().create_device() orelse {
            diag.set("MTLCreateSystemDefaultDevice returned nil", .{});
            return error.MetalUnavailable;
        };
        errdefer release(dev);

        var self: Device = .{
            .obj = dev,
            .max_buffer = send(fn (Id, Sel) callconv(.c) usize)(dev, sel("maxBufferLength")),
        };
        const dev_name = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        self.name_len = @min(dev_name.len, self.name_buf.len);
        @memcpy(self.name_buf[0..self.name_len], dev_name[0..self.name_len]);

        const queue = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse {
            diag.set("cannot create Metal command queue", .{});
            return error.MetalUnavailable;
        };
        self.queue = queue;
        errdefer release(queue);

        const opts_cls = class("MTLCompileOptions") orelse return error.MetalUnavailable;
        const opts = send(fn (Id, Sel) callconv(.c) ?Id)(send(fn (Id, Sel) callconv(.c) ?Id)(opts_cls, sel("alloc")).?, sel("init")) orelse return error.MetalUnavailable;
        defer release(opts);
        // Disable fast-math so exp/log/sqrt/div and Neumaier sums match FP64 closely.
        send(fn (Id, Sel, bool) callconv(.c) void)(opts, sel("setFastMathEnabled:"), false);

        const src = nsString(source.ptr) orelse {
            diag.set("cannot construct NSString for shader source", .{});
            return error.ShaderCompileFailed;
        };
        var err: ?Id = null;
        self.library = send(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(dev, sel("newLibraryWithSource:options:error:"), src, opts, &err) orelse {
            diag.set("Metal shader compile failed: {s}", .{errorText(err)});
            return error.ShaderCompileFailed;
        };
        return self;
    }

    pub fn deinit(self: *Device) void {
        if (comptime !enabled) return;
        if (self.library) |lib| release(lib);
        if (self.queue) |q| release(q);
        if (self.obj) |o| release(o);
        self.* = undefined;
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn pipeline(self: *Device, comptime kernel: [:0]const u8, diag: *Diag) Error!Pipeline {
        if (comptime !enabled) return error.MetalUnavailable;
        const pool = AutoreleasePool.push();
        defer pool.pop();
        const fname = nsString(kernel.ptr) orelse return error.PipelineFailed;
        const func = send(fn (Id, Sel, Id) callconv(.c) ?Id)(self.library.?, sel("newFunctionWithName:"), fname) orelse {
            diag.set("Metal kernel '{s}' not found", .{kernel});
            return error.PipelineFailed;
        };
        defer release(func);
        var err: ?Id = null;
        const p = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(self.obj.?, sel("newComputePipelineStateWithFunction:error:"), func, &err) orelse {
            diag.set("cannot create pipeline '{s}': {s}", .{ kernel, errorText(err) });
            return error.PipelineFailed;
        };
        return .{
            .obj = p,
            .max_threads = send(fn (Id, Sel) callconv(.c) usize)(p, sel("maxTotalThreadsPerThreadgroup")),
            .simd_width = send(fn (Id, Sel) callconv(.c) usize)(p, sel("threadExecutionWidth")),
        };
    }

    pub fn buffer(self: *Device, len: usize, diag: *Diag) Error!Buffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const n = @max(len, 16);
        if (n > self.max_buffer) {
            diag.set("buffer of {d} bytes exceeds maxBufferLength ({d})", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.obj.?, sel("newBufferWithLength:options:"), n, 0) orelse {
            diag.set("cannot allocate Metal buffer of {d} bytes", .{n});
            return error.GpuOutOfMemory;
        };
        const p = send(fn (Id, Sel) callconv(.c) ?[*]u8)(obj, sel("contents")) orelse {
            release(obj);
            return error.GpuOutOfMemory;
        };
        return .{ .obj = obj, .ptr = p, .len = n };
    }

    pub fn commandBuffer(self: *Device, diag: *Diag) Error!CommandBuffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue.?, sel("commandBufferWithUnretainedReferences")) orelse {
            diag.set("cannot create Metal command buffer", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = cb };
    }
};

pub const CommandBuffer = struct {
    obj: ?Id = null,

    pub const Status = enum(usize) { not_enqueued = 0, enqueued = 1, committed = 2, scheduled = 3, completed = 4, @"error" = 5, _ };

    pub fn encoder(self: CommandBuffer, diag: *Diag) Error!Encoder {
        const o = self.obj orelse return .{};
        if (comptime !enabled) return .{};
        const e = send(fn (Id, Sel) callconv(.c) ?Id)(o, sel("computeCommandEncoder")) orelse {
            diag.set("cannot create Metal compute encoder", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = e };
    }

    pub fn commit(self: CommandBuffer) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("commit"));
    }

    pub fn status(self: CommandBuffer) Status {
        const o = self.obj orelse return .completed;
        if (comptime !enabled) return .completed;
        return @fromBackingInt(@intCast(send(fn (Id, Sel) callconv(.c) usize)(o, sel("status"))));
    }

    pub fn gpuTimeUs(self: CommandBuffer) f64 {
        const o = self.obj orelse return 0.0;
        if (comptime !enabled) return 0.0;
        const start = send(fn (Id, Sel) callconv(.c) f64)(o, sel("GPUStartTime"));
        const end_t = send(fn (Id, Sel) callconv(.c) f64)(o, sel("GPUEndTime"));
        const dt = end_t - start;
        return if (dt > 0.0) dt * 1.0e6 else 0.0;
    }

    pub fn wait(self: CommandBuffer, diag: *Diag) Error!void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("waitUntilCompleted"));
        const st = self.status();
        if (st == .completed) return;
        const err = send(fn (Id, Sel) callconv(.c) ?Id)(o, sel("error"));
        diag.set("Metal command buffer failed (status {d}: {s})", .{ @backingInt(st), errorText(err) });
        return error.GpuCommandFailed;
    }
};

pub const Encoder = struct {
    obj: ?Id = null,

    pub fn setPipeline(self: *const Encoder, p: Pipeline) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Id) callconv(.c) void)(o, sel("setComputePipelineState:"), p.obj.?);
    }

    pub fn setBuffer(self: *const Encoder, b: Buffer, offset: usize, index: usize) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(o, sel("setBuffer:offset:atIndex:"), b.obj.?, offset, index);
    }

    pub fn setBytes(self: *const Encoder, raw: []const u8, index: usize) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(o, sel("setBytes:length:atIndex:"), raw.ptr, raw.len, index);
    }

    pub fn setValue(self: *const Encoder, val: anytype, index: usize) void {
        self.setBytes(std.mem.asBytes(&val), index);
    }

    pub fn dispatchGroups(self: *const Encoder, groups: Size, threads: Size) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(o, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
    }

    pub fn end(self: *const Encoder) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("endEncoding"));
    }
};

pub const Obc2Params = extern struct {
    n_atoms: u32,
    want_forces: u32,
    alpha: f32,
    beta: f32,
    gamma: f32,
    coulomb_const: f32,
    inv_eps_in: f32,
    inv_eps_out: f32,
    kappa: f32,
    _pad0: f32 = 0.0,
    _pad1: f32 = 0.0,
    _pad2: f32 = 0.0,
};

pub const Float4 = extern struct {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
};

pub const GpuResult = struct {
    e_gb: f64,
    e_coul: f64,
    gpu_time_us: f64,
};

const shader_source: [:0]const u8 = if (enabled) @embedFile("shaders/obc2.metal") else "";
const tile_size: usize = 128;

pub const Obc2Context = struct {
    dev: Device,
    pipe_born: Pipeline,
    pipe_energy: Pipeline,
    pipe_forces: Pipeline,

    pub fn init(diag: *Diag) Error!Obc2Context {
        if (comptime !enabled) {
            diag.set("Metal requires Apple silicon macOS (aarch64-macos)", .{});
            return error.MetalUnavailable;
        }
        var dev = try Device.open(shader_source, diag);
        errdefer dev.deinit();

        const pipe_born = try dev.pipeline("obc2_born_radii", diag);
        errdefer pipe_born.deinit();

        const pipe_energy = try dev.pipeline("obc2_energy_and_adjoint", diag);
        errdefer pipe_energy.deinit();

        const pipe_forces = try dev.pipeline("obc2_born_radius_forces", diag);
        errdefer pipe_forces.deinit();

        return .{
            .dev = dev,
            .pipe_born = pipe_born,
            .pipe_energy = pipe_energy,
            .pipe_forces = pipe_forces,
        };
    }

    pub fn deinit(self: *Obc2Context) void {
        self.pipe_forces.deinit();
        self.pipe_energy.deinit();
        self.pipe_born.deinit();
        self.dev.deinit();
    }

    pub fn deviceName(self: *const Obc2Context) []const u8 {
        return self.dev.name();
    }

    /// Run tiled O(N^2) OBC2 Born radii, GB + vacuum Coulomb energies, and
    /// optional analytical forces (including the full Born-radius chain rule).
    /// All three kernels execute inside a single command buffer on GPU; per-atom
    /// energies are accumulated in f64 on the host to avoid reduction drift.
    pub fn evaluate(
        self: *Obc2Context,
        x: []const f64,
        y: []const f64,
        z: []const f64,
        charges: []const f64,
        radii: []const f64,
        scales: []const f64,
        offset: f64,
        alpha: f64,
        beta: f64,
        gamma: f64,
        coulomb_const: f64,
        eps_in: f64,
        eps_out: f64,
        kappa: f64,
        born_out: ?[]f64,
        fx_out: ?[]f64,
        fy_out: ?[]f64,
        fz_out: ?[]f64,
        diag: *Diag,
    ) Error!GpuResult {
        if (comptime !enabled) return error.MetalUnavailable;
        const n = x.len;
        if (n == 0) return .{ .e_gb = 0.0, .e_coul = 0.0, .gpu_time_us = 0.0 };

        const want_forces = fx_out != null and fy_out != null and fz_out != null;

        const pool = AutoreleasePool.push();
        defer pool.pop();

        const b_pos_rho = try self.dev.buffer(n * @sizeOf(Float4), diag);
        defer b_pos_rho.deinit();
        const b_pos_q = try self.dev.buffer(n * @sizeOf(Float4), diag);
        defer b_pos_q.deinit();
        const b_radii = try self.dev.buffer(n * @sizeOf(f32), diag);
        defer b_radii.deinit();
        const b_scaled = try self.dev.buffer(n * @sizeOf(f32), diag);
        defer b_scaled.deinit();
        const b_born = try self.dev.buffer(n * @sizeOf(f32), diag);
        defer b_born.deinit();
        const b_dr_di = try self.dev.buffer(n * @sizeOf(f32), diag);
        defer b_dr_di.deinit();
        const b_e_gb = try self.dev.buffer(n * @sizeOf(f32), diag);
        defer b_e_gb.deinit();
        const b_e_cl = try self.dev.buffer(n * @sizeOf(f32), diag);
        defer b_e_cl.deinit();
        const b_psi_adj = try self.dev.buffer(n * @sizeOf(f32), diag);
        defer b_psi_adj.deinit();
        const b_forces = try self.dev.buffer((if (want_forces) n else 1) * @sizeOf(Float4), diag);
        defer b_forces.deinit();

        const pr_s = b_pos_rho.slice(Float4);
        const pq_s = b_pos_q.slice(Float4);
        const r_s = b_radii.slice(f32);
        const sc_s = b_scaled.slice(f32);

        for (0..n) |i| {
            const xi: f32 = @floatCast(x[i]);
            const yi: f32 = @floatCast(y[i]);
            const zi: f32 = @floatCast(z[i]);
            const rho_i = radii[i] - offset;
            pr_s[i] = .{ .x = xi, .y = yi, .z = zi, .w = @floatCast(rho_i) };
            pq_s[i] = .{ .x = xi, .y = yi, .z = zi, .w = @floatCast(charges[i]) };
            r_s[i] = @floatCast(radii[i]);
            sc_s[i] = @floatCast(scales[i] * rho_i);
        }

        const params_val: Obc2Params = .{
            .n_atoms = @intCast(n),
            .want_forces = if (want_forces) 1 else 0,
            .alpha = @floatCast(alpha),
            .beta = @floatCast(beta),
            .gamma = @floatCast(gamma),
            .coulomb_const = @floatCast(coulomb_const),
            .inv_eps_in = @floatCast(1.0 / eps_in),
            .inv_eps_out = @floatCast(1.0 / eps_out),
            .kappa = @floatCast(kappa),
        };

        const n_groups = (n + tile_size - 1) / tile_size;
        const groups: Size = .{ .width = n_groups };
        const threads: Size = .{ .width = tile_size };

        const cb = try self.dev.commandBuffer(diag);
        const enc = try cb.encoder(diag);

        // Pass 1: Born radii and dR_i / dI_i
        enc.setPipeline(self.pipe_born);
        enc.setBuffer(b_pos_rho, 0, 0);
        enc.setBuffer(b_radii, 0, 1);
        enc.setBuffer(b_scaled, 0, 2);
        enc.setBuffer(b_born, 0, 3);
        enc.setBuffer(b_dr_di, 0, 4);
        enc.setValue(params_val, 5);
        enc.dispatchGroups(groups, threads);

        // Pass 2: GB + Coulomb energies, Born-radius adjoint, direct forces
        enc.setPipeline(self.pipe_energy);
        enc.setBuffer(b_pos_q, 0, 0);
        enc.setBuffer(b_born, 0, 1);
        enc.setBuffer(b_dr_di, 0, 2);
        enc.setBuffer(b_e_gb, 0, 3);
        enc.setBuffer(b_e_cl, 0, 4);
        enc.setBuffer(b_psi_adj, 0, 5);
        enc.setBuffer(b_forces, 0, 6);
        enc.setValue(params_val, 7);
        enc.dispatchGroups(groups, threads);

        // Pass 3: Born-radius chain-rule forces (race-free pairwise accumulation)
        if (want_forces) {
            enc.setPipeline(self.pipe_forces);
            enc.setBuffer(b_pos_rho, 0, 0);
            enc.setBuffer(b_scaled, 0, 1);
            enc.setBuffer(b_psi_adj, 0, 2);
            enc.setBuffer(b_forces, 0, 3);
            enc.setValue(params_val, 4);
            enc.dispatchGroups(groups, threads);
        }

        enc.end();
        cb.commit();
        try cb.wait(diag);

        const e_gb_s = b_e_gb.slice(f32);
        const e_cl_s = b_e_cl.slice(f32);
        var e_gb_total: f64 = 0.0;
        var e_cl_total: f64 = 0.0;
        for (0..n) |i| {
            e_gb_total += @floatCast(e_gb_s[i]);
            e_cl_total += @floatCast(e_cl_s[i]);
        }

        if (born_out) |bo| {
            const bs = b_born.slice(f32);
            for (0..n) |i| bo[i] = @floatCast(bs[i]);
        }
        if (want_forces) {
            const fs = b_forces.slice(Float4);
            for (0..n) |i| {
                fx_out.?[i] = @floatCast(fs[i].x);
                fy_out.?[i] = @floatCast(fs[i].y);
                fz_out.?[i] = @floatCast(fs[i].z);
            }
        }

        return .{
            .e_gb = e_gb_total,
            .e_coul = e_cl_total,
            .gpu_time_us = cb.gpuTimeUs(),
        };
    }
};

test "Metal Obc2Context initializes when enabled" {
    var diag: Diag = .{};
    var ctx = Obc2Context.init(&diag) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();
    try std.testing.expect(ctx.deviceName().len > 0);
}
