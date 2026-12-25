// Adapted from zprop/src/cuda.zig and zafdb/src/cuda.zig (N283T).
//! Self-contained NVIDIA CUDA compute layer via Driver API + NVRTC (`dlopen` at
//! run time). Requires no CUDA SDK, no `nvcc`, and links only libc on GNU Linux:
//! CUDA kernels are compiled to PTX from source via NVRTC with an on-disk PTX
//! cache and executed using pure device VRAM allocations (`cuMemAlloc`).
//!
//! On non-GNU-Linux targets (`comptime !enabled`), all entry points return
//! `error.CudaUnavailable` so macOS and static musl builds fall back cleanly.

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal.zig");

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

pub const Diag = metal.Diag;
pub const Obc2Params = metal.Obc2Params;
pub const Float4 = metal.Float4;
pub const GpuResult = metal.GpuResult;

pub const Error = error{
    CudaUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
const CUfunction = *anyopaque;
const CUstream = *anyopaque;
const CUevent = *anyopaque;
const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DEFAULT: c_uint = 0;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const Runtime = struct {
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemcpyHtoDAsync: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoHAsync: *const fn (*anyopaque, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuEventCreate: *const fn (*?CUevent, c_uint) callconv(.c) CUresult,
    cuEventDestroy: *const fn (CUevent) callconv(.c) CUresult,
    cuEventRecord: *const fn (CUevent, CUstream) callconv(.c) CUresult,
    cuEventElapsedTime: *const fn (*f32, CUevent, CUevent) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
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

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadNow() ?Runtime {
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemcpyHtoDAsync = sym(@FieldType(Runtime, "cuMemcpyHtoDAsync"), cu, "cuMemcpyHtoDAsync_v2") orelse return null,
        .cuMemcpyDtoHAsync = sym(@FieldType(Runtime, "cuMemcpyDtoHAsync"), cu, "cuMemcpyDtoHAsync_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuEventCreate = sym(@FieldType(Runtime, "cuEventCreate"), cu, "cuEventCreate") orelse return null,
        .cuEventDestroy = sym(@FieldType(Runtime, "cuEventDestroy"), cu, "cuEventDestroy_v2") orelse return null,
        .cuEventRecord = sym(@FieldType(Runtime, "cuEventRecord"), cu, "cuEventRecord") orelse return null,
        .cuEventElapsedTime = sym(@FieldType(Runtime, "cuEventElapsedTime"), cu, "cuEventElapsedTime_v2") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

const DeviceBuffer = struct {
    ptr: CUdeviceptr = 0,
    len: usize = 0,

    fn alloc(len: usize, diag: *Diag) Error!DeviceBuffer {
        const n = @max(len, 16);
        var ptr: CUdeviceptr = 0;
        const res = rt().cuMemAlloc(&ptr, n);
        if (res != CU_SUCCESS) {
            diag.set("cuMemAlloc({d} bytes) failed: {s}", .{ n, cuErrText(res) });
            return error.GpuOutOfMemory;
        }
        return .{ .ptr = ptr, .len = n };
    }

    fn deinit(self: DeviceBuffer) void {
        if (comptime !enabled) return;
        if (self.ptr != 0) _ = rt().cuMemFree(self.ptr);
    }
};

const shader_source: [:0]const u8 = if (enabled) @embedFile("shaders/obc2.cu") else "";
const tile_size: usize = 128;

pub const Obc2Context = struct {
    dev: CUdevice = 0,
    cu_ctx: ?CUcontext = null,
    module: ?CUmodule = null,
    stream: ?CUstream = null,
    ev_start: ?CUevent = null,
    ev_end: ?CUevent = null,
    fn_born: ?CUfunction = null,
    fn_energy: ?CUfunction = null,
    fn_forces: ?CUfunction = null,
    cc_major: c_int = 0,
    cc_minor: c_int = 0,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn init(diag: *Diag) Error!Obc2Context {
        if (comptime !enabled) {
            diag.set("CUDA requires GNU Linux (linux-gnu)", .{});
            return error.CudaUnavailable;
        }
        const r = load() orelse {
            diag.set("cannot load libcuda.so.1 or libnvrtc.so", .{});
            return error.CudaUnavailable;
        };
        var res = r.cuInit(0);
        if (res != CU_SUCCESS) {
            diag.set("cuInit failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var count: c_int = 0;
        res = r.cuDeviceGetCount(&count);
        if (res != CU_SUCCESS or count <= 0) {
            diag.set("no CUDA device found (count={d})", .{count});
            return error.CudaUnavailable;
        }
        var dev: CUdevice = 0;
        res = r.cuDeviceGet(&dev, 0);
        if (res != CU_SUCCESS) {
            diag.set("cuDeviceGet(0) failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var cu_ctx: ?CUcontext = null;
        res = r.cuDevicePrimaryCtxRetain(&cu_ctx, dev);
        if (res != CU_SUCCESS or cu_ctx == null) {
            diag.set("cuDevicePrimaryCtxRetain failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);

        res = r.cuCtxSetCurrent(cu_ctx);
        if (res != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }

        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const gpa = std.heap.smp_allocator;
        const ptx = try compilePtx(r, gpa, shader_source, cc_major, cc_minor, diag);
        defer gpa.free(ptx);

        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        res = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (res != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            diag.set("CUDA PTX load failed ({s}): {s}", .{ cuErrText(res), std.mem.sliceTo(err_log[0..log_len], 0) });
            return error.ShaderCompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);

        var fn_born: ?CUfunction = null;
        var fn_energy: ?CUfunction = null;
        var fn_forces: ?CUfunction = null;
        if (r.cuModuleGetFunction(&fn_born, module.?, "obc2_born_radii") != CU_SUCCESS or fn_born == null) {
            diag.set("CUDA kernel 'obc2_born_radii' not found", .{});
            return error.PipelineFailed;
        }
        if (r.cuModuleGetFunction(&fn_energy, module.?, "obc2_energy_and_adjoint") != CU_SUCCESS or fn_energy == null) {
            diag.set("CUDA kernel 'obc2_energy_and_adjoint' not found", .{});
            return error.PipelineFailed;
        }
        if (r.cuModuleGetFunction(&fn_forces, module.?, "obc2_born_radius_forces") != CU_SUCCESS or fn_forces == null) {
            diag.set("CUDA kernel 'obc2_born_radius_forces' not found", .{});
            return error.PipelineFailed;
        }

        var stream: ?CUstream = null;
        res = r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
        if (res != CU_SUCCESS or stream == null) {
            diag.set("cuStreamCreate failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuStreamDestroy(stream.?);

        var ev_start: ?CUevent = null;
        var ev_end: ?CUevent = null;
        if (r.cuEventCreate(&ev_start, CU_EVENT_DEFAULT) != CU_SUCCESS or ev_start == null) {
            diag.set("cuEventCreate (start) failed", .{});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuEventDestroy(ev_start.?);
        if (r.cuEventCreate(&ev_end, CU_EVENT_DEFAULT) != CU_SUCCESS or ev_end == null) {
            diag.set("cuEventCreate (end) failed", .{});
            return error.CudaUnavailable;
        }

        var self: Obc2Context = .{
            .dev = dev,
            .cu_ctx = cu_ctx,
            .module = module,
            .stream = stream,
            .ev_start = ev_start,
            .ev_end = ev_end,
            .fn_born = fn_born,
            .fn_energy = fn_energy,
            .fn_forces = fn_forces,
            .cc_major = cc_major,
            .cc_minor = cc_minor,
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const label = std.fmt.bufPrint(&self.name_buf, "{s} (CUDA sm_{d}{d})", .{ gpu_name, cc_major, cc_minor }) catch gpu_name;
        self.name_len = label.len;
        return self;
    }

    pub fn deinit(self: *Obc2Context) void {
        if (comptime !enabled) return;
        const r = rt();
        if (self.stream) |s| {
            _ = r.cuStreamSynchronize(s);
            _ = r.cuStreamDestroy(s);
        }
        if (self.ev_end) |e| _ = r.cuEventDestroy(e);
        if (self.ev_start) |e| _ = r.cuEventDestroy(e);
        if (self.module) |m| _ = r.cuModuleUnload(m);
        if (self.cu_ctx != null) _ = r.cuDevicePrimaryCtxRelease(self.dev);
        self.* = undefined;
    }

    pub fn deviceName(self: *const Obc2Context) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    /// Run tiled O(N^2) OBC2 Born radii, GB + vacuum Coulomb energies, and
    /// optional analytical forces (including the full Born-radius chain rule)
    /// on NVIDIA CUDA. Per-atom energies are accumulated in f64 on the host.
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
        if (comptime !enabled) return error.CudaUnavailable;
        const n = x.len;
        if (n == 0) return .{ .e_gb = 0.0, .e_coul = 0.0, .gpu_time_us = 0.0 };

        const r = rt();
        if (r.cuCtxSetCurrent(self.cu_ctx) != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed", .{});
            return error.GpuCommandFailed;
        }

        const want_forces = fx_out != null and fy_out != null and fz_out != null;
        const gpa = std.heap.smp_allocator;

        const h_pos_rho = gpa.alloc(Float4, n) catch return error.GpuOutOfMemory;
        defer gpa.free(h_pos_rho);
        const h_pos_q = gpa.alloc(Float4, n) catch return error.GpuOutOfMemory;
        defer gpa.free(h_pos_q);
        const h_radii = gpa.alloc(f32, n) catch return error.GpuOutOfMemory;
        defer gpa.free(h_radii);
        const h_scaled = gpa.alloc(f32, n) catch return error.GpuOutOfMemory;
        defer gpa.free(h_scaled);

        for (0..n) |i| {
            const xi: f32 = @floatCast(x[i]);
            const yi: f32 = @floatCast(y[i]);
            const zi: f32 = @floatCast(z[i]);
            const rho_i = radii[i] - offset;
            h_pos_rho[i] = .{ .x = xi, .y = yi, .z = zi, .w = @floatCast(rho_i) };
            h_pos_q[i] = .{ .x = xi, .y = yi, .z = zi, .w = @floatCast(charges[i]) };
            h_radii[i] = @floatCast(radii[i]);
            h_scaled[i] = @floatCast(scales[i] * rho_i);
        }

        const d_pos_rho = try DeviceBuffer.alloc(n * @sizeOf(Float4), diag);
        defer d_pos_rho.deinit();
        const d_pos_q = try DeviceBuffer.alloc(n * @sizeOf(Float4), diag);
        defer d_pos_q.deinit();
        const d_radii = try DeviceBuffer.alloc(n * @sizeOf(f32), diag);
        defer d_radii.deinit();
        const d_scaled = try DeviceBuffer.alloc(n * @sizeOf(f32), diag);
        defer d_scaled.deinit();
        const d_born = try DeviceBuffer.alloc(n * @sizeOf(f32), diag);
        defer d_born.deinit();
        const d_dr_di = try DeviceBuffer.alloc(n * @sizeOf(f32), diag);
        defer d_dr_di.deinit();
        const d_e_gb = try DeviceBuffer.alloc(n * @sizeOf(f32), diag);
        defer d_e_gb.deinit();
        const d_e_cl = try DeviceBuffer.alloc(n * @sizeOf(f32), diag);
        defer d_e_cl.deinit();
        const d_psi_adj = try DeviceBuffer.alloc(n * @sizeOf(f32), diag);
        defer d_psi_adj.deinit();
        const d_forces = try DeviceBuffer.alloc((if (want_forces) n else 1) * @sizeOf(Float4), diag);
        defer d_forces.deinit();

        const stream = self.stream.?;
        if (r.cuMemcpyHtoDAsync(d_pos_rho.ptr, h_pos_rho.ptr, n * @sizeOf(Float4), stream) != CU_SUCCESS or
            r.cuMemcpyHtoDAsync(d_pos_q.ptr, h_pos_q.ptr, n * @sizeOf(Float4), stream) != CU_SUCCESS or
            r.cuMemcpyHtoDAsync(d_radii.ptr, h_radii.ptr, n * @sizeOf(f32), stream) != CU_SUCCESS or
            r.cuMemcpyHtoDAsync(d_scaled.ptr, h_scaled.ptr, n * @sizeOf(f32), stream) != CU_SUCCESS)
        {
            diag.set("CUDA HtoD upload failed", .{});
            return error.GpuCommandFailed;
        }

        var params_val: Obc2Params = .{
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

        const n_groups: c_uint = @intCast((n + tile_size - 1) / tile_size);
        const n_threads: c_uint = tile_size;

        _ = r.cuEventRecord(self.ev_start.?, stream);

        // Pass 1: Born radii and dR_i / dI_i
        var p_pos_rho = d_pos_rho.ptr;
        var p_radii = d_radii.ptr;
        var p_scaled = d_scaled.ptr;
        var p_born = d_born.ptr;
        var p_dr_di = d_dr_di.ptr;
        var args1 = [_]?*anyopaque{ &p_pos_rho, &p_radii, &p_scaled, &p_born, &p_dr_di, &params_val };
        const res1 = r.cuLaunchKernel(self.fn_born.?, n_groups, 1, 1, n_threads, 1, 1, 0, stream, &args1, null);
        if (res1 != CU_SUCCESS) {
            diag.set("CUDA obc2_born_radii launch failed: {s}", .{cuErrText(res1)});
            return error.GpuCommandFailed;
        }

        // Pass 2: GB + Coulomb energies, Born-radius adjoint, direct forces
        var p_pos_q = d_pos_q.ptr;
        var p_e_gb = d_e_gb.ptr;
        var p_e_cl = d_e_cl.ptr;
        var p_psi_adj = d_psi_adj.ptr;
        var p_forces = d_forces.ptr;
        var args2 = [_]?*anyopaque{ &p_pos_q, &p_born, &p_dr_di, &p_e_gb, &p_e_cl, &p_psi_adj, &p_forces, &params_val };
        const res2 = r.cuLaunchKernel(self.fn_energy.?, n_groups, 1, 1, n_threads, 1, 1, 0, stream, &args2, null);
        if (res2 != CU_SUCCESS) {
            diag.set("CUDA obc2_energy_and_adjoint launch failed: {s}", .{cuErrText(res2)});
            return error.GpuCommandFailed;
        }

        // Pass 3: Born-radius chain-rule forces
        if (want_forces) {
            var args3 = [_]?*anyopaque{ &p_pos_rho, &p_scaled, &p_psi_adj, &p_forces, &params_val };
            const res3 = r.cuLaunchKernel(self.fn_forces.?, n_groups, 1, 1, n_threads, 1, 1, 0, stream, &args3, null);
            if (res3 != CU_SUCCESS) {
                diag.set("CUDA obc2_born_radius_forces launch failed: {s}", .{cuErrText(res3)});
                return error.GpuCommandFailed;
            }
        }

        _ = r.cuEventRecord(self.ev_end.?, stream);

        const h_e_gb = gpa.alloc(f32, n) catch return error.GpuOutOfMemory;
        defer gpa.free(h_e_gb);
        const h_e_cl = gpa.alloc(f32, n) catch return error.GpuOutOfMemory;
        defer gpa.free(h_e_cl);
        const h_born = if (born_out != null) (gpa.alloc(f32, n) catch return error.GpuOutOfMemory) else null;
        defer if (h_born) |b| gpa.free(b);
        const h_forces = if (want_forces) (gpa.alloc(Float4, n) catch return error.GpuOutOfMemory) else null;
        defer if (h_forces) |f| gpa.free(f);

        if (r.cuMemcpyDtoHAsync(h_e_gb.ptr, d_e_gb.ptr, n * @sizeOf(f32), stream) != CU_SUCCESS or
            r.cuMemcpyDtoHAsync(h_e_cl.ptr, d_e_cl.ptr, n * @sizeOf(f32), stream) != CU_SUCCESS)
        {
            diag.set("CUDA DtoH download failed", .{});
            return error.GpuCommandFailed;
        }
        if (h_born) |hb| {
            if (r.cuMemcpyDtoHAsync(hb.ptr, d_born.ptr, n * @sizeOf(f32), stream) != CU_SUCCESS) {
                diag.set("CUDA DtoH born download failed", .{});
                return error.GpuCommandFailed;
            }
        }
        if (h_forces) |hf| {
            if (r.cuMemcpyDtoHAsync(hf.ptr, d_forces.ptr, n * @sizeOf(Float4), stream) != CU_SUCCESS) {
                diag.set("CUDA DtoH forces download failed", .{});
                return error.GpuCommandFailed;
            }
        }

        const sres = r.cuStreamSynchronize(stream);
        if (sres != CU_SUCCESS) {
            diag.set("CUDA stream sync failed: {s}", .{cuErrText(sres)});
            return error.GpuCommandFailed;
        }

        var gpu_ms: f32 = 0.0;
        _ = r.cuEventElapsedTime(&gpu_ms, self.ev_start.?, self.ev_end.?);

        var e_gb_total: f64 = 0.0;
        var e_cl_total: f64 = 0.0;
        for (0..n) |i| {
            e_gb_total += @floatCast(h_e_gb[i]);
            e_cl_total += @floatCast(h_e_cl[i]);
        }

        if (born_out) |bo| {
            for (0..n) |i| bo[i] = @floatCast(h_born.?[i]);
        }
        if (want_forces) {
            const hf = h_forces.?;
            for (0..n) |i| {
                fx_out.?[i] = @floatCast(hf[i].x);
                fy_out.?[i] = @floatCast(hf[i].y);
                fz_out.?[i] = @floatCast(hf[i].z);
            }
        }

        return .{
            .e_gb = e_gb_total,
            .e_coul = e_cl_total,
            .gpu_time_us = if (gpu_ms > 0.0) @as(f64, @floatCast(gpu_ms)) * 1000.0 else 0.0,
        };
    }
};

fn compilePtx(r: *const Runtime, gpa: std.mem.Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int, diag: *Diag) Error![:0]u8 {
    var nvrtc_maj: c_int = 0;
    var nvrtc_min: c_int = 0;
    if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);

    var cache_dir_buf: [512]u8 = undefined;
    var cache_path_buf: [640]u8 = undefined;
    var cache_dir: ?[:0]const u8 = null;
    var cache_path: ?[:0]const u8 = null;

    var hasher = std.hash.Wyhash.init(0);
    hasher.update(source);
    hasher.update(std.mem.asBytes(&cc_major));
    hasher.update(std.mem.asBytes(&cc_minor));
    hasher.update(std.mem.asBytes(&nvrtc_maj));
    hasher.update(std.mem.asBytes(&nvrtc_min));
    const h = hasher.final();

    const dir_slice: ?[]const u8 = blk: {
        if (std.c.getenv("XDG_CACHE_HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zgbsa\x00", .{s}) catch null;
        }
        if (std.c.getenv("HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zgbsa\x00", .{s}) catch null;
        }
        break :blk null;
    };
    if (dir_slice) |ds| {
        cache_dir = ds[0 .. ds.len - 1 :0];
        if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
            cache_path = ps[0 .. ps.len - 1 :0];
            if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
        } else |_| {}
    }

    var arch_buf: [48]u8 = @splat(0);
    const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
    const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
    const attempts = [_][1][*:0]const u8{ .{arch_flag}, .{"--gpu-architecture=compute_80"} };
    for (attempts, 0..) |flags, idx| {
        var prog: ?nvrtcProgram = null;
        if (r.nvrtcCreateProgram(&prog, source.ptr, "obc2.cu", 0, null, null) != NVRTC_SUCCESS or prog == null) {
            diag.set("nvrtcCreateProgram failed", .{});
            return error.ShaderCompileFailed;
        }
        defer _ = r.nvrtcDestroyProgram(&prog);

        var fp = [_][*:0]const u8{flags[0]};
        const comp = r.nvrtcCompileProgram(prog.?, 1, &fp);
        if (comp != NVRTC_SUCCESS) {
            if (idx == 0 and comp == 5) continue;
            var log_sz: usize = 0;
            _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
            const lb = gpa.alloc(u8, @max(log_sz, 1)) catch return error.ShaderCompileFailed;
            defer gpa.free(lb);
            if (log_sz > 0) _ = r.nvrtcGetProgramLog(prog.?, lb.ptr);
            diag.set("CUDA NVRTC compile failed: {s}", .{if (log_sz > 0) std.mem.sliceTo(lb[0..log_sz], 0) else std.mem.span(r.nvrtcGetErrorString(comp))});
            return error.ShaderCompileFailed;
        }

        var ptx_sz: usize = 0;
        if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) {
            diag.set("nvrtcGetPTXSize failed", .{});
            return error.ShaderCompileFailed;
        }
        const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch return error.GpuOutOfMemory;
        errdefer gpa.free(ptx);
        if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) {
            diag.set("nvrtcGetPTX failed", .{});
            return error.ShaderCompileFailed;
        }
        if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
        return ptx;
    }
    unreachable;
}

fn readCachedPtx(gpa: std.mem.Allocator, path: [:0]const u8) ?[:0]u8 {
    const S = struct {
        extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
        extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
        extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
    };
    const fd = S.open(path.ptr, 0);
    if (fd < 0) return null;
    defer _ = S.close(fd);
    const end = S.lseek(fd, 0, 2);
    if (end <= 0 or end > 16 * 1024 * 1024) return null;
    if (S.lseek(fd, 0, 0) != 0) return null;
    const sz: usize = @intCast(end);
    const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
    var off: usize = 0;
    while (off < sz) {
        const n = S.read(fd, buf.ptr + off, sz - off);
        if (n <= 0) {
            gpa.free(buf);
            return null;
        }
        off += @intCast(n);
    }
    return buf;
}

fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
    const S = struct {
        extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
        extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
        extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
        extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
        extern "c" fn unlink(p: [*:0]const u8) c_int;
        extern "c" fn getpid() c_int;
    };
    var parent_buf: [512]u8 = undefined;
    if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
        if (slash < parent_buf.len) {
            @memcpy(parent_buf[0..slash], dir[0..slash]);
            parent_buf[slash] = 0;
            _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
        }
    };
    _ = S.mkdir(dir.ptr, 0o755);
    var tmp_buf: [700]u8 = undefined;
    const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
    const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
    const fd = S.open(tmp_z.ptr, 577, 0o644);
    if (fd < 0) return;
    var off: usize = 0;
    var ok = true;
    while (off < ptx.len) {
        const n = S.write(fd, ptx.ptr + off, ptx.len - off);
        if (n <= 0) {
            ok = false;
            break;
        }
        off += @intCast(n);
    }
    _ = S.close(fd);
    if (ok) {
        if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
    } else {
        _ = S.unlink(tmp_z.ptr);
    }
}

test "CUDA Obc2Context initializes when enabled" {
    var diag: Diag = .{};
    var ctx = Obc2Context.init(&diag) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();
    try std.testing.expect(ctx.deviceName().len > 0);
}
