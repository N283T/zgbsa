const std = @import("std");
const build_options = @import("build_options");
const zgbsa = @import("zgbsa");
const commons = @import("zbiokit_commons");

const obc2 = zgbsa.obc2;
const params = zgbsa.params;
const metal = zgbsa.metal;
const cuda = zgbsa.cuda;

const usage_text =
    \\zgbsa {s} — clean-room OBC2 Generalized Born + SASA implicit solvent & MM/GBSA
    \\
    \\USAGE:
    \\  zgbsa <command> [OPTIONS]
    \\
    \\COMMANDS:
    \\  energy <input>                        Single-point OBC2 GB + Coulomb + SASA energy
    \\  bind <complex> <receptor> <ligand>    MM/GBSA binding energy (E_complex - E_receptor - E_ligand)
    \\  bench <input> [--iters K]             Benchmark warm CPU FP64 vs GPU (Metal/CUDA) FP32 timings
    \\  version                               Print version
    \\  help                                  Print this help message
    \\
    \\SUPPORTED INPUTS:
    \\  .pqr, .pdb, .cif/.mmcif, .bcif (optionally compressed with .gz, .zst, .lz4)
    \\
    \\OPTIONS:
    \\  --device auto|cuda|metal|cpu          Compute backend (default: auto)
    \\  --forces                              Compute and output analytical forces (kcal/(mol*A))
    \\  --salt M                              Monovalent ionic strength in mol/L (default: 0.0)
    \\  --kappa K                             Explicit Debye-Huckel kappa in A^-1 (overrides --salt)
    \\  --dielectric-in E                     Solute interior dielectric (default: 1.0)
    \\  --dielectric-out E                    Solvent exterior dielectric (default: 78.5)
    \\  --gamma-sa G                          Nonpolar surface tension in kcal/(mol*A^2) (default: 0.005)
    \\  --sa-offset B                         Nonpolar SASA offset in kcal/mol (default: 0.0)
    \\  --probe-radius R                      SASA water probe radius in A (default: 1.4)
    \\  --sasa-points N                       Shrake-Rupley test points per atom (default: 100)
    \\  --no-sasa                             Skip nonpolar SASA calculation
    \\  --chain ID                            Filter to a single chain ID
    \\  --include-hetatm                      Include HETATM records in PDB/mmCIF/BCIF
    \\  --emit-born                           Include per-atom Born radii in JSON output
    \\  --json                                Emit machine-readable JSON
    \\  --out PATH                            Write output to PATH instead of stdout
    \\  -h, --help                            Show help
    \\  -V, --version                         Show version
    \\
;

const Command = enum {
    energy,
    bind,
    bench,
    version,
    help,
};

fn parseFloatArg(flag: []const u8, val: []const u8) !f64 {
    return std.fmt.parseFloat(f64, val) catch {
        std.debug.print("error: invalid floating-point value for {s}: '{s}'\n", .{ flag, val });
        return error.InvalidArgument;
    };
}

fn parseUintArg(flag: []const u8, val: []const u8) !u32 {
    return std.fmt.parseInt(u32, val, 10) catch {
        std.debug.print("error: invalid integer value for {s}: '{s}'\n", .{ flag, val });
        return error.InvalidArgument;
    };
}

fn nextValue(args: []const []const u8, i: *usize, flag: []const u8) ![]const u8 {
    i.* += 1;
    if (i.* >= args.len) {
        std.debug.print("error: missing value for {s}\n", .{flag});
        return error.InvalidArgument;
    }
    return args[i.*];
}

fn writeEnergyJson(
    w: *std.Io.Writer,
    sys: *const params.System,
    res: *const obc2.Result,
    want_forces: bool,
    emit_born: bool,
) !void {
    try w.print(
        \\{{"n_atoms":{d},"device":"{s}","gpu_time_us":{d:.3},"net_charge":{d:.6},"folded_h_residues":{d},"unknown_atoms":{d},"kappa":{d:.12},"e_coul":{d:.12},"e_gb":{d:.12},"e_np":{d:.12},"e_total":{d:.12},"sasa":{d:.8}
    , .{
        res.n_atoms,
        res.device_used,
        res.gpu_time_us,
        sys.net_charge,
        sys.folded_h_residues,
        sys.unknown_atoms,
        res.kappa,
        res.e_coul,
        res.e_gb,
        res.e_np,
        res.e_total,
        res.sasa_total,
    });
    if (emit_born) {
        try w.writeAll(",\"born_radii\":[");
        for (res.born_radii, 0..) |rb, idx| {
            if (idx > 0) try w.writeByte(',');
            try w.print("{d:.12}", .{rb});
        }
        try w.writeByte(']');
    }
    if (want_forces) {
        try w.writeAll(",\"forces\":[");
        for (0..res.n_atoms) |idx| {
            if (idx > 0) try w.writeByte(',');
            try w.print("[{d:.12},{d:.12},{d:.12}]", .{ res.fx.?[idx], res.fy.?[idx], res.fz.?[idx] });
        }
        try w.writeByte(']');
    }
    try w.writeAll("}\n");
}

fn writeEnergyText(
    w: *std.Io.Writer,
    label: []const u8,
    sys: *const params.System,
    res: *const obc2.Result,
    want_forces: bool,
) !void {
    try w.print(
        \\{s}
        \\  Atoms:        {d} (device: {s}, net charge: {d:.4} e)
        \\  E_coul:       {d:.6} kcal/mol
        \\  E_gb:         {d:.6} kcal/mol
        \\  E_np:         {d:.6} kcal/mol (SASA: {d:.2} A^2)
        \\  E_total:      {d:.6} kcal/mol
        \\  kappa:        {d:.6} A^-1
        \\
    , .{
        label,
        res.n_atoms,
        res.device_used,
        sys.net_charge,
        res.e_coul,
        res.e_gb,
        res.e_np,
        res.sasa_total,
        res.e_total,
        res.kappa,
    });
    if (sys.folded_h_residues > 0) {
        try w.print("  Note:         {d} residue(s) lacked explicit H; ff14SB H charges folded onto heavy atoms.\n", .{sys.folded_h_residues});
    }
    if (sys.unknown_atoms > 0) {
        try w.print("  Warning:      {d} atom(s) had no ff14SB match and received charge 0.0 (use .pqr for ligands).\n", .{sys.unknown_atoms});
    }
    if (want_forces) {
        var max_f: f64 = 0.0;
        var sum_fx: f64 = 0.0;
        var sum_fy: f64 = 0.0;
        var sum_fz: f64 = 0.0;
        for (0..res.n_atoms) |i| {
            const fx = res.fx.?[i];
            const fy = res.fy.?[i];
            const fz = res.fz.?[i];
            sum_fx += fx;
            sum_fy += fy;
            sum_fz += fz;
            const mag = @sqrt(fx * fx + fy * fy + fz * fz);
            if (mag > max_f) max_f = mag;
        }
        try w.print("  Max |F|:      {d:.6} kcal/(mol*A) (sum F = [{e:.2}, {e:.2}, {e:.2}])\n", .{ max_f, sum_fx, sum_fy, sum_fz });
    }
}

fn nowNs(io: std.Io) i128 {
    return std.Io.Clock.awake.now(io).nanoseconds;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const raw_args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(raw_args);
    const args = raw_args[1..];

    var stdout_buf: [8192]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buf);
    const stdout = &stdout_writer.interface;

    if (args.len == 0) {
        try stdout.print(usage_text, .{build_options.version});
        try stdout.flush();
        return;
    }

    const first = args[0];
    if (std.mem.eql(u8, first, "-h") or std.mem.eql(u8, first, "--help") or std.mem.eql(u8, first, "help")) {
        try stdout.print(usage_text, .{build_options.version});
        try stdout.flush();
        return;
    }
    if (std.mem.eql(u8, first, "-V") or std.mem.eql(u8, first, "--version") or std.mem.eql(u8, first, "version")) {
        try stdout.print("zgbsa {s}\n", .{build_options.version});
        try stdout.flush();
        return;
    }

    const cmd: Command = if (std.mem.eql(u8, first, "energy"))
        .energy
    else if (std.mem.eql(u8, first, "bind"))
        .bind
    else if (std.mem.eql(u8, first, "bench"))
        .bench
    else {
        std.debug.print("error: unknown command '{s}'\n", .{first});
        std.process.exit(1);
    };

    var opts: obc2.Options = .{};
    var load_opts: params.LoadOptions = .{};
    var json_out = false;
    var emit_born = false;
    var out_path: ?[]const u8 = null;
    var bench_iters: u32 = 10;
    var positional: std.ArrayList([]const u8) = .empty;
    defer positional.deinit(allocator);

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--device")) {
            const v = try nextValue(args, &i, arg);
            opts.device = obc2.DeviceMode.parse(v) orelse {
                std.debug.print("error: invalid --device '{s}' (expected auto|cuda|metal|cpu)\n", .{v});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, arg, "--forces")) {
            opts.want_forces = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, arg, "--emit-born")) {
            emit_born = true;
        } else if (std.mem.eql(u8, arg, "--no-sasa")) {
            opts.compute_sasa = false;
        } else if (std.mem.eql(u8, arg, "--include-hetatm")) {
            load_opts.include_hetatm = true;
        } else if (std.mem.eql(u8, arg, "--salt")) {
            opts.salt_molar = try parseFloatArg(arg, try nextValue(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--kappa")) {
            opts.kappa_override = try parseFloatArg(arg, try nextValue(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--dielectric-in")) {
            opts.eps_in = try parseFloatArg(arg, try nextValue(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--dielectric-out")) {
            opts.eps_out = try parseFloatArg(arg, try nextValue(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--gamma-sa")) {
            opts.gamma_sa = try parseFloatArg(arg, try nextValue(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--sa-offset")) {
            opts.sa_offset = try parseFloatArg(arg, try nextValue(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--probe-radius")) {
            opts.probe_radius = try parseFloatArg(arg, try nextValue(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--sasa-points")) {
            opts.sasa_points = try parseUintArg(arg, try nextValue(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--iters")) {
            bench_iters = @max(@as(u32, 1), try parseUintArg(arg, try nextValue(args, &i, arg)));
        } else if (std.mem.eql(u8, arg, "--chain")) {
            load_opts.chain = try nextValue(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_path = try nextValue(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try stdout.print(usage_text, .{build_options.version});
            try stdout.flush();
            return;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("error: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        } else {
            try positional.append(allocator, arg);
        }
    }

    var output_bytes: std.Io.Writer.Allocating = .init(allocator);
    defer output_bytes.deinit();
    const w = &output_bytes.writer;

    switch (cmd) {
        .energy => {
            if (positional.items.len != 1) {
                std.debug.print("error: energy requires exactly 1 input file\n", .{});
                std.process.exit(1);
            }
            const path = positional.items[0];
            var sys = try params.loadSystem(allocator, io, path, load_opts);
            defer sys.deinit();

            var res = try obc2.evaluate(allocator, sys.x, sys.y, sys.z, sys.charges, sys.radii, sys.scales, opts, null);
            defer res.deinit();

            if (json_out) {
                try writeEnergyJson(w, &sys, &res, opts.want_forces, emit_born);
            } else {
                try writeEnergyText(w, path, &sys, &res, opts.want_forces);
            }
        },
        .bind => {
            if (positional.items.len != 3) {
                std.debug.print("error: bind requires <complex> <receptor> <ligand>\n", .{});
                std.process.exit(1);
            }
            var sys_c = try params.loadSystem(allocator, io, positional.items[0], load_opts);
            defer sys_c.deinit();
            var sys_r = try params.loadSystem(allocator, io, positional.items[1], load_opts);
            defer sys_r.deinit();
            var sys_l = try params.loadSystem(allocator, io, positional.items[2], load_opts);
            defer sys_l.deinit();

            var owned_metal: ?metal.Obc2Context = null;
            defer if (owned_metal) |*c| c.deinit();
            var owned_cuda: ?cuda.Obc2Context = null;
            defer if (owned_cuda) |*c| c.deinit();
            var diag: metal.Diag = .{};
            const gpu_ctx: ?obc2.GpuContext = if (opts.device != .cpu and opts.device != .cuda and metal.enabled) blk: {
                owned_metal = metal.Obc2Context.init(&diag) catch null;
                break :blk if (owned_metal) |*c| .{ .metal = c } else null;
            } else if (opts.device != .cpu and opts.device != .metal and cuda.enabled) blk: {
                owned_cuda = cuda.Obc2Context.init(&diag) catch null;
                break :blk if (owned_cuda) |*c| .{ .cuda = c } else null;
            } else null;

            const rc = try obc2.evaluate(allocator, sys_c.x, sys_c.y, sys_c.z, sys_c.charges, sys_c.radii, sys_c.scales, opts, gpu_ctx);
            const rr = try obc2.evaluate(allocator, sys_r.x, sys_r.y, sys_r.z, sys_r.charges, sys_r.radii, sys_r.scales, opts, gpu_ctx);
            const rl = try obc2.evaluate(allocator, sys_l.x, sys_l.y, sys_l.z, sys_l.charges, sys_l.radii, sys_l.scales, opts, gpu_ctx);
            var bind_res = obc2.computeBinding(rc, rr, rl);
            defer bind_res.deinit();

            if (json_out) {
                try w.print(
                    \\{{"de_coul":{d:.10},"de_gb":{d:.10},"de_np":{d:.10},"dg_bind":{d:.10},"dsasa":{d:.6},"complex_e_total":{d:.10},"receptor_e_total":{d:.10},"ligand_e_total":{d:.10},"complex_atoms":{d},"receptor_atoms":{d},"ligand_atoms":{d},"complex_device":"{s}"}}
                    \\
                , .{
                    bind_res.de_coul,
                    bind_res.de_gb,
                    bind_res.de_np,
                    bind_res.dg_bind,
                    bind_res.dsasa,
                    bind_res.complex.e_total,
                    bind_res.receptor.e_total,
                    bind_res.ligand.e_total,
                    bind_res.complex.n_atoms,
                    bind_res.receptor.n_atoms,
                    bind_res.ligand.n_atoms,
                    bind_res.complex.device_used,
                });
            } else {
                try w.print(
                    \\MM/GBSA Binding Energy (E_complex - E_receptor - E_ligand)
                    \\  Complex:      {d} atoms, E_total = {d:.6} kcal/mol
                    \\  Receptor:     {d} atoms, E_total = {d:.6} kcal/mol
                    \\  Ligand:       {d} atoms, E_total = {d:.6} kcal/mol
                    \\  dE_coul:      {d:.6} kcal/mol
                    \\  dE_gb:        {d:.6} kcal/mol
                    \\  dE_np:        {d:.6} kcal/mol (dSASA: {d:.2} A^2)
                    \\  dG_bind:      {d:.6} kcal/mol
                    \\
                , .{
                    bind_res.complex.n_atoms,
                    bind_res.complex.e_total,
                    bind_res.receptor.n_atoms,
                    bind_res.receptor.e_total,
                    bind_res.ligand.n_atoms,
                    bind_res.ligand.e_total,
                    bind_res.de_coul,
                    bind_res.de_gb,
                    bind_res.de_np,
                    bind_res.dsasa,
                    bind_res.dg_bind,
                });
            }
        },
        .bench => {
            if (positional.items.len != 1) {
                std.debug.print("error: bench requires 1 input file\n", .{});
                std.process.exit(1);
            }
            const path = positional.items[0];
            var sys = try params.loadSystem(allocator, io, path, load_opts);
            defer sys.deinit();

            var cpu_opts = opts;
            cpu_opts.compute_sasa = false;
            cpu_opts.device = .cpu;

            // Warmup CPU
            var wc = try obc2.evaluate(allocator, sys.x, sys.y, sys.z, sys.charges, sys.radii, sys.scales, cpu_opts, null);
            const cpu_e_gb = wc.e_gb;
            const cpu_e_coul = wc.e_coul;
            wc.deinit();

            const t0 = nowNs(io);
            for (0..bench_iters) |_| {
                var rc = try obc2.evaluate(allocator, sys.x, sys.y, sys.z, sys.charges, sys.radii, sys.scales, cpu_opts, null);
                rc.deinit();
            }
            const cpu_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1.0e6 / @as(f64, @floatFromInt(bench_iters));

            var gpu_wall_ms: f64 = -1.0;
            var gpu_kernel_ms: f64 = -1.0;
            var rel_err_gb: f64 = 0.0;
            var rel_err_coul: f64 = 0.0;
            var dev_name: []const u8 = "unavailable";
            var backend_label: []const u8 = "GPU";

            if (comptime metal.enabled) {
                var diag: metal.Diag = .{};
                if (metal.Obc2Context.init(&diag)) |ctx_val| {
                    var ctx = ctx_val;
                    defer ctx.deinit();
                    dev_name = ctx.deviceName();
                    backend_label = "Metal";

                    var gm_opts = opts;
                    gm_opts.compute_sasa = false;
                    gm_opts.device = .metal;

                    var wm = try obc2.evaluate(allocator, sys.x, sys.y, sys.z, sys.charges, sys.radii, sys.scales, gm_opts, .{ .metal = &ctx });
                    rel_err_gb = @abs(wm.e_gb - cpu_e_gb) / @max(@abs(cpu_e_gb), 1.0);
                    rel_err_coul = @abs(wm.e_coul - cpu_e_coul) / @max(@abs(cpu_e_coul), 1.0);
                    wm.deinit();

                    const tm0 = nowNs(io);
                    var gpu_us_sum: f64 = 0.0;
                    for (0..bench_iters) |_| {
                        var rm = try obc2.evaluate(allocator, sys.x, sys.y, sys.z, sys.charges, sys.radii, sys.scales, gm_opts, .{ .metal = &ctx });
                        gpu_us_sum += rm.gpu_time_us;
                        rm.deinit();
                    }
                    gpu_wall_ms = @as(f64, @floatFromInt(nowNs(io) - tm0)) / 1.0e6 / @as(f64, @floatFromInt(bench_iters));
                    gpu_kernel_ms = gpu_us_sum / 1000.0 / @as(f64, @floatFromInt(bench_iters));
                } else |_| {}
            } else if (comptime cuda.enabled) {
                var diag: cuda.Diag = .{};
                if (cuda.Obc2Context.init(&diag)) |ctx_val| {
                    var ctx = ctx_val;
                    defer ctx.deinit();
                    dev_name = ctx.deviceName();
                    backend_label = "CUDA";

                    var gc_opts = opts;
                    gc_opts.compute_sasa = false;
                    gc_opts.device = .cuda;

                    var wc2 = try obc2.evaluate(allocator, sys.x, sys.y, sys.z, sys.charges, sys.radii, sys.scales, gc_opts, .{ .cuda = &ctx });
                    rel_err_gb = @abs(wc2.e_gb - cpu_e_gb) / @max(@abs(cpu_e_gb), 1.0);
                    rel_err_coul = @abs(wc2.e_coul - cpu_e_coul) / @max(@abs(cpu_e_coul), 1.0);
                    wc2.deinit();

                    const tc0 = nowNs(io);
                    var gpu_us_sum: f64 = 0.0;
                    for (0..bench_iters) |_| {
                        var rc2 = try obc2.evaluate(allocator, sys.x, sys.y, sys.z, sys.charges, sys.radii, sys.scales, gc_opts, .{ .cuda = &ctx });
                        gpu_us_sum += rc2.gpu_time_us;
                        rc2.deinit();
                    }
                    gpu_wall_ms = @as(f64, @floatFromInt(nowNs(io) - tc0)) / 1.0e6 / @as(f64, @floatFromInt(bench_iters));
                    gpu_kernel_ms = gpu_us_sum / 1000.0 / @as(f64, @floatFromInt(bench_iters));
                } else |_| {}
            }

            if (json_out) {
                try w.print(
                    \\{{"n_atoms":{d},"iters":{d},"forces":{s},"cpu_ms":{d:.4},"gpu_wall_ms":{d:.4},"gpu_kernel_ms":{d:.4},"speedup_wall":{d:.3},"rel_err_gb":{e:.3},"rel_err_coul":{e:.3},"device":"{s}"}}
                    \\
                , .{
                    sys.n_atoms,
                    bench_iters,
                    if (opts.want_forces) "true" else "false",
                    cpu_ms,
                    gpu_wall_ms,
                    gpu_kernel_ms,
                    if (gpu_wall_ms > 0.0) cpu_ms / gpu_wall_ms else 0.0,
                    rel_err_gb,
                    rel_err_coul,
                    dev_name,
                });
            } else {
                try w.print(
                    \\Benchmark {s} ({d} atoms, {d} iters, forces={s})
                    \\  CPU FP64:     {d:.3} ms/eval
                    \\  {s} FP32:     {d:.3} ms/eval wall ({d:.3} ms GPU kernel) on {s}
                    \\  Speedup:      {d:.2}x (rel err GB={e:.2}, Coul={e:.2})
                    \\
                , .{
                    path,
                    sys.n_atoms,
                    bench_iters,
                    if (opts.want_forces) "true" else "false",
                    cpu_ms,
                    backend_label,
                    gpu_wall_ms,
                    gpu_kernel_ms,
                    dev_name,
                    if (gpu_wall_ms > 0.0) cpu_ms / gpu_wall_ms else 0.0,
                    rel_err_gb,
                    rel_err_coul,
                });
            }
        },
        .version, .help => unreachable,
    }

    const bytes = output_bytes.written();
    if (out_path) |p| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = bytes });
    } else {
        try stdout.writeAll(bytes);
        try stdout.flush();
    }
}
