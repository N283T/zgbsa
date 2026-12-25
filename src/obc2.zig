//! Clean-room OBC2 Generalized Born (Onufriev, Bashford & Case 2004, igb=5)
//! implicit solvent model with HCT pairwise descreening integral, full analytical
//! Born-radius chain-rule forces, optional Debye-Huckel salt screening, vacuum
//! Coulomb interaction, and Shrake-Rupley nonpolar SASA term (via `zsasa`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zsasa = @import("zsasa");
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

/// Coulomb constant in kcal * A / (mol * e^2) (CODATA exact SI conversion).
pub const COULOMB_KCAL_MOL_A: f64 = 332.063713299;

/// Standard OBC2 parameters (Onufriev, Bashford & Case 2004, Table 1).
pub const OBC2_ALPHA: f64 = 1.0;
pub const OBC2_BETA: f64 = 0.8;
pub const OBC2_GAMMA: f64 = 4.85;
pub const OBC2_OFFSET: f64 = 0.09;

/// Empirical `--device auto` crossover atom count for single-shot Metal dispatch.
/// Cold MSL runtime compilation adds ~39 ms on Apple silicon; warm reuse already
/// beats single-threaded CPU FP64 around N ~= 600 (pass `--device metal` to force).
pub const AUTO_METAL_MIN_ATOMS: usize = 3072;
pub const AUTO_CUDA_MIN_ATOMS: usize = 2048;

pub const DeviceMode = enum {
    auto,
    metal,
    cuda,
    cpu,

    pub fn parse(s: []const u8) ?DeviceMode {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "metal")) return .metal;
        if (std.mem.eql(u8, s, "cuda")) return .cuda;
        if (std.mem.eql(u8, s, "cpu")) return .cpu;
        return null;
    }
};

pub const GpuContext = union(enum) {
    metal: *metal.Obc2Context,
    cuda: *cuda.Obc2Context,
};

pub const Options = struct {
    eps_in: f64 = 1.0,
    eps_out: f64 = 78.5,
    salt_molar: f64 = 0.0,
    kappa_override: ?f64 = null,
    temperature_k: f64 = 298.15,
    alpha: f64 = OBC2_ALPHA,
    beta: f64 = OBC2_BETA,
    gamma: f64 = OBC2_GAMMA,
    offset: f64 = OBC2_OFFSET,
    gamma_sa: f64 = 0.005, // kcal / (mol * A^2)
    sa_offset: f64 = 0.0,
    probe_radius: f64 = 1.4,
    sasa_points: u32 = 100,
    compute_sasa: bool = true,
    want_forces: bool = false,
    device: DeviceMode = .auto,
};

pub const Result = struct {
    allocator: Allocator,
    n_atoms: usize,
    e_coul: f64,
    e_gb: f64,
    e_np: f64,
    e_total: f64,
    sasa_total: f64,
    kappa: f64,
    device_used: []const u8,
    gpu_time_us: f64,
    born_radii: []f64,
    fx: ?[]f64 = null,
    fy: ?[]f64 = null,
    fz: ?[]f64 = null,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.born_radii);
        if (self.fx) |f| self.allocator.free(f);
        if (self.fy) |f| self.allocator.free(f);
        if (self.fz) |f| self.allocator.free(f);
        self.* = undefined;
    }
};

pub const BindResult = struct {
    complex: Result,
    receptor: Result,
    ligand: Result,
    de_coul: f64,
    de_gb: f64,
    de_np: f64,
    dg_bind: f64,
    dsasa: f64,

    pub fn deinit(self: *BindResult) void {
        self.complex.deinit();
        self.receptor.deinit();
        self.ligand.deinit();
        self.* = undefined;
    }
};

pub const Error = error{
    EmptySystem,
    InvalidRadius,
    InvalidDielectric,
    InvalidSalt,
    MetalUnavailable,
    CudaUnavailable,
} || Allocator.Error;

/// Debye-Huckel inverse screening length kappa (A^-1) from monovalent ionic strength (mol/L).
pub fn debyeHuckelKappa(salt_molar: f64, eps_out: f64, temperature_k: f64) f64 {
    if (salt_molar <= 0.0) return 0.0;
    const n_a: f64 = 6.02214076e23;
    const e_c: f64 = 1.602176634e-19;
    const eps_0: f64 = 8.8541878128e-12;
    const k_b: f64 = 1.380649e-23;
    const ionic_strength_m3 = 1000.0 * salt_molar;
    const kappa_m = @sqrt((2.0 * n_a * e_c * e_c * ionic_strength_m3) / (eps_0 * eps_out * k_b * temperature_k));
    return kappa_m * 1.0e-10;
}

/// Exact HCT pairwise descreening integral contribution H_ij / 2 (without the 1/2 factor moved outside).
/// Returns the contribution of atom j (scaled radius s_j) to atom i's integral I_i.
pub inline fn hctIntegral(r: f64, r2: f64, rho_i: f64, s_j: f64) f64 {
    if (r2 <= 1.0e-24) {
        return if (s_j > rho_i) (1.0 / rho_i - 1.0 / s_j) else 0.0;
    }
    if (r >= rho_i + s_j or r + s_j <= rho_i) return 0.0;
    const l_val = @max(rho_i, @abs(r - s_j));
    const u_val = r + s_j;
    if (l_val >= u_val) return 0.0;
    const r_inv = 1.0 / r;
    const l = 1.0 / l_val;
    const u = 1.0 / u_val;
    const l_sq = l * l;
    const u_sq = u * u;
    const h = (l - u) +
        0.25 * r * (u_sq - l_sq) +
        0.5 * r_inv * @log(u / l) +
        0.25 * s_j * s_j * r_inv * (l_sq - u_sq);
    var val = 0.5 * h;
    if (r + rho_i < s_j) {
        val += (1.0 / rho_i) - l;
    }
    return val;
}

/// Exact derivative d(I_ij)/dr of `hctIntegral` with respect to pair distance r.
/// All Leibniz boundary terms cancel identically across all overlap regimes.
pub inline fn hctIntegralDeriv(r: f64, r2: f64, rho_i: f64, s_j: f64) f64 {
    if (r2 <= 1.0e-24) return 0.0;
    if (r >= rho_i + s_j or r + s_j <= rho_i) return 0.0;
    const l_val = @max(rho_i, @abs(r - s_j));
    const u_val = r + s_j;
    if (l_val >= u_val) return 0.0;
    const l = 1.0 / l_val;
    const u = 1.0 / u_val;
    const l_sq = l * l;
    const u_sq = u * u;
    const r_inv2 = 1.0 / r2;
    return 0.5 * (0.25 * (1.0 + s_j * s_j * r_inv2) * (u_sq - l_sq) + 0.5 * r_inv2 * @log(u_val / l_val));
}

/// Compute effective GB distance f_GB(r, R_i, R_j) = sqrt(r^2 + R_i R_j exp(-r^2 / (4 R_i R_j))).
pub inline fn fGb(r2: f64, r_i: f64, r_j: f64) f64 {
    const rirj = r_i * r_j;
    return @sqrt(r2 + rirj * @exp(-r2 / (4.0 * rirj)));
}

fn validateInputs(
    x: []const f64,
    y: []const f64,
    z: []const f64,
    charges: []const f64,
    radii: []const f64,
    scales: []const f64,
    opts: Options,
) Error!f64 {
    const n = x.len;
    if (n == 0 or y.len != n or z.len != n or charges.len != n or radii.len != n or scales.len != n) {
        return error.EmptySystem;
    }
    if (!(opts.eps_in > 0.0) or !(opts.eps_out > 0.0)) return error.InvalidDielectric;
    if (opts.salt_molar < 0.0) return error.InvalidSalt;
    for (radii) |r| {
        if (!std.math.isFinite(r) or !(r > opts.offset)) return error.InvalidRadius;
    }
    const kappa = opts.kappa_override orelse debyeHuckelKappa(opts.salt_molar, opts.eps_out, opts.temperature_k);
    if (kappa < 0.0 or !std.math.isFinite(kappa)) return error.InvalidSalt;
    return kappa;
}

/// Evaluate OBC2 GB + vacuum Coulomb (+ optional SASA via `zsasa`) energy and forces.
/// Pass an optional pre-initialized `gpu_ctx` to reuse compiled Metal/CUDA shaders across calls.
pub fn evaluate(
    allocator: Allocator,
    x: []const f64,
    y: []const f64,
    z: []const f64,
    charges: []const f64,
    radii: []const f64,
    scales: []const f64,
    opts: Options,
    gpu_ctx: ?GpuContext,
) !Result {
    const kappa = try validateInputs(x, y, z, charges, radii, scales, opts);
    const n = x.len;

    const born = try allocator.alloc(f64, n);
    errdefer allocator.free(born);

    var fx: ?[]f64 = null;
    var fy: ?[]f64 = null;
    var fz: ?[]f64 = null;
    errdefer {
        if (fx) |a| allocator.free(a);
        if (fy) |a| allocator.free(a);
        if (fz) |a| allocator.free(a);
    }
    if (opts.want_forces) {
        fx = try allocator.alloc(f64, n);
        fy = try allocator.alloc(f64, n);
        fz = try allocator.alloc(f64, n);
        @memset(fx.?, 0.0);
        @memset(fy.?, 0.0);
        @memset(fz.?, 0.0);
    }

    const want_metal = switch (opts.device) {
        .cpu, .cuda => false,
        .metal => true,
        .auto => metal.enabled and n >= AUTO_METAL_MIN_ATOMS,
    };
    const want_cuda = switch (opts.device) {
        .cpu, .metal => false,
        .cuda => true,
        .auto => !want_metal and cuda.enabled and n >= AUTO_CUDA_MIN_ATOMS,
    };

    var e_coul: f64 = 0.0;
    var e_gb: f64 = 0.0;
    var gpu_time_us: f64 = 0.0;
    var device_used: []const u8 = "cpu";

    if (want_metal) {
        var owned_ctx: ?metal.Obc2Context = null;
        defer if (owned_ctx) |*c| c.deinit();

        var diag: metal.Diag = .{};
        const ctx_ptr: ?*metal.Obc2Context = if (gpu_ctx) |gc| switch (gc) {
            .metal => |c| c,
            .cuda => null,
        } else blk: {
            owned_ctx = metal.Obc2Context.init(&diag) catch |err| {
                if (opts.device == .metal) return err;
                break :blk null;
            };
            break :blk if (owned_ctx) |*c| c else null;
        };

        if (ctx_ptr) |ctx| {
            const gres = try ctx.evaluate(
                x,
                y,
                z,
                charges,
                radii,
                scales,
                opts.offset,
                opts.alpha,
                opts.beta,
                opts.gamma,
                COULOMB_KCAL_MOL_A,
                opts.eps_in,
                opts.eps_out,
                kappa,
                born,
                fx,
                fy,
                fz,
                &diag,
            );
            e_gb = gres.e_gb;
            e_coul = gres.e_coul;
            gpu_time_us = gres.gpu_time_us;
            device_used = "metal";
        } else {
            try evaluateCpu(allocator, x, y, z, charges, radii, scales, opts, kappa, born, fx, fy, fz, &e_coul, &e_gb);
        }
    } else if (want_cuda) {
        var owned_ctx: ?cuda.Obc2Context = null;
        defer if (owned_ctx) |*c| c.deinit();

        var diag: cuda.Diag = .{};
        const ctx_ptr: ?*cuda.Obc2Context = if (gpu_ctx) |gc| switch (gc) {
            .cuda => |c| c,
            .metal => null,
        } else blk: {
            owned_ctx = cuda.Obc2Context.init(&diag) catch |err| {
                if (opts.device == .cuda) return err;
                break :blk null;
            };
            break :blk if (owned_ctx) |*c| c else null;
        };

        if (ctx_ptr) |ctx| {
            const gres = try ctx.evaluate(
                x,
                y,
                z,
                charges,
                radii,
                scales,
                opts.offset,
                opts.alpha,
                opts.beta,
                opts.gamma,
                COULOMB_KCAL_MOL_A,
                opts.eps_in,
                opts.eps_out,
                kappa,
                born,
                fx,
                fy,
                fz,
                &diag,
            );
            e_gb = gres.e_gb;
            e_coul = gres.e_coul;
            gpu_time_us = gres.gpu_time_us;
            device_used = "cuda";
        } else {
            try evaluateCpu(allocator, x, y, z, charges, radii, scales, opts, kappa, born, fx, fy, fz, &e_coul, &e_gb);
        }
    } else {
        try evaluateCpu(allocator, x, y, z, charges, radii, scales, opts, kappa, born, fx, fy, fz, &e_coul, &e_gb);
    }

    var sasa_total: f64 = 0.0;
    var e_np: f64 = 0.0;
    if (opts.compute_sasa) {
        const radii_mut = try allocator.alloc(f64, n);
        defer allocator.free(radii_mut);
        @memcpy(radii_mut, radii);

        const input: zsasa.types.AtomInput = .{
            .x = x,
            .y = y,
            .z = z,
            .r = radii_mut,
            .allocator = allocator,
        };
        const cfg: zsasa.types.Config = .{
            .n_points = opts.sasa_points,
            .probe_radius = opts.probe_radius,
        };
        var sr = if (n >= 256)
            try zsasa.shrake_rupley.calculateSasaParallel(allocator, input, cfg, 0)
        else
            try zsasa.shrake_rupley.calculateSasa(allocator, input, cfg);
        defer sr.deinit();
        sasa_total = sr.total_area;
        e_np = opts.gamma_sa * sasa_total + opts.sa_offset;
    }

    return .{
        .allocator = allocator,
        .n_atoms = n,
        .e_coul = e_coul,
        .e_gb = e_gb,
        .e_np = e_np,
        .e_total = e_coul + e_gb + e_np,
        .sasa_total = sasa_total,
        .kappa = kappa,
        .device_used = device_used,
        .gpu_time_us = gpu_time_us,
        .born_radii = born,
        .fx = fx,
        .fy = fy,
        .fz = fz,
    };
}

fn evaluateCpu(
    allocator: Allocator,
    x: []const f64,
    y: []const f64,
    z: []const f64,
    charges: []const f64,
    radii: []const f64,
    scales: []const f64,
    opts: Options,
    kappa: f64,
    born: []f64,
    fx: ?[]f64,
    fy: ?[]f64,
    fz: ?[]f64,
    e_coul_out: *f64,
    e_gb_out: *f64,
) !void {
    const n = x.len;
    const rho = try allocator.alloc(f64, n);
    defer allocator.free(rho);
    const scaled = try allocator.alloc(f64, n);
    defer allocator.free(scaled);
    const dr_di = try allocator.alloc(f64, n);
    defer allocator.free(dr_di);
    const psi_adj = try allocator.alloc(f64, n);
    defer allocator.free(psi_adj);

    for (0..n) |i| {
        rho[i] = radii[i] - opts.offset;
        scaled[i] = scales[i] * rho[i];
    }

    // Pass 1: HCT overlap integral -> OBC2 Born radii and dR_i/dI_i
    for (0..n) |i| {
        const xi = x[i];
        const yi = y[i];
        const zi = z[i];
        const rho_i = rho[i];
        var i_sum: f64 = 0.0;
        for (0..n) |j| {
            if (i == j) continue;
            const dx = xi - x[j];
            const dy = yi - y[j];
            const dz = zi - z[j];
            const r2 = dx * dx + dy * dy + dz * dz;
            const r = @sqrt(r2);
            i_sum += hctIntegral(r, r2, rho_i, scaled[j]);
        }
        const r_i = radii[i];
        const psi = rho_i * i_sum;
        const psi2 = psi * psi;
        const phi = opts.alpha * psi - opts.beta * psi2 + opts.gamma * psi2 * psi;
        const t_val = std.math.tanh(phi);
        const inv_r = (1.0 / rho_i) - (t_val / r_i);
        const r_born = 1.0 / inv_r;
        const dphi = opts.alpha - 2.0 * opts.beta * psi + 3.0 * opts.gamma * psi2;
        born[i] = r_born;
        dr_di[i] = (r_born * r_born * rho_i / r_i) * (1.0 - t_val * t_val) * dphi;
    }

    const inv_eps_in = 1.0 / opts.eps_in;
    const inv_eps_out = 1.0 / opts.eps_out;
    const has_salt = kappa > 0.0;
    const want_f = fx != null and fy != null and fz != null;

    var e_coul: f64 = 0.0;
    var e_gb: f64 = 0.0;
    @memset(psi_adj, 0.0);

    // Pass 2: GB self + pairwise energy, Coulomb energy, direct forces, and B_i = dE_GB/dR_i
    for (0..n) |i| {
        const qi = charges[i];
        const ri_b = born[i];
        const exp_kf_ii = if (has_salt) @exp(-kappa * ri_b) else 1.0;
        const tau_ii = inv_eps_in - exp_kf_ii * inv_eps_out;
        const qq_ke_ii = COULOMB_KCAL_MOL_A * qi * qi;
        e_gb += -0.5 * qq_ke_ii * tau_ii / ri_b;
        const dg_df_ii = (kappa * inv_eps_out * exp_kf_ii * ri_b - tau_ii) / (ri_b * ri_b);
        var b_i = -0.5 * qq_ke_ii * dg_df_ii;

        const xi = x[i];
        const yi = y[i];
        const zi = z[i];

        for (i + 1..n) |j| {
            const dx = xi - x[j];
            const dy = yi - y[j];
            const dz = zi - z[j];
            const r2 = dx * dx + dy * dy + dz * dz;
            const qq_ke = COULOMB_KCAL_MOL_A * qi * charges[j];

            if (r2 > 1.0e-24) {
                const inv_r = 1.0 / @sqrt(r2);
                e_coul += qq_ke * inv_eps_in * inv_r;
                if (want_f) {
                    const fc = qq_ke * inv_eps_in * inv_r * inv_r * inv_r;
                    fx.?[i] += fc * dx;
                    fy.?[i] += fc * dy;
                    fz.?[i] += fc * dz;
                    fx.?[j] -= fc * dx;
                    fy.?[j] -= fc * dy;
                    fz.?[j] -= fc * dz;
                }
            }

            const rj_b = born[j];
            const rirj = ri_b * rj_b;
            const d_arg = r2 / (4.0 * rirj);
            const exp_neg_d = @exp(-d_arg);
            const f2 = r2 + rirj * exp_neg_d;
            const f_gb_val = @sqrt(f2);
            const inv_f = 1.0 / f_gb_val;
            const exp_kf = if (has_salt) @exp(-kappa * f_gb_val) else 1.0;
            const tau = inv_eps_in - exp_kf * inv_eps_out;

            // Factor of 1.0 combines symmetric pairs (i, j) and (j, i).
            e_gb += -qq_ke * tau * inv_f;

            const dg_df = (kappa * inv_eps_out * exp_kf * f_gb_val - tau) / f2;
            const coeff = -qq_ke * dg_df;
            const half_inv_f_ed = 0.5 * inv_f * exp_neg_d * (1.0 + d_arg);
            b_i += coeff * rj_b * half_inv_f_ed;
            psi_adj[j] += coeff * ri_b * half_inv_f_ed;

            if (want_f) {
                const fg = -coeff * inv_f * (1.0 - 0.25 * exp_neg_d);
                fx.?[i] += fg * dx;
                fy.?[i] += fg * dy;
                fz.?[i] += fg * dz;
                fx.?[j] -= fg * dx;
                fy.?[j] -= fg * dy;
                fz.?[j] -= fg * dz;
            }
        }
        psi_adj[i] += b_i;
    }

    for (0..n) |i| {
        psi_adj[i] *= dr_di[i];
    }

    // Pass 3: Born-radius chain-rule forces
    if (want_f) {
        for (0..n) |i| {
            const xi = x[i];
            const yi = y[i];
            const zi = z[i];
            const rho_i = rho[i];
            const s_i = scaled[i];
            const adj_i = psi_adj[i];
            for (i + 1..n) |j| {
                const dx = xi - x[j];
                const dy = yi - y[j];
                const dz = zi - z[j];
                const r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= 1.0e-24) continue;
                const r = @sqrt(r2);
                const di_dr = hctIntegralDeriv(r, r2, rho_i, scaled[j]);
                const dj_dr = hctIntegralDeriv(r, r2, rho[j], s_i);
                const term = adj_i * di_dr + psi_adj[j] * dj_dr;
                if (term != 0.0) {
                    const sc = -term / r;
                    fx.?[i] += sc * dx;
                    fy.?[i] += sc * dy;
                    fz.?[i] += sc * dz;
                    fx.?[j] -= sc * dx;
                    fy.?[j] -= sc * dy;
                    fz.?[j] -= sc * dz;
                }
            }
        }
    }

    e_coul_out.* = e_coul;
    e_gb_out.* = e_gb;
}

/// Thermodynamic end-state MM/GBSA binding energy: ΔG_bind = E_complex - E_receptor - E_ligand.
pub fn computeBinding(
    complex_res: Result,
    receptor_res: Result,
    ligand_res: Result,
) BindResult {
    return .{
        .complex = complex_res,
        .receptor = receptor_res,
        .ligand = ligand_res,
        .de_coul = complex_res.e_coul - receptor_res.e_coul - ligand_res.e_coul,
        .de_gb = complex_res.e_gb - receptor_res.e_gb - ligand_res.e_gb,
        .de_np = complex_res.e_np - receptor_res.e_np - ligand_res.e_np,
        .dg_bind = complex_res.e_total - receptor_res.e_total - ligand_res.e_total,
        .dsasa = complex_res.sasa_total - receptor_res.sasa_total - ligand_res.sasa_total,
    };
}

test "OBC2 Born radii satisfy R_i >= rho_i and match single-ion limit" {
    const x = [_]f64{0.0};
    const y = [_]f64{0.0};
    const z = [_]f64{0.0};
    const q = [_]f64{1.0};
    const r = [_]f64{1.5};
    const s = [_]f64{0.85};

    var res = try evaluate(std.testing.allocator, &x, &y, &z, &q, &r, &s, .{ .compute_sasa = false, .device = .cpu }, null);
    defer res.deinit();

    const rho = r[0] - OBC2_OFFSET;
    try std.testing.expectApproxEqAbs(rho, res.born_radii[0], 1e-12);
    const expected_gb = -0.5 * COULOMB_KCAL_MOL_A * (1.0 / 1.0 - 1.0 / 78.5) / rho;
    try std.testing.expectApproxEqAbs(expected_gb, res.e_gb, 1e-10);
    try std.testing.expectEqual(@as(f64, 0.0), res.e_coul);
}

test "OBC2 analytical forces match central finite differences and conserve momentum" {
    const x = [_]f64{ 0.0, 1.45, 2.50, 1.80, -0.90 };
    const y = [_]f64{ 0.0, 0.20, -0.80, 1.90, 1.10 };
    const z = [_]f64{ 0.0, 0.10, 0.90, -0.40, 0.70 };
    const q = [_]f64{ -0.42, 0.27, 0.59, -0.57, 0.13 };
    const r = [_]f64{ 1.55, 1.30, 1.70, 1.50, 1.80 };
    const s = [_]f64{ 0.79, 0.85, 0.72, 0.85, 0.96 };

    const opts: Options = .{ .compute_sasa = false, .want_forces = true, .salt_molar = 0.15, .device = .cpu };
    var res = try evaluate(std.testing.allocator, &x, &y, &z, &q, &r, &s, opts, null);
    defer res.deinit();

    var sum_fx: f64 = 0.0;
    var sum_fy: f64 = 0.0;
    var sum_fz: f64 = 0.0;
    for (0..x.len) |i| {
        sum_fx += res.fx.?[i];
        sum_fy += res.fy.?[i];
        sum_fz += res.fz.?[i];
        try std.testing.expect(res.born_radii[i] >= r[i] - OBC2_OFFSET);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), sum_fx, 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), sum_fy, 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), sum_fz, 1e-10);

    const h: f64 = 1e-6;
    var xp = x;
    var yp = y;
    var zp = z;
    for (0..x.len) |i| {
        for (0..3) |axis| {
            const orig = switch (axis) {
                0 => xp[i],
                1 => yp[i],
                else => zp[i],
            };
            switch (axis) {
                0 => xp[i] = orig + h,
                1 => yp[i] = orig + h,
                else => zp[i] = orig + h,
            }
            var ep = try evaluate(std.testing.allocator, &xp, &yp, &zp, &q, &r, &s, .{ .compute_sasa = false, .salt_molar = 0.15, .device = .cpu }, null);
            defer ep.deinit();
            switch (axis) {
                0 => xp[i] = orig - h,
                1 => yp[i] = orig - h,
                else => zp[i] = orig - h,
            }
            var em = try evaluate(std.testing.allocator, &xp, &yp, &zp, &q, &r, &s, .{ .compute_sasa = false, .salt_molar = 0.15, .device = .cpu }, null);
            defer em.deinit();
            switch (axis) {
                0 => xp[i] = orig,
                1 => yp[i] = orig,
                else => zp[i] = orig,
            }
            const fd = -(ep.e_total - em.e_total) / (2.0 * h);
            const an = switch (axis) {
                0 => res.fx.?[i],
                1 => res.fy.?[i],
                else => res.fz.?[i],
            };
            try std.testing.expectApproxEqAbs(fd, an, 1e-5);
        }
    }
}

test "OBC2 HCT derivative matches finite difference including engulfed regime" {
    const cases = [_]struct { r: f64, rho_i: f64, s_j: f64 }{
        .{ .r = 1.5, .rho_i = 1.2, .s_j = 1.4 }, // partial overlap (L = rho_i)
        .{ .r = 2.6, .rho_i = 1.1, .s_j = 1.3 }, // partial overlap (L = r - s_j)
        .{ .r = 0.3, .rho_i = 1.0, .s_j = 1.8 }, // engulfed (r + rho_i < s_j)
    };
    const h: f64 = 1e-7;
    for (cases) |c| {
        const an = hctIntegralDeriv(c.r, c.r * c.r, c.rho_i, c.s_j);
        const rp = c.r + h;
        const rm = c.r - h;
        const fd = (hctIntegral(rp, rp * rp, c.rho_i, c.s_j) - hctIntegral(rm, rm * rm, c.rho_i, c.s_j)) / (2.0 * h);
        try std.testing.expectApproxEqAbs(fd, an, 1e-6);
    }
}

test "OBC2 Metal GPU matches CPU FP64 when available" {
    if (comptime !metal.enabled) return error.SkipZigTest;
    const x = [_]f64{ 0.0, 1.45, 2.50, 1.80, -0.90, 3.10, -1.70, 0.40 };
    const y = [_]f64{ 0.0, 0.20, -0.80, 1.90, 1.10, 0.50, -1.20, 2.30 };
    const z = [_]f64{ 0.0, 0.10, 0.90, -0.40, 0.70, -1.10, 0.30, 1.50 };
    const q = [_]f64{ -0.42, 0.27, 0.59, -0.57, 0.13, -0.35, 0.45, -0.10 };
    const r = [_]f64{ 1.55, 1.30, 1.70, 1.50, 1.80, 1.55, 1.20, 1.70 };
    const s = [_]f64{ 0.79, 0.85, 0.72, 0.85, 0.96, 0.79, 0.85, 0.72 };

    var cpu = try evaluate(std.testing.allocator, &x, &y, &z, &q, &r, &s, .{ .compute_sasa = false, .want_forces = true, .salt_molar = 0.15, .device = .cpu }, null);
    defer cpu.deinit();

    var gpu = evaluate(std.testing.allocator, &x, &y, &z, &q, &r, &s, .{ .compute_sasa = false, .want_forces = true, .salt_molar = 0.15, .device = .metal }, null) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer gpu.deinit();

    const rel_gb = @abs(gpu.e_gb - cpu.e_gb) / @max(@abs(cpu.e_gb), 1.0);
    const rel_cl = @abs(gpu.e_coul - cpu.e_coul) / @max(@abs(cpu.e_coul), 1.0);
    try std.testing.expect(rel_gb < 1e-4);
    try std.testing.expect(rel_cl < 1e-4);

    for (0..x.len) |i| {
        try std.testing.expectApproxEqAbs(cpu.born_radii[i], gpu.born_radii[i], 1e-4);
        try std.testing.expectApproxEqAbs(cpu.fx.?[i], gpu.fx.?[i], 1e-3);
        try std.testing.expectApproxEqAbs(cpu.fy.?[i], gpu.fy.?[i], 1e-3);
        try std.testing.expectApproxEqAbs(cpu.fz.?[i], gpu.fz.?[i], 1e-3);
    }
}

test "OBC2 CUDA GPU matches CPU FP64 when available" {
    if (comptime !cuda.enabled) return error.SkipZigTest;
    const x = [_]f64{ 0.0, 1.45, 2.50, 1.80, -0.90, 3.10, -1.70, 0.40 };
    const y = [_]f64{ 0.0, 0.20, -0.80, 1.90, 1.10, 0.50, -1.20, 2.30 };
    const z = [_]f64{ 0.0, 0.10, 0.90, -0.40, 0.70, -1.10, 0.30, 1.50 };
    const q = [_]f64{ -0.42, 0.27, 0.59, -0.57, 0.13, -0.35, 0.45, -0.10 };
    const r = [_]f64{ 1.55, 1.30, 1.70, 1.50, 1.80, 1.55, 1.20, 1.70 };
    const s = [_]f64{ 0.79, 0.85, 0.72, 0.85, 0.96, 0.79, 0.85, 0.72 };

    var cpu = try evaluate(std.testing.allocator, &x, &y, &z, &q, &r, &s, .{ .compute_sasa = false, .want_forces = true, .salt_molar = 0.15, .device = .cpu }, null);
    defer cpu.deinit();

    var gpu = evaluate(std.testing.allocator, &x, &y, &z, &q, &r, &s, .{ .compute_sasa = false, .want_forces = true, .salt_molar = 0.15, .device = .cuda }, null) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer gpu.deinit();

    const rel_gb = @abs(gpu.e_gb - cpu.e_gb) / @max(@abs(cpu.e_gb), 1.0);
    const rel_cl = @abs(gpu.e_coul - cpu.e_coul) / @max(@abs(cpu.e_coul), 1.0);
    try std.testing.expect(rel_gb < 1e-4);
    try std.testing.expect(rel_cl < 1e-4);

    for (0..x.len) |i| {
        try std.testing.expectApproxEqAbs(cpu.born_radii[i], gpu.born_radii[i], 1e-4);
        try std.testing.expectApproxEqAbs(cpu.fx.?[i], gpu.fx.?[i], 1e-3);
        try std.testing.expectApproxEqAbs(cpu.fy.?[i], gpu.fy.?[i], 1e-3);
        try std.testing.expectApproxEqAbs(cpu.fz.?[i], gpu.fz.?[i], 1e-3);
    }
}
