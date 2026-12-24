#include <metal_stdlib>
using namespace metal;

constant uint TILE_SIZE = 128;

struct Obc2Params {
    uint n_atoms;
    uint want_forces;
    float alpha;
    float beta;
    float gamma;
    float coulomb_const;
    float inv_eps_in;
    float inv_eps_out;
    float kappa;
    float _pad0;
    float _pad1;
    float _pad2;
};

static inline void neumaier_add(thread float &sum, thread float &comp, float value) {
    float t = sum + value;
    if (fabs(sum) >= fabs(value)) {
        comp += (sum - t) + value;
    } else {
        comp += (value - t) + sum;
    }
    sum = t;
}

static inline float hct_integral(float r, float r2, float rho_i, float s_j) {
    if (r2 <= 1.0e-16f) {
        return (s_j > rho_i) ? (1.0f / rho_i - 1.0f / s_j) : 0.0f;
    }
    if (r >= rho_i + s_j || r + s_j <= rho_i) {
        return 0.0f;
    }
    float l_val = max(rho_i, fabs(r - s_j));
    float u_val = r + s_j;
    if (l_val >= u_val) {
        return 0.0f;
    }
    float r_inv = 1.0f / r;
    float l = 1.0f / l_val;
    float u = 1.0f / u_val;
    float l2 = l * l;
    float u2 = u * u;
    float h = (l - u)
            + 0.25f * r * (u2 - l2)
            + 0.5f * r_inv * log(u / l)
            + 0.25f * s_j * s_j * r_inv * (l2 - u2);
    float val = 0.5f * h;
    if (r + rho_i < s_j) {
        val += (1.0f / rho_i) - l;
    }
    return val;
}

static inline float hct_dI_dr(float r, float r2, float rho_i, float s_j) {
    if (r2 <= 1.0e-16f) {
        return 0.0f;
    }
    if (r >= rho_i + s_j || r + s_j <= rho_i) {
        return 0.0f;
    }
    float l_val = max(rho_i, fabs(r - s_j));
    float u_val = r + s_j;
    if (l_val >= u_val) {
        return 0.0f;
    }
    float l = 1.0f / l_val;
    float u = 1.0f / u_val;
    float l2 = l * l;
    float u2 = u * u;
    float r_inv2 = 1.0f / r2;
    return 0.5f * (0.25f * (1.0f + s_j * s_j * r_inv2) * (u2 - l2) + 0.5f * r_inv2 * log(u_val / l_val));
}

kernel void obc2_born_radii(
    device const float4 *pos_rho [[buffer(0)]],   // xyz, rho_i
    device const float  *radii   [[buffer(1)]],   // un-offset r_i
    device const float  *scaled  [[buffer(2)]],   // s_j = scale_j * rho_j
    device float        *born_r  [[buffer(3)]],   // R_i
    device float        *dr_di   [[buffer(4)]],   // dR_i / dI_i
    constant Obc2Params &p       [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float4 tile_pos_s[TILE_SIZE]; // xyz, s_j

    const uint n = p.n_atoms;
    const bool active = tid < n;
    const float4 self_pr = active ? pos_rho[tid] : float4(0.0f);
    const float xi = self_pr.x;
    const float yi = self_pr.y;
    const float zi = self_pr.z;
    const float rho_i = self_pr.w;

    float i_sum = 0.0f;
    float i_comp = 0.0f;

    const uint n_tiles = (n + TILE_SIZE - 1u) / TILE_SIZE;
    for (uint t = 0; t < n_tiles; ++t) {
        const uint j = t * TILE_SIZE + lid;
        if (j < n) {
            float4 prj = pos_rho[j];
            tile_pos_s[lid] = float4(prj.x, prj.y, prj.z, scaled[j]);
        } else {
            tile_pos_s[lid] = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            const uint base = t * TILE_SIZE;
            const uint limit = min(TILE_SIZE, n - base);
            for (uint k = 0; k < limit; ++k) {
                const uint gj = base + k;
                if (gj == tid) continue;
                const float4 pj = tile_pos_s[k];
                const float dx = xi - pj.x;
                const float dy = yi - pj.y;
                const float dz = zi - pj.z;
                const float r2 = dx * dx + dy * dy + dz * dz;
                const float r = sqrt(r2);
                const float hij = hct_integral(r, r2, rho_i, pj.w);
                if (hij != 0.0f) {
                    neumaier_add(i_sum, i_comp, hij);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;

    const float i_total = i_sum + i_comp;
    const float r_i = radii[tid];
    const float psi = rho_i * i_total;
    const float psi2 = psi * psi;
    const float phi = p.alpha * psi - p.beta * psi2 + p.gamma * psi2 * psi;
    const float t_val = tanh(phi);
    const float inv_R = (1.0f / rho_i) - (t_val / r_i);
    const float R_i = 1.0f / inv_R;
    const float dphi_dpsi = p.alpha - 2.0f * p.beta * psi + 3.0f * p.gamma * psi2;
    const float dR_dI = (R_i * R_i * rho_i / r_i) * (1.0f - t_val * t_val) * dphi_dpsi;

    born_r[tid] = R_i;
    dr_di[tid] = dR_dI;
}

kernel void obc2_energy_and_adjoint(
    device const float4 *pos_q    [[buffer(0)]],  // xyz, q_i
    device const float  *born_r   [[buffer(1)]],  // R_i
    device const float  *dr_di    [[buffer(2)]],  // dR_i / dI_i
    device float        *e_gb_out [[buffer(3)]],  // per-atom E_GB
    device float        *e_cl_out [[buffer(4)]],  // per-atom E_coul
    device float        *psi_adj  [[buffer(5)]],  // dE_GB / dI_i
    device float4       *forces   [[buffer(6)]],  // xyz forces (optional)
    constant Obc2Params &p        [[buffer(7)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float4 tile_pos_q[TILE_SIZE];
    threadgroup float  tile_R[TILE_SIZE];

    const uint n = p.n_atoms;
    const bool active = tid < n;
    const float4 self_pq = active ? pos_q[tid] : float4(0.0f);
    const float xi = self_pq.x;
    const float yi = self_pq.y;
    const float zi = self_pq.z;
    const float qi = self_pq.w;
    const float Ri = active ? born_r[tid] : 1.0f;

    const float ke = p.coulomb_const;
    const float inv_ein = p.inv_eps_in;
    const float inv_eout = p.inv_eps_out;
    const float kappa = p.kappa;
    const bool has_salt = kappa > 0.0f;
    const bool want_f = p.want_forces != 0u;

    float e_gb_sum = 0.0f, e_gb_comp = 0.0f;
    float e_cl_sum = 0.0f, e_cl_comp = 0.0f;
    float b_sum = 0.0f, b_comp = 0.0f;
    float fx_sum = 0.0f, fx_comp = 0.0f;
    float fy_sum = 0.0f, fy_comp = 0.0f;
    float fz_sum = 0.0f, fz_comp = 0.0f;

    // Diagonal self-solvation term (i == j)
    if (active) {
        const float exp_kf = has_salt ? exp(-kappa * Ri) : 1.0f;
        const float tau_ii = inv_ein - exp_kf * inv_eout;
        const float qq_ke = ke * qi * qi;
        neumaier_add(e_gb_sum, e_gb_comp, -0.5f * qq_ke * tau_ii / Ri);
        const float dg_df_ii = (kappa * inv_eout * exp_kf * Ri - tau_ii) / (Ri * Ri);
        neumaier_add(b_sum, b_comp, -0.5f * qq_ke * dg_df_ii);
    }

    const uint n_tiles = (n + TILE_SIZE - 1u) / TILE_SIZE;
    for (uint t = 0; t < n_tiles; ++t) {
        const uint j = t * TILE_SIZE + lid;
        if (j < n) {
            tile_pos_q[lid] = pos_q[j];
            tile_R[lid] = born_r[j];
        } else {
            tile_pos_q[lid] = float4(0.0f);
            tile_R[lid] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            const uint base = t * TILE_SIZE;
            const uint limit = min(TILE_SIZE, n - base);
            for (uint k = 0; k < limit; ++k) {
                const uint gj = base + k;
                if (gj == tid) continue;
                const float4 pqj = tile_pos_q[k];
                const float Rj = tile_R[k];
                const float dx = xi - pqj.x;
                const float dy = yi - pqj.y;
                const float dz = zi - pqj.z;
                const float r2 = dx * dx + dy * dy + dz * dz;
                const float qq_ke = ke * qi * pqj.w;

                // Coulomb term
                if (r2 > 1.0e-16f) {
                    const float inv_r = 1.0f / sqrt(r2);
                    const float e_c = 0.5f * qq_ke * inv_ein * inv_r;
                    neumaier_add(e_cl_sum, e_cl_comp, e_c);
                    if (want_f) {
                        const float fc = qq_ke * inv_ein * inv_r * inv_r * inv_r;
                        neumaier_add(fx_sum, fx_comp, fc * dx);
                        neumaier_add(fy_sum, fy_comp, fc * dy);
                        neumaier_add(fz_sum, fz_comp, fc * dz);
                    }
                }

                // GB pair term
                const float rirj = Ri * Rj;
                const float d_arg = r2 / (4.0f * rirj);
                const float exp_neg_d = exp(-d_arg);
                const float f2 = r2 + rirj * exp_neg_d;
                const float f_gb = sqrt(f2);
                const float inv_f = 1.0f / f_gb;
                const float exp_kf = has_salt ? exp(-kappa * f_gb) : 1.0f;
                const float tau = inv_ein - exp_kf * inv_eout;

                neumaier_add(e_gb_sum, e_gb_comp, -0.5f * qq_ke * tau * inv_f);

                const float dg_df = (kappa * inv_eout * exp_kf * f_gb - tau) / f2;
                const float coeff = -qq_ke * dg_df;
                const float df_dRi = 0.5f * inv_f * Rj * exp_neg_d * (1.0f + d_arg);
                neumaier_add(b_sum, b_comp, coeff * df_dRi);

                if (want_f) {
                    // (df/dr) / r = (1 / f_gb) * (1 - 0.25 * exp(-D))
                    const float fg = -coeff * inv_f * (1.0f - 0.25f * exp_neg_d);
                    neumaier_add(fx_sum, fx_comp, fg * dx);
                    neumaier_add(fy_sum, fy_comp, fg * dy);
                    neumaier_add(fz_sum, fz_comp, fg * dz);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;

    e_gb_out[tid] = e_gb_sum + e_gb_comp;
    e_cl_out[tid] = e_cl_sum + e_cl_comp;
    psi_adj[tid] = (b_sum + b_comp) * dr_di[tid];
    if (want_f) {
        forces[tid] = float4(fx_sum + fx_comp, fy_sum + fy_comp, fz_sum + fz_comp, 0.0f);
    }
}

kernel void obc2_born_radius_forces(
    device const float4 *pos_rho [[buffer(0)]],  // xyz, rho_i
    device const float  *scaled  [[buffer(1)]],  // s_j
    device const float  *psi_adj [[buffer(2)]],  // dE_GB / dI_i
    device float4       *forces  [[buffer(3)]],  // in-place accumulate
    constant Obc2Params &p       [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float4 tile_pos_rho[TILE_SIZE];
    threadgroup float  tile_s[TILE_SIZE];
    threadgroup float  tile_adj[TILE_SIZE];

    const uint n = p.n_atoms;
    const bool active = tid < n;
    const float4 self_pr = active ? pos_rho[tid] : float4(0.0f);
    const float xi = self_pr.x;
    const float yi = self_pr.y;
    const float zi = self_pr.z;
    const float rho_i = self_pr.w;
    const float s_i = active ? scaled[tid] : 1.0f;
    const float adj_i = active ? psi_adj[tid] : 0.0f;

    float fx_sum = 0.0f, fx_comp = 0.0f;
    float fy_sum = 0.0f, fy_comp = 0.0f;
    float fz_sum = 0.0f, fz_comp = 0.0f;

    const uint n_tiles = (n + TILE_SIZE - 1u) / TILE_SIZE;
    for (uint t = 0; t < n_tiles; ++t) {
        const uint j = t * TILE_SIZE + lid;
        if (j < n) {
            tile_pos_rho[lid] = pos_rho[j];
            tile_s[lid] = scaled[j];
            tile_adj[lid] = psi_adj[j];
        } else {
            tile_pos_rho[lid] = float4(0.0f);
            tile_s[lid] = 0.0f;
            tile_adj[lid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            const uint base = t * TILE_SIZE;
            const uint limit = min(TILE_SIZE, n - base);
            for (uint k = 0; k < limit; ++k) {
                const uint gj = base + k;
                if (gj == tid) continue;
                const float4 prj = tile_pos_rho[k];
                const float dx = xi - prj.x;
                const float dy = yi - prj.y;
                const float dz = zi - prj.z;
                const float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= 1.0e-16f) continue;
                const float r = sqrt(r2);
                const float di_dr = hct_dI_dr(r, r2, rho_i, tile_s[k]);
                const float dj_dr = hct_dI_dr(r, r2, prj.w, s_i);
                const float term = adj_i * di_dr + tile_adj[k] * dj_dr;
                if (term != 0.0f) {
                    const float sc = -term / r;
                    neumaier_add(fx_sum, fx_comp, sc * dx);
                    neumaier_add(fy_sum, fy_comp, sc * dy);
                    neumaier_add(fz_sum, fz_comp, sc * dz);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;

    float4 f = forces[tid];
    forces[tid] = float4(
        f.x + (fx_sum + fx_comp),
        f.y + (fy_sum + fy_comp),
        f.z + (fz_sum + fz_comp),
        0.0f
    );
}
