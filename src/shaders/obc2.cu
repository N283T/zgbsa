// OBC2 Generalized Born + HCT pairwise descreening + analytical forces (CUDA).
// Ported 1:1 from src/shaders/obc2.metal.

#define TILE_SIZE 128

struct Obc2Params {
    unsigned int n_atoms;
    unsigned int want_forces;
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

__device__ __forceinline__ void neumaier_add(float &sum, float &comp, float value) {
    float t = sum + value;
    if (fabsf(sum) >= fabsf(value)) {
        comp += (sum - t) + value;
    } else {
        comp += (value - t) + sum;
    }
    sum = t;
}

__device__ __forceinline__ float hct_integral(float r, float r2, float rho_i, float s_j) {
    if (r2 <= 1.0e-16f) {
        return (s_j > rho_i) ? (1.0f / rho_i - 1.0f / s_j) : 0.0f;
    }
    if (r >= rho_i + s_j || r + s_j <= rho_i) {
        return 0.0f;
    }
    float l_val = fmaxf(rho_i, fabsf(r - s_j));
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
            + 0.5f * r_inv * logf(u / l)
            + 0.25f * s_j * s_j * r_inv * (l2 - u2);
    float val = 0.5f * h;
    if (r + rho_i < s_j) {
        val += (1.0f / rho_i) - l;
    }
    return val;
}

__device__ __forceinline__ float hct_dI_dr(float r, float r2, float rho_i, float s_j) {
    if (r2 <= 1.0e-16f) {
        return 0.0f;
    }
    if (r >= rho_i + s_j || r + s_j <= rho_i) {
        return 0.0f;
    }
    float l_val = fmaxf(rho_i, fabsf(r - s_j));
    float u_val = r + s_j;
    if (l_val >= u_val) {
        return 0.0f;
    }
    float l = 1.0f / l_val;
    float u = 1.0f / u_val;
    float l2 = l * l;
    float u2 = u * u;
    float r_inv2 = 1.0f / r2;
    return 0.5f * (0.25f * (1.0f + s_j * s_j * r_inv2) * (u2 - l2) + 0.5f * r_inv2 * logf(u_val / l_val));
}

extern "C" __global__ void obc2_born_radii(
    const float4 *__restrict__ pos_rho,
    const float  *__restrict__ radii,
    const float  *__restrict__ scaled,
    float        *__restrict__ born_r,
    float        *__restrict__ dr_di,
    Obc2Params p
) {
    __shared__ float4 tile_pos_s[TILE_SIZE];

    const unsigned int lid = threadIdx.x;
    const unsigned int tid = blockIdx.x * blockDim.x + lid;
    const unsigned int n = p.n_atoms;
    const bool active = tid < n;
    const float4 self_pr = active ? pos_rho[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float xi = self_pr.x;
    const float yi = self_pr.y;
    const float zi = self_pr.z;
    const float rho_i = self_pr.w;

    float i_sum = 0.0f;
    float i_comp = 0.0f;

    const unsigned int n_tiles = (n + TILE_SIZE - 1u) / TILE_SIZE;
    for (unsigned int t = 0; t < n_tiles; ++t) {
        const unsigned int j = t * TILE_SIZE + lid;
        if (j < n) {
            float4 prj = pos_rho[j];
            tile_pos_s[lid] = make_float4(prj.x, prj.y, prj.z, scaled[j]);
        } else {
            tile_pos_s[lid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        if (active) {
            const unsigned int base = t * TILE_SIZE;
            const unsigned int rem = n - base;
            const unsigned int limit = (rem < TILE_SIZE) ? rem : TILE_SIZE;
            for (unsigned int k = 0; k < limit; ++k) {
                const unsigned int gj = base + k;
                if (gj == tid) continue;
                const float4 pj = tile_pos_s[k];
                const float dx = xi - pj.x;
                const float dy = yi - pj.y;
                const float dz = zi - pj.z;
                const float r2 = dx * dx + dy * dy + dz * dz;
                const float r = sqrtf(r2);
                const float hij = hct_integral(r, r2, rho_i, pj.w);
                if (hij != 0.0f) {
                    neumaier_add(i_sum, i_comp, hij);
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;

    const float i_total = i_sum + i_comp;
    const float r_i = radii[tid];
    const float psi = rho_i * i_total;
    const float psi2 = psi * psi;
    const float phi = p.alpha * psi - p.beta * psi2 + p.gamma * psi2 * psi;
    const float t_val = tanhf(phi);
    const float inv_R = (1.0f / rho_i) - (t_val / r_i);
    const float R_i = 1.0f / inv_R;
    const float dphi_dpsi = p.alpha - 2.0f * p.beta * psi + 3.0f * p.gamma * psi2;
    const float dR_dI = (R_i * R_i * rho_i / r_i) * (1.0f - t_val * t_val) * dphi_dpsi;

    born_r[tid] = R_i;
    dr_di[tid] = dR_dI;
}

extern "C" __global__ void obc2_energy_and_adjoint(
    const float4 *__restrict__ pos_q,
    const float  *__restrict__ born_r,
    const float  *__restrict__ dr_di,
    float        *__restrict__ e_gb_out,
    float        *__restrict__ e_cl_out,
    float        *__restrict__ psi_adj,
    float4       *__restrict__ forces,
    Obc2Params p
) {
    __shared__ float4 tile_pos_q[TILE_SIZE];
    __shared__ float  tile_R[TILE_SIZE];

    const unsigned int lid = threadIdx.x;
    const unsigned int tid = blockIdx.x * blockDim.x + lid;
    const unsigned int n = p.n_atoms;
    const bool active = tid < n;
    const float4 self_pq = active ? pos_q[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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

    if (active) {
        const float exp_kf = has_salt ? expf(-kappa * Ri) : 1.0f;
        const float tau_ii = inv_ein - exp_kf * inv_eout;
        const float qq_ke = ke * qi * qi;
        neumaier_add(e_gb_sum, e_gb_comp, -0.5f * qq_ke * tau_ii / Ri);
        const float dg_df_ii = (kappa * inv_eout * exp_kf * Ri - tau_ii) / (Ri * Ri);
        neumaier_add(b_sum, b_comp, -0.5f * qq_ke * dg_df_ii);
    }

    const unsigned int n_tiles = (n + TILE_SIZE - 1u) / TILE_SIZE;
    for (unsigned int t = 0; t < n_tiles; ++t) {
        const unsigned int j = t * TILE_SIZE + lid;
        if (j < n) {
            tile_pos_q[lid] = pos_q[j];
            tile_R[lid] = born_r[j];
        } else {
            tile_pos_q[lid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            tile_R[lid] = 1.0f;
        }
        __syncthreads();

        if (active) {
            const unsigned int base = t * TILE_SIZE;
            const unsigned int rem = n - base;
            const unsigned int limit = (rem < TILE_SIZE) ? rem : TILE_SIZE;
            for (unsigned int k = 0; k < limit; ++k) {
                const unsigned int gj = base + k;
                if (gj == tid) continue;
                const float4 pqj = tile_pos_q[k];
                const float Rj = tile_R[k];
                const float dx = xi - pqj.x;
                const float dy = yi - pqj.y;
                const float dz = zi - pqj.z;
                const float r2 = dx * dx + dy * dy + dz * dz;
                const float qq_ke = ke * qi * pqj.w;

                if (r2 > 1.0e-16f) {
                    const float inv_r = 1.0f / sqrtf(r2);
                    const float e_c = 0.5f * qq_ke * inv_ein * inv_r;
                    neumaier_add(e_cl_sum, e_cl_comp, e_c);
                    if (want_f) {
                        const float fc = qq_ke * inv_ein * inv_r * inv_r * inv_r;
                        neumaier_add(fx_sum, fx_comp, fc * dx);
                        neumaier_add(fy_sum, fy_comp, fc * dy);
                        neumaier_add(fz_sum, fz_comp, fc * dz);
                    }
                }

                const float rirj = Ri * Rj;
                const float d_arg = r2 / (4.0f * rirj);
                const float exp_neg_d = expf(-d_arg);
                const float f2 = r2 + rirj * exp_neg_d;
                const float f_gb = sqrtf(f2);
                const float inv_f = 1.0f / f_gb;
                const float exp_kf = has_salt ? expf(-kappa * f_gb) : 1.0f;
                const float tau = inv_ein - exp_kf * inv_eout;

                neumaier_add(e_gb_sum, e_gb_comp, -0.5f * qq_ke * tau * inv_f);

                const float dg_df = (kappa * inv_eout * exp_kf * f_gb - tau) / f2;
                const float coeff = -qq_ke * dg_df;
                const float df_dRi = 0.5f * inv_f * Rj * exp_neg_d * (1.0f + d_arg);
                neumaier_add(b_sum, b_comp, coeff * df_dRi);

                if (want_f) {
                    const float fg = -coeff * inv_f * (1.0f - 0.25f * exp_neg_d);
                    neumaier_add(fx_sum, fx_comp, fg * dx);
                    neumaier_add(fy_sum, fy_comp, fg * dy);
                    neumaier_add(fz_sum, fz_comp, fg * dz);
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;

    e_gb_out[tid] = e_gb_sum + e_gb_comp;
    e_cl_out[tid] = e_cl_sum + e_cl_comp;
    psi_adj[tid] = (b_sum + b_comp) * dr_di[tid];
    if (want_f) {
        forces[tid] = make_float4(fx_sum + fx_comp, fy_sum + fy_comp, fz_sum + fz_comp, 0.0f);
    }
}

extern "C" __global__ void obc2_born_radius_forces(
    const float4 *__restrict__ pos_rho,
    const float  *__restrict__ scaled,
    const float  *__restrict__ psi_adj,
    float4       *__restrict__ forces,
    Obc2Params p
) {
    __shared__ float4 tile_pos_rho[TILE_SIZE];
    __shared__ float  tile_s[TILE_SIZE];
    __shared__ float  tile_adj[TILE_SIZE];

    const unsigned int lid = threadIdx.x;
    const unsigned int tid = blockIdx.x * blockDim.x + lid;
    const unsigned int n = p.n_atoms;
    const bool active = tid < n;
    const float4 self_pr = active ? pos_rho[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float xi = self_pr.x;
    const float yi = self_pr.y;
    const float zi = self_pr.z;
    const float rho_i = self_pr.w;
    const float s_i = active ? scaled[tid] : 1.0f;
    const float adj_i = active ? psi_adj[tid] : 0.0f;

    float fx_sum = 0.0f, fx_comp = 0.0f;
    float fy_sum = 0.0f, fy_comp = 0.0f;
    float fz_sum = 0.0f, fz_comp = 0.0f;

    const unsigned int n_tiles = (n + TILE_SIZE - 1u) / TILE_SIZE;
    for (unsigned int t = 0; t < n_tiles; ++t) {
        const unsigned int j = t * TILE_SIZE + lid;
        if (j < n) {
            tile_pos_rho[lid] = pos_rho[j];
            tile_s[lid] = scaled[j];
            tile_adj[lid] = psi_adj[j];
        } else {
            tile_pos_rho[lid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            tile_s[lid] = 0.0f;
            tile_adj[lid] = 0.0f;
        }
        __syncthreads();

        if (active) {
            const unsigned int base = t * TILE_SIZE;
            const unsigned int rem = n - base;
            const unsigned int limit = (rem < TILE_SIZE) ? rem : TILE_SIZE;
            for (unsigned int k = 0; k < limit; ++k) {
                const unsigned int gj = base + k;
                if (gj == tid) continue;
                const float4 prj = tile_pos_rho[k];
                const float dx = xi - prj.x;
                const float dy = yi - prj.y;
                const float dz = zi - prj.z;
                const float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= 1.0e-16f) continue;
                const float r = sqrtf(r2);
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
        __syncthreads();
    }

    if (!active) return;

    float4 f = forces[tid];
    forces[tid] = make_float4(
        f.x + (fx_sum + fx_comp),
        f.y + (fy_sum + fy_comp),
        f.z + (fz_sum + fz_comp),
        0.0f
    );
}
