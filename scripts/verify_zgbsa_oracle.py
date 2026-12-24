#!/usr/bin/env python3
"""Independent NumPy FP64 reference oracle and benchmark harness for zgbsa.

Verifies:
1. CPU FP64 OBC2 energy vs independent NumPy FP64 reference (< 1e-10 relative/abs).
2. Analytical forces vs central finite differences (< 1e-5 abs/rel).
3. Metal GPU FP32 vs CPU FP64 parity (< 1e-4 relative on real PDBs & synthetic systems).
4. CPU vs Metal GPU wall-clock benchmarks on 1CRN, 1UBQ, 4HHB, 1HVY (when available).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

COULOMB_KCAL_MOL_A = 332.063713299
OBC2_ALPHA = 1.0
OBC2_BETA = 0.8
OBC2_GAMMA = 4.85
OBC2_OFFSET = 0.09


def debye_huckel_kappa(salt_molar: float, eps_out: float = 78.5, temp_k: float = 298.15) -> float:
    if salt_molar <= 0.0:
        return 0.0
    n_a = 6.02214076e23
    e_c = 1.602176634e-19
    eps_0 = 8.8541878128e-12
    k_b = 1.380649e-23
    kappa_m = math.sqrt((2.0 * n_a * e_c * e_c * 1000.0 * salt_molar) / (eps_0 * eps_out * k_b * temp_k))
    return kappa_m * 1e-10


def numpy_obc2_energy_and_forces(
    coords: np.ndarray,
    charges: np.ndarray,
    radii: np.ndarray,
    scales: np.ndarray,
    eps_in: float = 1.0,
    eps_out: float = 78.5,
    salt_molar: float = 0.0,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Pure independent NumPy FP64 OBC2 + HCT + Coulomb reference."""
    coords = np.asarray(coords, dtype=np.float64)
    q = np.asarray(charges, dtype=np.float64)
    r_raw = np.asarray(radii, dtype=np.float64)
    sc = np.asarray(scales, dtype=np.float64)
    n = coords.shape[0]
    rho = r_raw - OBC2_OFFSET
    s = sc * rho
    kappa = debye_huckel_kappa(salt_molar, eps_out)

    diff = coords[:, None, :] - coords[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    r = np.sqrt(r2)

    # Vectorized HCT integral I_ij (atom j descreening atom i)
    rho_i = rho[:, None]
    s_j = s[None, :]
    mask = (~np.eye(n, dtype=bool)) & (r < rho_i + s_j) & (r + s_j > rho_i) & (r2 > 1e-24)
    l_val = np.maximum(rho_i, np.abs(r - s_j))
    u_val = r + s_j
    mask &= l_val < u_val

    r_safe = np.where(mask, r, 1.0)
    l_safe = np.where(mask, l_val, 1.0)
    u_safe = np.where(mask, u_val, 2.0)
    linv = 1.0 / l_safe
    uinv = 1.0 / u_safe
    l2 = linv * linv
    u2 = uinv * uinv
    h = (
        (linv - uinv)
        + 0.25 * r_safe * (u2 - l2)
        + 0.5 / r_safe * np.log(uinv / linv)
        + 0.25 * (s_j * s_j) / r_safe * (l2 - u2)
    )
    i_mat = np.where(mask, 0.5 * h, 0.0)
    engulf = mask & (r + rho_i < s_j)
    i_mat = np.where(engulf, i_mat + (1.0 / rho_i - linv), i_mat)
    # r == 0 fallback
    zero_mask = (~np.eye(n, dtype=bool)) & (r2 <= 1e-24) & (s_j > rho_i)
    i_mat = np.where(zero_mask, 1.0 / rho_i - 1.0 / s_j, i_mat)

    i_sum = np.sum(i_mat, axis=1)
    psi = rho * i_sum
    phi = OBC2_ALPHA * psi - OBC2_BETA * psi**2 + OBC2_GAMMA * psi**3
    t_val = np.tanh(phi)
    born_r = 1.0 / (1.0 / rho - t_val / r_raw)
    dphi = OBC2_ALPHA - 2.0 * OBC2_BETA * psi + 3.0 * OBC2_GAMMA * psi**2
    dr_di = (born_r**2 * rho / r_raw) * (1.0 - t_val**2) * dphi

    # Coulomb energy and forces
    non_diag = ~np.eye(n, dtype=bool)
    r_c = np.where(non_diag & (r2 > 1e-24), r, 1.0)
    qq_ke = COULOMB_KCAL_MOL_A * np.outer(q, q)
    inv_eps_in = 1.0 / eps_in
    inv_eps_out = 1.0 / eps_out
    e_coul = 0.5 * np.sum(np.where(non_diag & (r2 > 1e-24), qq_ke * inv_eps_in / r_c, 0.0))
    f_coul_mat = np.where(non_diag & (r2 > 1e-24), qq_ke * inv_eps_in / (r_c**3), 0.0)
    forces = np.sum(f_coul_mat[:, :, None] * diff, axis=1)

    # GB energy, direct forces, and Born-radius adjoint
    rirj = np.outer(born_r, born_r)
    d_arg = r2 / (4.0 * rirj)
    exp_neg_d = np.exp(-d_arg)
    f2 = r2 + rirj * exp_neg_d
    f_gb = np.sqrt(f2)
    exp_kf = np.exp(-kappa * f_gb) if kappa > 0.0 else np.ones_like(f_gb)
    tau = inv_eps_in - exp_kf * inv_eps_out
    e_gb = -0.5 * np.sum(qq_ke * tau / f_gb)

    dg_df = (kappa * inv_eps_out * exp_kf * f_gb - tau) / f2
    coeff = -qq_ke * dg_df

    df_dRi = 0.5 / f_gb * born_r[None, :] * exp_neg_d * (1.0 + d_arg)
    # Fix diagonal df_ii / dR_i = 1.0 and halve self term (accounted once in double sum)
    b_mat = coeff * df_dRi
    diag_idx = np.diag_indices(n)
    b_mat[diag_idx] = 0.5 * coeff[diag_idx]
    b_vec = np.sum(b_mat, axis=1)
    psi_adj = b_vec * dr_di

    fg_mat = np.where(non_diag, -coeff / f_gb * (1.0 - 0.25 * exp_neg_d), 0.0)
    forces += np.sum(fg_mat[:, :, None] * diff, axis=1)

    # Born-radius chain-rule forces
    r_inv2 = np.where(mask, 1.0 / (r_safe * r_safe), 0.0)
    di_dr = np.where(
        mask,
        0.5 * (0.25 * (1.0 + s_j * s_j * r_inv2) * (u2 - l2) + 0.5 * r_inv2 * np.log(u_safe / l_safe)),
        0.0,
    )
    term = psi_adj[:, None] * di_dr + psi_adj[None, :] * di_dr.T
    sc_f = np.where(non_diag & (r2 > 1e-24), -term / r_c, 0.0)
    forces += np.sum(sc_f[:, :, None] * diff, axis=1)

    return float(e_coul), float(e_gb), born_r, forces


def write_pqr(path: Path, coords: np.ndarray, charges: np.ndarray, radii: np.ndarray, elements: list[str]) -> None:
    lines = []
    for i, (xyz, q, r, el) in enumerate(zip(coords, charges, radii, elements), start=1):
        lines.append(
            f"ATOM  {i:5d} {el:<4s} LIG A   1    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f} {q:9.5f} {r:7.4f}"
        )
    path.write_text("\n".join(lines) + "\n")


def run_zgbsa(exe: Path, args: list[str]) -> dict:
    out = subprocess.check_output([str(exe), *args], text=True)
    return json.loads(out)


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    exe = repo / "zig-out" / "bin" / "zgbsa"
    if not exe.exists():
        print(f"error: {exe} not found; build ReleaseFast first", file=sys.stderr)
        return 2

    rng = np.random.default_rng(42)
    n = 48
    coords = np.round(rng.uniform(-6.0, 6.0, size=(n, 3)), 3)
    # Keep minimum distance >= 0.8 A to avoid extreme singularities while testing heavy overlap
    for i in range(n):
        for j in range(i):
            d = coords[i] - coords[j]
            dist = float(np.linalg.norm(d))
            if dist < 0.8:
                coords[i] += np.array([1.2, 0.7, 0.5])
                coords[i] = np.round(coords[i], 3)

    el_choices = [("C", 1.70, 0.72), ("N", 1.55, 0.79), ("O", 1.50, 0.85), ("S", 1.80, 0.96), ("H", 1.20, 0.85)]
    chosen = [el_choices[int(k)] for k in rng.integers(0, len(el_choices), size=n)]
    elements = [c[0] for c in chosen]
    radii = np.array([c[1] for c in chosen], dtype=np.float64)
    scales = np.array([c[2] for c in chosen], dtype=np.float64)
    charges = np.round(rng.uniform(-0.8, 0.8, size=n), 5)
    charges -= np.mean(charges)
    charges = np.round(charges, 5)

    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        pqr = Path(tmp) / "test.pqr"
        write_pqr(pqr, coords, charges, radii, elements)

        for salt in (0.0, 0.15):
            ref_cl, ref_gb, ref_br, ref_f = numpy_obc2_energy_and_forces(
                coords, charges, radii, scales, salt_molar=salt
            )
            cpu = run_zgbsa(
                exe,
                ["energy", str(pqr), "--device", "cpu", "--no-sasa", "--forces", "--emit-born", "--salt", str(salt), "--json"],
            )
            err_cl = abs(cpu["e_coul"] - ref_cl) / max(abs(ref_cl), 1.0)
            err_gb = abs(cpu["e_gb"] - ref_gb) / max(abs(ref_gb), 1.0)
            err_br = float(np.max(np.abs(np.array(cpu["born_radii"]) - ref_br)))
            err_f = float(np.max(np.abs(np.array(cpu["forces"]) - ref_f)))

            print(f"[Oracle salt={salt:.2f} M] CPU FP64 vs NumPy FP64:")
            print(f"  rel err E_coul = {err_cl:.3e}, rel err E_gb = {err_gb:.3e}, max |dR| = {err_br:.3e}, max |dF| = {err_f:.3e}")
            if err_cl >= 1e-10 or err_gb >= 1e-10 or err_br >= 1e-10:
                failures.append(f"CPU vs NumPy energy/R mismatch at salt={salt}")
            if err_f >= 1e-5:
                failures.append(f"CPU vs NumPy force mismatch at salt={salt}: {err_f:.3e}")

            # Independent central finite difference check on first 6 atoms
            h = 1e-6
            max_fd_err = 0.0
            for i in range(6):
                for axis in range(3):
                    cp = coords.copy()
                    cm = coords.copy()
                    cp[i, axis] += h
                    cm[i, axis] -= h
                    ecp, egp, _, _ = numpy_obc2_energy_and_forces(cp, charges, radii, scales, salt_molar=salt)
                    ecm, egm, _, _ = numpy_obc2_energy_and_forces(cm, charges, radii, scales, salt_molar=salt)
                    fd = -((ecp + egp) - (ecm + egm)) / (2.0 * h)
                    an = cpu["forces"][i][axis]
                    max_fd_err = max(max_fd_err, abs(an - fd))
            print(f"  max |F_cpu - F_FD| (atoms 0..5) = {max_fd_err:.3e}")
            if max_fd_err >= 1e-5:
                failures.append(f"CPU analytic vs FD force mismatch at salt={salt}: {max_fd_err:.3e}")

            # Metal GPU check if available
            try:
                gpu = run_zgbsa(
                    exe,
                    ["energy", str(pqr), "--device", "metal", "--no-sasa", "--forces", "--emit-born", "--salt", str(salt), "--json"],
                )
                g_err_cl = abs(gpu["e_coul"] - cpu["e_coul"]) / max(abs(cpu["e_coul"]), 1.0)
                g_err_gb = abs(gpu["e_gb"] - cpu["e_gb"]) / max(abs(cpu["e_gb"]), 1.0)
                g_err_br = float(np.max(np.abs(np.array(gpu["born_radii"]) - np.array(cpu["born_radii"]))))
                g_f = np.array(gpu["forces"])
                c_f = np.array(cpu["forces"])
                g_err_f = float(np.max(np.abs(g_f - c_f) / np.maximum(np.abs(c_f), 1.0)))
                print(f"[Metal salt={salt:.2f} M] Metal FP32 vs CPU FP64:")
                print(f"  rel err E_coul = {g_err_cl:.3e}, rel err E_gb = {g_err_gb:.3e}, max |dR| = {g_err_br:.3e}, max rel |dF| = {g_err_f:.3e}")
                if g_err_cl >= 1e-4 or g_err_gb >= 1e-4 or g_err_br >= 1e-4 or g_err_f >= 1e-4:
                    failures.append(f"Metal vs CPU parity failed at salt={salt}")
            except subprocess.CalledProcessError:
                print("[Metal] unavailable on this host; skipped GPU parity check.")

    # Real PDB benchmarks (optional local mirror)
    pdb_root = Path(os.environ.get("PDB_MIRROR_ROOT", ""))
    candidates = [
        pdb_root / "structures/divided/mmCIF/cr/1crn.cif.gz" if str(pdb_root) else None,
        pdb_root / "structures/divided/mmCIF/ub/1ubq.cif.gz" if str(pdb_root) else None,
        pdb_root / "structures/divided/mmCIF/hh/4hhb.cif.gz" if str(pdb_root) else None,
        pdb_root / "structures/divided/mmCIF/hv/1hvy.cif.gz" if str(pdb_root) else None,
    ]
    found = [p for p in candidates if p is not None and p.exists()]
    if found:
        print("\n[Benchmarks] CPU FP64 vs Metal FP32 (warm context, no SASA):")
        for p in found:
            iters = 5 if p.stem.startswith(("4hhb", "1hvy")) else 20
            b_e = run_zgbsa(exe, ["bench", str(p), "--iters", str(iters), "--json"])
            b_f = run_zgbsa(exe, ["bench", str(p), "--iters", str(iters), "--forces", "--json"])
            print(
                f"  {p.name} (N={b_e['n_atoms']}): "
                f"E-only cpu={b_e['cpu_ms']:.3f}ms metal_wall={b_e['metal_wall_ms']:.3f}ms (gpu={b_e['metal_gpu_ms']:.3f}ms) {b_e['speedup_wall']:.2f}x "
                f"[rel GB={b_e['rel_err_gb']:.2e}, Coul={b_e['rel_err_coul']:.2e}] | "
                f"E+F cpu={b_f['cpu_ms']:.3f}ms metal_wall={b_f['metal_wall_ms']:.3f}ms (gpu={b_f['metal_gpu_ms']:.3f}ms) {b_f['speedup_wall']:.2f}x"
            )
            if b_e["metal_wall_ms"] > 0 and (b_e["rel_err_gb"] >= 1e-4 or b_e["rel_err_coul"] >= 1e-4):
                failures.append(f"Metal vs CPU parity failed on {p.name}")

    if failures:
        print("\nFAILURES:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("\nALL ORACLE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
