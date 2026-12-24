# zgbsa

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25615871.svg)](https://doi.org/10.5281/zenodo.25615871)

Clean-room MIT **OBC2 Generalized Born (`igb=5`) + SASA** implicit solvent and **MM/GBSA binding energy** calculator in pure Zig 0.17.1, featuring:

- **OBC2 + HCT pairwise descreening** (`alpha = 1.0, beta = 0.8, gamma = 4.85`, `offset = 0.09 Å`) with exact analytical Born-radius chain-rule forces, optional Debye–Hückel salt screening (`--salt` / `--kappa`), vacuum Coulomb interactions, and Shrake–Rupley nonpolar SASA via [`zsasa`](https://github.com/N283T/zsasa).
- **AMBER ff14SB + `mbondi2` parameter table** covering all 25 standard protein residue definitions (plus `HIS`/`HSE`/`HSD`/`HSP` aliases), and a `.pqr` reader for arbitrary ligands and complexes. Supports `.pqr`, `.pdb`, `.cif`/`.mmcif`, and `.bcif` (including `.gz`/`.zst`/`.lz4`) via [`zbiokit-commons`](https://github.com/N283T/zbiokit-commons).
- **Self-contained Apple Metal GPU acceleration** (`src/metal.zig` + `src/shaders/obc2.metal`) loaded via runtime `dlopen` with zero Xcode SDK and zero extra link flags. Three tiled `threadgroup` MSL kernels (`obc2_born_radii`, `obc2_energy_and_adjoint`, `obc2_born_radius_forces`) run race-free with zero atomic adds and Neumaier compensated per-atom summation, falling back cleanly to CPU on Linux/x86_64.
- **Pure Lean 4 proofs** (`proofs/GbsaSoundness.lean`, zero Mathlib, `0 sorry`, 0 custom axioms) verifying `f_GB` symmetry/positivity/bounds, OBC2 cubic positivity & monotonicity (sum-of-squares certificates), `R_i >= rho_i` Born-radius lower bound, atom-relabeling permutation invariance, and `ΔG_bind` linearity/cancellation.

## Build & Verify

```sh
zig fmt --check src/ build.zig
zig build test --summary all
zig build -Doptimize=ReleaseFast
zig build -Dtarget=x86_64-linux-gnu
lean proofs/GbsaSoundness.lean
uv run --with numpy scripts/verify_zgbsa_oracle.py
```

Set `PDB_MIRROR_ROOT` when running `scripts/verify_zgbsa_oracle.py` to include real PDB structure benchmarks (`1CRN`, `1UBQ`, `4HHB`, `1HVY`).

## CLI Usage

```sh
# Single-point OBC2 + Coulomb + SASA energy and analytical forces
zgbsa energy protein.cif.gz --forces --salt 0.15 --device auto

# Machine-readable JSON output with per-atom Born radii
zgbsa energy ligand.pqr --emit-born --json

# End-state MM/GBSA binding energy: ΔG_bind = E_complex - E_receptor - E_ligand
zgbsa bind complex.pqr receptor.pqr ligand.pqr --salt 0.15 --json

# Benchmark warm CPU FP64 vs Metal GPU FP32 on a structure
zgbsa bench protein.cif.gz --iters 10 --forces
```

### Options

| Flag | Default | Description |
| --- | --- | --- |
| `--device auto\|metal\|cpu` | `auto` | Compute backend (`auto` uses Metal for `N >= 3072` atoms on Apple silicon) |
| `--forces` | off | Compute analytical forces (kcal/(mol·Å)), including Born-radius chain rule |
| `--salt M` | `0.0` | Monovalent ionic strength in mol/L (Debye–Hückel screening at 298.15 K) |
| `--kappa K` | derived | Explicit Debye–Hückel inverse screening length in Å⁻¹ (overrides `--salt`) |
| `--dielectric-in E` | `1.0` | Solute interior dielectric |
| `--dielectric-out E` | `78.5` | Solvent exterior dielectric |
| `--gamma-sa G` | `0.005` | Nonpolar surface tension in kcal/(mol·Å²) |
| `--sa-offset B` | `0.0` | Nonpolar SASA offset in kcal/mol |
| `--probe-radius R` | `1.4` | Water probe radius in Å for `zsasa` |
| `--sasa-points N` | `100` | Shrake–Rupley test points per atom |
| `--no-sasa` | off | Skip nonpolar SASA term |
| `--chain ID` | all | Filter input to a single chain ID |
| `--include-hetatm` | off | Include `HETATM` records from PDB/mmCIF/BCIF |
| `--emit-born` | off | Include `born_radii` array in JSON output |
| `--json` | off | Emit JSON instead of human-readable text |
| `--out PATH` | stdout | Write output to file |

## Numerical Validation

Verified against an independent NumPy FP64 reference implementation (`scripts/verify_zgbsa_oracle.py`, `N = 48` random overlapping system, `salt = 0.0` and `0.15 M`):

| Comparison | `rel err E_coul` | `rel err E_gb` | `max \|ΔR\|` | Force Error |
| --- | --- | --- | --- | --- |
| CPU FP64 vs NumPy FP64 (`salt = 0.00 M`) | `1.58e-15` | `1.29e-15` | `4.97e-13 Å` | `4.96e-13` (abs) |
| CPU FP64 vs NumPy FP64 (`salt = 0.15 M`) | `1.58e-15` | `1.29e-15` | `4.97e-13 Å` | `4.97e-13` (abs) |
| Analytic vs Central FD (`h = 1e-6 Å`, `0.15 M`) | — | — | — | `1.10e-07` (abs) |
| Metal FP32 vs CPU FP64 (`salt = 0.15 M`) | `1.39e-07` | `2.20e-08` | `2.38e-07 Å` | `3.55e-06` (rel) |

## Benchmarks (Apple M5 Ultra, ReleaseFast, no SASA)

CPU baseline is **single-threaded** FP64; Metal kernels run in FP32 with `setFastMathEnabled:false` and host FP64 energy summation.

### Warm Context (`zgbsa bench`, shader already compiled)

| Structure | Atoms | E-only CPU | E-only Metal wall (GPU) | Speedup | E+F CPU | E+F Metal wall (GPU) | Speedup | Metal rel err (GB / Coul) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1crn.cif.gz` | 327 | 0.415 ms | 0.672 ms (0.317 ms) | 0.62× | 0.705 ms | 0.806 ms (0.517 ms) | 0.88× | `1.82e-7` / `7.57e-8` |
| `1ubq.cif.gz` | 602 | 1.362 ms | 0.781 ms (0.552 ms) | 1.75× | 2.330 ms | 1.126 ms (0.897 ms) | 2.07× | `3.34e-7` / `4.01e-8` |
| `4hhb.cif.gz` | 4,384 | 72.342 ms | 4.194 ms (3.816 ms) | 17.25× | 191.066 ms | 6.686 ms (6.125 ms) | 28.58× | `7.77e-7` / `3.65e-7` |
| `1hvy.cif.gz` | 9,276 | 323.612 ms | 9.319 ms (8.920 ms) | 34.73× | 856.464 ms | 14.847 ms (14.343 ms) | 57.69× | `1.28e-6` / `3.89e-7` |

### Cold Single-Shot CLI (includes ~39 ms MSL runtime compile)

| Structure | Atoms | CPU CLI | Metal CLI | Notes |
| --- | ---: | ---: | ---: | --- |
| `1crn.cif.gz` | 327 | 4.2 ms | 43.7 ms | CPU faster |
| `1ubq.cif.gz` | 602 | 5.3 ms | 44.2 ms | CPU faster |
| `4hhb.cif.gz` | 4,384 | 78.0 ms | 47.6 ms | Metal 1.64× faster |
| `1hvy.cif.gz` | 9,276 | 331.8 ms | 63.2 ms | Metal 5.25× faster |

Because single-shot CLI runs pay a one-time ~39 ms runtime shader compile, `--device auto` sets its threshold at `N >= 3072` atoms. For repeated/warm evaluations (e.g., `zgbsa bench` or library callers reusing `metal.Obc2Context`), `--device metal` already outperforms single-threaded CPU FP64 around `N ≈ 600`.

## Scientific Scope & Caveats

- **Single-point implicit solvent only**: GB/SA ignores explicit water networks, water-mediated hydrogen bonds, and conformational/translational/rotational entropy (`-TΔS`).
- **Known OBC2 biases**: OBC2 tends to over-stabilize buried salt bridges and compact states relative to explicit solvent. Single-point `ΔG_bind` values are primarily useful for relative ranking of closely related poses/ligands rather than absolute binding free energies.
- **Nonbonded subset (no topology)**: This evaluator computes all-pairs Coulomb + GB + SASA terms without bonded terms (bonds/angles/dihedrals), Lennard-Jones van der Waals interactions, or 1–2/1–3/1–4 exclusions. Use a topology-aware MD engine when full MM energy terms are required.
- **Protonation & unparameterized ligands**: Built-in charges cover the 25 standard AMBER ff14SB protein residue definitions (plus `HIS`/`HSE`/`HSD`/`HSP` aliases). Unprotonated crystal PDB/mmCIF residues have missing hydrogen charges folded onto their parent heavy atoms to preserve exact integer formal residue charge (reported via `folded_h_residues`). Non-standard residues/ligands in PDB/mmCIF receive charge `0.0` (reported via `unknown_atoms`); supply `.pqr` files with explicit charges and radii for ligands and protein–ligand complexes.
- **N- and C-terminal caps**: Terminal residues currently use internal ff14SB residue charges rather than distinct `N`/`C`-terminal (`NH3+`/`COO-`) templates; supply a `.pqr` file (e.g. from PDB2PQR) when exact terminal charge states are important.
- **Metal backend scope**: Metal accelerates the $O(N^2)$ Born radii, GB, and Coulomb passes; SASA (`zsasa`) runs on CPU. Both CPU and Metal use exact $O(N^2)$ pair loops (no cutoff or tree approximation), so memory is $O(N)$ and runtime scales quadratically with atom count.
- **Coulomb constant**: Uses `332.063713299 kcal·Å/(mol·e²)` (CODATA exact SI conversion).

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
