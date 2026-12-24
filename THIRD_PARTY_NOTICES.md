# Third-Party Notices

`zgbsa` is original clean-room code licensed under the [MIT License](LICENSE), Copyright (c) 2026 N283T.

## Direct Software Dependencies

- **`zbiokit-commons`** (`v0.11.2`, `https://github.com/N283T/zbiokit-commons`) — MIT License. Used for biomolecular file parsing (`.pdb`, `.cif`/`.mmcif`, `.bcif`), transparent decompression (`.gz`, `.zst`, `.lz4`), format detection, and JSON writing.
- **`zsasa`** (`0.15.0`, `https://github.com/N283T/zsasa`) — MIT License. Used for Shrake-Rupley solvent accessible surface area (SASA) calculation for the nonpolar solvation term.

## Reference Algorithms & Scientific Literature

All algorithms in `zgbsa` were implemented clean-room in pure Zig and Metal Shading Language (MSL) from published mathematical descriptions. No source code was copied from AMBER, OpenMM, or any copyleft package.

- **OBC2 Generalized Born (`igb=5`)**: Onufriev, A., Bashford, D., & Case, D. A. (2004). *Exploring protein native states and large-scale conformational changes with a modified Generalized Born model.* Proteins 55(2), 383–394.
- **HCT Pairwise Descreening Integral**: Hawkins, G. D., Cramer, C. J., & Truhlar, D. G. (1995). *Pairwise solute descreening of solute charges from a dielectric medium.* Chem. Phys. Lett. 246(1–2), 122–129; (1996) J. Phys. Chem. 100(51), 19824–19839.
- **Generalized Born Pairwise Function & Salt Screening**: Still, W. C., Tempczyk, A., Hawley, R. C., & Hendrickson, T. (1990). J. Am. Chem. Soc. 112(16), 6127–6129; Srinivasan, J., Trevathan, M. W., Beroza, P., & Case, D. A. (1999). Theor. Chem. Acc. 101(6), 426–434.
- **AMBER ff14SB Partial Charges & `mbondi2` Radii**: Cornell, W. D. et al. (1995). J. Am. Chem. Soc. 117(19), 5179–5197; Maier, J. A. et al. (2015). J. Chem. Theory Comput. 11(8), 3696–3713. Standard residue partial charge numerical values were cross-checked against the MIT-licensed OpenMM `amber14/protein.ff14SB.xml` parameter table.
- **Apple Metal Runtime Layer**: Adapted from `zfold/src/metal.zig` (`N283T/zfold`, MIT License), using runtime `dlopen` against system `libobjc`, `Foundation`, and `Metal` frameworks on Apple silicon macOS with zero Xcode SDK dependency.
- **Numerical Verification**: `scripts/verify_zgbsa_oracle.py` uses NumPy (BSD-3-Clause) as an independent FP64 reference implementation for offline numerical cross-validation. NumPy is not a runtime or build dependency of `zgbsa`.
