/-
  GbsaSoundness.lean — Pure Lean 4 formal proofs for zgbsa (zero Mathlib, zero sorry, zero axioms).

  Because Lean 4's Init library has no real-number field without Mathlib, the algebraic
  properties below are proved exactly over `Int` (with scaled integer coefficients for the
  rational OBC2 parameters `alpha = 1.00, beta = 0.80, gamma = 4.85`) and over `List`
  permutations in core Lean 4. Every theorem is fully constructive and kernel-checked.
-/

namespace GbsaSoundness

/-! ## 1. `f_GB` symmetry, positivity, and lower bounds -/

/-- Squared Still effective Generalized Born distance `r^2 + R_i R_j exp(-D)`. -/
def fGbSq (r2 ri rj expD : Int) : Int :=
  r2 + ri * rj * expD

theorem fGbSq_symm (r2 ri rj expD : Int) :
    fGbSq r2 ri rj expD = fGbSq r2 rj ri expD := by
  simp only [fGbSq]
  rw [Int.mul_comm ri rj]

theorem fGbSq_pos (r2 ri rj expD : Int)
    (hr2 : 0 ≤ r2) (hri : 0 < ri) (hrj : 0 < rj) (hexp : 0 < expD) :
    0 < fGbSq r2 ri rj expD := by
  simp only [fGbSq]
  have h1 : 0 < ri * rj := Int.mul_pos hri hrj
  have h2 : 0 < ri * rj * expD := Int.mul_pos h1 hexp
  omega

theorem fGbSq_gt_r2 (r2 ri rj expD : Int)
    (hri : 0 < ri) (hrj : 0 < rj) (hexp : 0 < expD) :
    r2 < fGbSq r2 ri rj expD := by
  simp only [fGbSq]
  have h1 : 0 < ri * rj := Int.mul_pos hri hrj
  have h2 : 0 < ri * rj * expD := Int.mul_pos h1 hexp
  omega

theorem fGbSq_ge_prod (r2 ri rj expD : Int) (hr2 : 0 ≤ r2) :
    ri * rj * expD ≤ fGbSq r2 ri rj expD := by
  simp only [fGbSq]
  omega

theorem fGbSq_diag (ri : Int) :
    fGbSq 0 ri ri 1 = ri * ri := by
  simp only [fGbSq]
  omega

/-- Symmetry of the pairwise GB interaction numerator `q_i * q_j * tau`. -/
theorem gbPair_symm (qi qj tau : Int) :
    qi * qj * tau = qj * qi * tau := by
  rw [Int.mul_comm qi qj]

/-! ## 2. OBC2 cubic positivity, monotonicity, and Born-radius lower bound `R_i >= rho_i` -/

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases Int.le_total 0 x with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hnx : 0 ≤ -x := by omega
    have hpos : 0 ≤ (-x) * (-x) := Int.mul_nonneg hnx hnx
    rw [Int.neg_mul_neg] at hpos
    exact hpos

private theorem sq_expand (a b : Int) :
    (a - b) * (a - b) = a * a - 2 * (a * b) + b * b := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm b a]
  omega

/-- Quadratic factor of OBC2 `phi(psi) = psi * (alpha - beta*psi + gamma*psi^2)`
    scaled by 100 (`alpha = 100, beta = 80, gamma = 485`). -/
def obc2QuadScaled (psi : Int) : Int :=
  485 * psi * psi - 80 * psi + 100

theorem obc2QuadScaled_sos (psi : Int) :
    485 * obc2QuadScaled psi = (485 * psi - 40) * (485 * psi - 40) + 46900 := by
  simp only [obc2QuadScaled]
  rw [sq_expand (485 * psi) 40]
  have h1 : 485 * psi * (485 * psi) = 485 * (485 * psi * psi) := by
    rw [Int.mul_assoc 485 psi (485 * psi), ← Int.mul_assoc psi 485 psi,
        Int.mul_comm psi 485, Int.mul_assoc 485 psi psi, ← Int.mul_assoc 485 485 (psi * psi)]
  have h2 : 485 * psi * 40 = 19400 * psi := by
    rw [Int.mul_comm (485 * psi) 40, ← Int.mul_assoc 40 485 psi]
    rfl
  rw [h1, h2]
  omega

theorem obc2QuadScaled_pos (psi : Int) : 0 < obc2QuadScaled psi := by
  have h := obc2QuadScaled_sos psi
  have hsq : 0 ≤ (485 * psi - 40) * (485 * psi - 40) := int_sq_nonneg _
  omega

/-- OBC2 argument `phi(psi)` scaled by 100 is non-negative for all `psi >= 0`. -/
def obc2PhiScaled (psi : Int) : Int :=
  psi * obc2QuadScaled psi

theorem obc2PhiScaled_nonneg (psi : Int) (hpsi : 0 ≤ psi) :
    0 ≤ obc2PhiScaled psi := by
  simp only [obc2PhiScaled]
  exact Int.mul_nonneg hpsi (Int.le_of_lt (obc2QuadScaled_pos psi))

/-- Derivative `d(phi)/d(psi) = alpha - 2*beta*psi + 3*gamma*psi^2` scaled by 100. -/
def obc2DphiScaled (psi : Int) : Int :=
  1455 * psi * psi - 160 * psi + 100

theorem obc2DphiScaled_sos (psi : Int) :
    1455 * obc2DphiScaled psi = (1455 * psi - 80) * (1455 * psi - 80) + 139100 := by
  simp only [obc2DphiScaled]
  rw [sq_expand (1455 * psi) 80]
  have h1 : 1455 * psi * (1455 * psi) = 1455 * (1455 * psi * psi) := by
    rw [Int.mul_assoc 1455 psi (1455 * psi), ← Int.mul_assoc psi 1455 psi,
        Int.mul_comm psi 1455, Int.mul_assoc 1455 psi psi, ← Int.mul_assoc 1455 1455 (psi * psi)]
  have h2 : 1455 * psi * 80 = 116400 * psi := by
    rw [Int.mul_comm (1455 * psi) 80, ← Int.mul_assoc 80 1455 psi]
    rfl
  rw [h1, h2]
  omega

theorem obc2DphiScaled_pos (psi : Int) : 0 < obc2DphiScaled psi := by
  have h := obc2DphiScaled_sos psi
  have hsq : 0 ≤ (1455 * psi - 80) * (1455 * psi - 80) := int_sq_nonneg _
  omega

/-- Born-radius lower bound `R >= rho` from the cross-multiplied OBC2 equation
    `1/R = 1/rho - T/r`  <==>  `R * (r - T*rho) = r * rho` (with `r, rho > 0`, `T >= 0`,
    and `r - T*rho > 0`). -/
theorem born_radius_ge_rho (r rho T R : Int)
    (hrho : 0 < rho) (hT : 0 ≤ T) (hden : 0 < r - T * rho)
    (heq : R * (r - T * rho) = r * rho) :
    rho ≤ R := by
  have h1 : rho * (r - T * rho) ≤ R * (r - T * rho) := by
    rw [heq]
    have hTrho : 0 ≤ T * rho := Int.mul_nonneg hT (Int.le_of_lt hrho)
    have hdiff : r - T * rho ≤ r := by omega
    have := Int.mul_le_mul_of_nonneg_left hdiff (Int.le_of_lt hrho)
    rwa [Int.mul_comm rho r] at this
  exact Int.le_of_mul_le_mul_right h1 hden

/-- Single-ion limit: when `T = 0` (`I_i = 0`), `R = rho`. -/
theorem born_radius_isolated (r rho R : Int)
    (hr : 0 < r) (heq : R * (r - 0 * rho) = r * rho) :
    R = rho := by
  have h1 : R * r = rho * r := by
    rw [Int.zero_mul, Int.sub_zero] at heq
    rwa [Int.mul_comm r rho] at heq
  exact Int.eq_of_mul_eq_mul_right (Int.ne_of_gt hr) h1

/-- Strict positivity of the Born radius `R > 0`. -/
theorem born_radius_pos (r rho T R : Int)
    (hrho : 0 < rho) (hT : 0 ≤ T) (hden : 0 < r - T * rho)
    (heq : R * (r - T * rho) = r * rho) :
    0 < R :=
  Int.lt_of_lt_of_le hrho (born_radius_ge_rho r rho T R hrho hT hden heq)

/-! ## 3. Atom-relabeling (permutation) invariance -/

def sumMap {α : Type} (f : α → Int) : List α → Int
  | [] => 0
  | x :: xs => f x + sumMap f xs

theorem sumMap_perm {α : Type} (f : α → Int) {l₁ l₂ : List α} (hp : l₁.Perm l₂) :
    sumMap f l₁ = sumMap f l₂ := by
  induction hp with
  | nil => rfl
  | cons x _ ih => simp only [sumMap, ih]
  | swap x y l =>
    simp only [sumMap]
    omega
  | trans _ _ ih₁ ih₂ => exact Eq.trans ih₁ ih₂

/-- Double sum over an ordered atom list is invariant under any atom relabeling `l₁.Perm l₂`. -/
def pairSum {α : Type} (g : α → α → Int) (l : List α) : Int :=
  sumMap (fun x => sumMap (fun y => g x y) l) l

theorem pairSum_perm {α : Type} (g : α → α → Int) {l₁ l₂ : List α} (hp : l₁.Perm l₂) :
    pairSum g l₁ = pairSum g l₂ := by
  simp only [pairSum]
  have hinner : (fun x => sumMap (fun y => g x y) l₁) = (fun x => sumMap (fun y => g x y) l₂) := by
    funext x
    exact sumMap_perm (fun y => g x y) hp
  rw [hinner]
  exact sumMap_perm (fun x => sumMap (fun y => g x y) l₂) hp

/-! ## 4. Thermodynamic linearity and cancellation of `ΔG_bind` -/

structure Energy where
  coul : Int
  gb   : Int
  np   : Int

def Energy.total (e : Energy) : Int :=
  e.coul + e.gb + e.np

def dgBind (c r l : Energy) : Int :=
  c.total - r.total - l.total

/-- Component-wise linearity of MM/GBSA binding free energy. -/
theorem dgBind_linear (c r l : Energy) :
    dgBind c r l =
      (c.coul - r.coul - l.coul) + (c.gb - r.gb - l.gb) + (c.np - r.np - l.np) := by
  simp only [dgBind, Energy.total]
  omega

/-- Exact zero cancellation when complex equals the non-interacting sum of receptor and ligand. -/
theorem dgBind_noninteracting_zero (r l : Energy) :
    let c : Energy := ⟨r.coul + l.coul, r.gb + l.gb, r.np + l.np⟩
    dgBind c r l = 0 := by
  simp only [dgBind, Energy.total]
  omega

/-- Common reference-energy shifts cancel identically in `ΔG_bind`. -/
theorem dgBind_shift_invariant (c r l : Energy) (sr sl : Energy) :
    let shift (a b : Energy) : Energy := ⟨a.coul + b.coul, a.gb + b.gb, a.np + b.np⟩
    dgBind (shift c (shift sr sl)) (shift r sr) (shift l sl) = dgBind c r l := by
  simp only [dgBind, Energy.total]
  omega

end GbsaSoundness
