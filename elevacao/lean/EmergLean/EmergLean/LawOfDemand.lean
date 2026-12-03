import Mathlib

/-!
# Formal checks for "How Many Households Does the Law of Demand Need?"

Households `i : Fin k`, goods `Fin L`. Household `i` has wealth `w i`, budget shares `s i` and
marginal budget shares `h i`. The quadratic form of the market income-effect matrix
`M_k = (1/k) ∑ w_i sym(h_i s_iᵀ)` at `x` is (up to the positive factor `1/k`)
`∑ i, w i * (h i ⬝ᵥ x) * (s i ⬝ᵥ x)`.
-/

open Matrix BigOperators

namespace LawOfDemand

/-- Quadratic form of the (unnormalized) market income-effect matrix. -/
def incomeForm {k L : ℕ} (w : Fin k → ℝ) (s h : Fin k → Fin L → ℝ) (x : Fin L → ℝ) : ℝ :=
  ∑ i, w i * (h i ⬝ᵥ x) * (s i ⬝ᵥ x)

/-- Counting (Proposition 2, weak form): with fewer households than goods there is a nonzero
price direction on which the income-effect form vanishes, so the market income-effect matrix
is never positive definite. -/
theorem exists_null_direction {k L : ℕ} (hk : k < L) (w : Fin k → ℝ)
    (s h : Fin k → Fin L → ℝ) :
    ∃ x : Fin L → ℝ, x ≠ 0 ∧ incomeForm w s h x = 0 := by
  -- the linear map x ↦ (s i ⬝ᵥ x)_i has a nontrivial kernel since L > k
  let f : (Fin L → ℝ) →ₗ[ℝ] (Fin k → ℝ) := (Matrix.of fun i j => s i j).mulVecLin
  have hdim : Module.finrank ℝ (Fin k → ℝ) < Module.finrank ℝ (Fin L → ℝ) := by
    simpa using hk
  have hker : LinearMap.ker f ≠ ⊥ := LinearMap.ker_ne_bot_of_finrank_lt hdim
  obtain ⟨x, hxmem, hx0⟩ := (Submodule.ne_bot_iff _).mp hker
  refine ⟨x, hx0, ?_⟩
  have hs : ∀ i, s i ⬝ᵥ x = 0 := by
    intro i
    have := congrFun (LinearMap.mem_ker.mp hxmem) i
    simpa [f, Matrix.mulVecLin_apply, Matrix.mulVec, Matrix.of_apply] using this
  simp [incomeForm, hs]

/-- Homothetic case (Proposition 2): if `h = s` and wealth is nonnegative, the form is
nonnegative (positive semidefinite Gram matrix). -/
theorem homothetic_nonneg {k L : ℕ} (w : Fin k → ℝ) (hw : ∀ i, 0 ≤ w i)
    (s : Fin k → Fin L → ℝ) (x : Fin L → ℝ) :
    0 ≤ incomeForm w s s x := by
  unfold incomeForm
  refine Finset.sum_nonneg fun i _ => ?_
  have : w i * (s i ⬝ᵥ x) * (s i ⬝ᵥ x) = w i * (s i ⬝ᵥ x) ^ 2 := by ring
  rw [this]
  exact mul_nonneg (hw i) (sq_nonneg _)

/-- Double-root identity behind Theorem 1: with `q = √(1-ρ²)` and `γ = 1 - q`,
`(1-γ)² ρ² = γ(2-γ)(1-ρ²)`, i.e. the quadratic `-1 + (1-γ)(a-b)m - γ(2-γ)ab m²`
(with `a-b = ρ`, `4ab = 1-ρ²`) has zero discriminant exactly at `γ = 1/c*(ρ)`. -/
theorem double_root (ρ : ℝ) (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1) :
    (1 - (1 - Real.sqrt (1 - ρ ^ 2))) ^ 2 * ρ ^ 2
      = (1 - Real.sqrt (1 - ρ ^ 2)) * (2 - (1 - Real.sqrt (1 - ρ ^ 2))) * (1 - ρ ^ 2) := by
  have hnn : 0 ≤ 1 - ρ ^ 2 := by nlinarith
  have hq : Real.sqrt (1 - ρ ^ 2) ^ 2 = 1 - ρ ^ 2 := Real.sq_sqrt hnn
  linear_combination hq

/-- Same identity in the `(a, b)` parametrization used in the appendix. -/
theorem discriminant_zero (ρ : ℝ) (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1) :
    let a := (1 + ρ) / 2
    let b := (1 - ρ) / 2
    let γ := 1 - Real.sqrt (1 - ρ ^ 2)
    (1 - γ) ^ 2 * (a - b) ^ 2 - 4 * γ * (2 - γ) * a * b = 0 := by
  intro a b γ
  have hnn : 0 ≤ 1 - ρ ^ 2 := by nlinarith
  have hq : Real.sqrt (1 - ρ ^ 2) ^ 2 = 1 - ρ ^ 2 := Real.sq_sqrt hnn
  simp only [a, b, γ]
  linear_combination hq

/-- Uniqueness (Theorem 3(a), algebraic core): strictly monotone (decreasing) demand has at most
one clearing price for a given supply. -/
theorem unique_clearing {L : ℕ} (F : (Fin L → ℝ) → (Fin L → ℝ))
    (hmono : ∀ p q, p ≠ q → (p - q) ⬝ᵥ (F p - F q) < 0)
    (y p q : Fin L → ℝ) (hp : F p = y) (hq : F q = y) : p = q := by
  by_contra hne
  have := hmono p q hne
  rw [hp, hq, sub_self, dotProduct_zero] at this
  exact lt_irrefl _ this

end LawOfDemand
