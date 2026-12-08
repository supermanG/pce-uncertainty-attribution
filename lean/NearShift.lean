/-
  NearShift.lean: a corollary of T5 and T6 for an uncertainty mode that is only
  approximately a uniform shift of the logits.

  T6 covers an exactly constant shift. A fitted mode (for example the leading PCA mode of
  a reward-model ensemble) has unequal entries. Writing its perturbation of the logits
  as `d`, the change of the softmax policy is bounded by the SPREAD of `d`:

      ‖σ(v + d) - σ(v)‖₁ ≤ 2 · sup_i |d_i - c|     for every constant c   (near-shift bound)
      ‖σ(v + d) - σ(v)‖₁ ≤ max d - min d                                   (spread bound)

  With logits `r / T` the perturbation is `d / T`, so the second bound reads
  `(max d - min d) / T`. An exactly uniform mode has zero spread, which recovers T6.

  Check (from `lean/`, after `lake build`):  lake env lean NearShift.lean
-/

import PCESurrogate

open BigOperators Real Finset

/-- Near-shift bound: subtract any constant `c` from the perturbation (T6), then apply the
    softmax Lipschitz bound (T5). -/
theorem softmax_near_shift_bound {n : ℕ} (hn : 0 < n) (v d : Fin n → ℝ) (c : ℝ) :
    ∑ k : Fin n, |softmax' (fun j => v j + d j) k - softmax' v k| ≤
    2 * ⨆ i : Fin n, |d i - c| := by
  have hshift : ∀ k : Fin n,
      softmax' (fun j => v j + d j) k = softmax' (fun j => v j + (d j - c)) k := by
    intro k
    have h := softmax_shift_invariant (fun j => v j + (d j - c)) c k
    have hfun : (fun j => v j + (d j - c) + c) = (fun j => v j + d j) := by
      funext j; ring
    rw [hfun] at h
    exact h
  have hlip := softmax_lipschitz hn (fun j => v j + (d j - c)) v
  have hsup : (⨆ i : Fin n, |(fun j => v j + (d j - c)) i - v i|) =
      ⨆ i : Fin n, |d i - c| := by
    congr 1
    funext i
    congr 1
    show v i + (d i - c) - v i = d i - c
    ring
  rw [hsup] at hlip
  simpa only [hshift] using hlip

/-- Spread bound: if every entry of the perturbation lies in `[lo, hi]`, the softmax policy
    moves by at most `hi - lo` in ℓ¹. -/
theorem softmax_spread_bound {n : ℕ} (hn : 0 < n) (v d : Fin n → ℝ) (lo hi : ℝ)
    (hlo : ∀ i, lo ≤ d i) (hhi : ∀ i, d i ≤ hi) :
    ∑ k : Fin n, |softmax' (fun j => v j + d j) k - softmax' v k| ≤ hi - lo := by
  have h := softmax_near_shift_bound hn v d ((lo + hi) / 2)
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hsup : (⨆ i : Fin n, |d i - (lo + hi) / 2|) ≤ (hi - lo) / 2 := by
    apply ciSup_le
    intro i
    rw [abs_le]
    constructor <;> linarith [hlo i, hhi i]
  linarith

#print axioms softmax_near_shift_bound
#print axioms softmax_spread_bound
