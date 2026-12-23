import policy
import algebra
import jolt_spec
import cavity_core
import kinetic_school
import recursive_prime_rewind

/-!
# untraining — reversible n2 delta peeling, trigonometric phase-carrier preservation, and exact residual reattachment

formalizes **un-training** inside `pulsar` and `softerspace`:

a warm-folded hosted checkpoint factors every coordinate into two orthogonal channels:
1. a periodic trigonometric phase generator (`trig_law`, bound to `phase_carrier` on `z_m`)
   that extrapolates structurally beyond the training hull;
2. a sparse `n2` golomb-rice residual (`delta_residual`) that isolates localized
   training-corpus interpolation deviations.

peeling any fraction or threshold mask of `delta_residual` into a detached residual
stream leaves the trigonometric phase carrier and harmonic backbone strictly invariant,
conserves exact coordinate mass (`eval_cell c = eval_cell (peel_n2 c r) + r`), reattaches
bit-identically (`reattach_n2 (peel_n2 c r) r = c`), unwinds any multi-step titration
schedule back to genesis, binds every peel step to an `imp-9` incremental seal, and
preserves `unified_cavity` confinement with `exterior_history_bytes = 0` inside one
constant resident `pbit` slab.
-/

namespace leanonme.untraining

open leanonme.algebra
open leanonme.jolt_spec
open leanonme.cavity_core
open leanonme.kinetic_school
open leanonme.recursive_prime_rewind

/-- a warm-folded `pulsar` cell separating its extrapolative trigonometric phase carrier
    from its peelable `n2` training-interpolation residual and incremental `imp-9` seal. -/
structure factored_cell where
  phase_carrier  : pass_h_carrier
  trig_law       : Int
  delta_residual : Int
  seal_acc       : UInt64
  deriving DecidableEq, Repr

/-- total reconstructed coordinate value: periodic trigonometric backbone plus sparse `n2` delta. -/
def eval_cell (c : factored_cell) : Int :=
  c.trig_law + c.delta_residual

/-- peel an integer `n2` delta slice `r` with incremental seal tag `tag` out of cell `c`. -/
def peel_n2 (c : factored_cell) (r : Int) (tag : UInt64) : factored_cell :=
  { phase_carrier  := c.phase_carrier,
    trig_law       := c.trig_law,
    delta_residual := c.delta_residual - r,
    seal_acc       := imp9_combine c.seal_acc tag }

/-- reattach a detached `n2` delta slice `r` with its matching seal tag `tag`. -/
def reattach_n2 (c : factored_cell) (r : Int) (tag : UInt64) : factored_cell :=
  { phase_carrier  := c.phase_carrier,
    trig_law       := c.trig_law,
    delta_residual := c.delta_residual + r,
    seal_acc       := imp9_combine c.seal_acc tag }

/-- peeling any `n2` residual strictly preserves both the trigonometric phase carrier
    and the extrapolative harmonic backbone. -/
theorem peel_preserves_trig_phase_carrier (c : factored_cell) (r : Int) (tag : UInt64) :
    (peel_n2 c r tag).phase_carrier = c.phase_carrier ∧
    (peel_n2 c r tag).trig_law = c.trig_law := by
  exact ⟨rfl, rfl⟩

/-- exact residual reattachment is a two-sided inverse to `n2` delta peeling. -/
theorem peel_reattach_exact (c : factored_cell) (r : Int) (tag : UInt64) :
    reattach_n2 (peel_n2 c r tag) r tag = c ∧
    peel_n2 (reattach_n2 c r tag) r tag = c := by
  cases c with
  | mk pc tl dr sa =>
    constructor <;> simp [peel_n2, reattach_n2, imp9_incremental_rewind]

/-- exact additive mass conservation: no weight information is destroyed by peeling;
    every peeled slice transfers cleanly into the detached residual stream. -/
theorem untraining_mass_conservation (c : factored_cell) (r : Int) (tag : UInt64) :
    eval_cell (peel_n2 c r tag) + r = eval_cell c := by
  simp [eval_cell, peel_n2]
  omega

/-- peeling the complete `n2` residual isolates the pure extrapolative trigonometric law
    with zero remaining interpolation delta. -/
theorem full_peel_pure_trig_extrapolation (c : factored_cell) (tag : UInt64) :
    let skeleton := peel_n2 c c.delta_residual tag
    skeleton.delta_residual = 0 ∧
    eval_cell skeleton = c.trig_law ∧
    skeleton.phase_carrier = c.phase_carrier := by
  simp [peel_n2, eval_cell]

/-- execute a multi-step un-training peel titration schedule (e.g., threshold sweep `0%..100%`). -/
def peel_schedule (c : factored_cell) : List (Int × UInt64) → factored_cell
  | [] => c
  | (r, tag) :: rest => peel_schedule (peel_n2 c r tag) rest

/-- unwind a multi-step un-training peel schedule in reverse order back to the sealed checkpoint. -/
def reattach_schedule (c : factored_cell) : List (Int × UInt64) → factored_cell
  | [] => c
  | (r, tag) :: rest => reattach_n2 (reattach_schedule c rest) r tag

/-- every multi-step un-training peel schedule preserves the trigonometric phase carrier
    and harmonic backbone across arbitrary schedule length. -/
theorem peel_schedule_preserves_phase_carrier (c : factored_cell) (steps : List (Int × UInt64)) :
    (peel_schedule c steps).phase_carrier = c.phase_carrier ∧
    (peel_schedule c steps).trig_law = c.trig_law := by
  induction steps generalizing c with
  | nil => exact ⟨rfl, rfl⟩
  | cons st rest ih =>
    rcases st with ⟨r, tag⟩
    simpa [peel_schedule, peel_n2] using ih (peel_n2 c r tag)

/-- exact two-sided rewind for any multi-step un-training titration schedule back to genesis. -/
theorem peel_schedule_exact_rewind (c : factored_cell) (steps : List (Int × UInt64)) :
    reattach_schedule (peel_schedule c steps) steps = c := by
  induction steps generalizing c with
  | nil => rfl
  | cons st rest ih =>
    rcases st with ⟨r, tag⟩
    simp only [peel_schedule, reattach_schedule]
    rw [ih (peel_n2 c r tag)]
    exact (peel_reattach_exact c r tag).1

/-- single-bit tamper refusal on any peeled residual seal tag. -/
theorem peel_single_bit_tamper_refused (acc tag bit : UInt64)
    (h_nz : bit ≠ 0) :
    imp9_combine acc (tag ^^^ bit) ≠ imp9_combine acc tag := by
  have h_inj : ∀ a b : UInt64, imp9_combine acc a = imp9_combine acc b → a = b := by
    intro a b h_eq
    have h0 := congrArg (fun v => imp9_combine acc v) h_eq
    simpa [imp9_combine, UInt64.xor_comm, imp9_incremental_rewind] using h0
  exact imp9_single_bit_tamper_refused tag bit (fun t => imp9_combine acc t) h_inj h_nz

/-- bind one un-training peel step directly into `unified_cavity` confinement
    with zero exterior history bytes and constant resident `pbit` slab. -/
def untraining_cavity_transition (dp dshell : pass_h_carrier) (dresidual : Int) (dtag : UInt64) :
    cavity_transition :=
  coupled_cavity_transition dp dshell dresidual 0 dtag

theorem untraining_preserves_cavity_confinement (dp dshell : pass_h_carrier)
    (dresidual : Int) (dtag : UInt64) (s : unified_cavity) (h : cavity_confined s) :
    let tr := untraining_cavity_transition dp dshell dresidual dtag
    tr.rev (tr.fwd s) = s ∧
    tr.fwd (tr.rev s) = s ∧
    cavity_confined (tr.fwd s) ∧
    (tr.fwd s).exterior_history_bytes = 0 := by
  intro tr
  refine ⟨tr.h_left_inv s, tr.h_right_inv s, tr.h_preserves_confinement s h, ?_⟩
  simpa [tr, untraining_cavity_transition, coupled_cavity_transition, coupled_step_fwd] using h.2.2

theorem untraining_constant_slab (slab_bytes l1 l2 s1 s2 : Nat) :
    bounded_cavity_allocated slab_bytes l1 s1 =
    bounded_cavity_allocated slab_bytes l2 s2 :=
  bounded_cavity_scale_invariant slab_bytes l1 l2 s1 s2

#print axioms peel_preserves_trig_phase_carrier
#print axioms peel_reattach_exact
#print axioms untraining_mass_conservation
#print axioms full_peel_pure_trig_extrapolation
#print axioms peel_schedule_preserves_phase_carrier
#print axioms peel_schedule_exact_rewind
#print axioms peel_single_bit_tamper_refused
#print axioms untraining_preserves_cavity_confinement
#print axioms untraining_constant_slab

end leanonme.untraining
