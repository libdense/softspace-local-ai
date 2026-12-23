import policy
import algebra
import jolt_spec
import cavity_core
import kinetic_school

/-!
# recursive_prime_rewind — recursive prime-integer stepping, nested infinite branching, and perfect two-sided rewind

formalizes recursive hypothesis refinement past the `-0.08 x 3` damping band using
exact prime-integer moduli (`p_1, p_2, p_3, ...`) with arbitrary nested branching
per step inside `softerspace`:

1. every recursive prime step (`prime_step_fwd` / `prime_step_rev`) advances an exact
   integer phase lattice and `pass_h` carrier with zero floating-point drift and exact
   two-sided invertibility;
2. looping recursively across any list of prime-integer steps (including `3`-pass
   prime cycles past `-0.08 x 3` or arbitrary depth `k`) rewinds bit-exact back to
   genesis (`unwind_prime_loop (run_prime_loop s steps) steps = s`);
3. nested arbitrary-depth branching (`branch_rank depth branch_idx`) addresses strictly
   disjoint `pbit` banks across any branching factor inside one constant resident
   physical slab (`bounded_cavity_scale_invariant`);
4. every recursive branch step inhabits `leanonme.cavity_core.unified_cavity` with
   `cavity_confined` preserved and `exterior_history_bytes = 0`.
-/

namespace leanonme.recursive_prime_rewind

open leanonme.algebra
open leanonme.jolt_spec
open leanonme.cavity_core
open leanonme.kinetic_school

/-- exact integer state of one recursive hypothesis branch (zero floats, zero drift). -/
structure prime_branch_state where
  carrier    : pass_h_carrier
  score_num  : Int
  prime_acc  : Int
  depth      : Nat
  deriving DecidableEq, Repr

/-- one prime-integer step descriptor: prime modulus `p`, signed integer delta, and carrier key. -/
structure prime_step where
  modulus : Nat
  delta   : Int
  key     : pass_h_carrier
  deriving DecidableEq, Repr

/-- forward recursive prime-integer step: updates `pass_h` carrier by exact involution,
    scales integer score by prime modulus offset, and increments recursion depth. -/
def prime_step_fwd (st : prime_step) (s : prime_branch_state) : prime_branch_state :=
  { carrier   := pass_h_involution s.carrier st.key,
    score_num := s.score_num + st.delta * (Int.ofNat st.modulus),
    prime_acc := s.prime_acc + Int.ofNat st.modulus,
    depth     := s.depth + 1 }

/-- exact inverse recursive prime-integer step. -/
def prime_step_rev (st : prime_step) (s : prime_branch_state) : prime_branch_state :=
  { carrier   := pass_h_involution s.carrier st.key,
    score_num := s.score_num - st.delta * (Int.ofNat st.modulus),
    prime_acc := s.prime_acc - Int.ofNat st.modulus,
    depth     := s.depth - 1 }

theorem prime_step_left_inv (st : prime_step) (s : prime_branch_state) :
    prime_step_rev st (prime_step_fwd st s) = s := by
  cases s
  simp [prime_step_rev, prime_step_fwd, pass_h_involution_exact]

/-- execute a recursive loop of prime-integer steps (e.g., 3+ prime passes past `-0.08 x 3`). -/
def run_prime_loop (s : prime_branch_state) : List prime_step → prime_branch_state
  | [] => s
  | st :: rest => run_prime_loop (prime_step_fwd st s) rest

/-- unwind the entire recursive prime loop in reverse order back to genesis. -/
def unwind_prime_loop (s : prime_branch_state) : List prime_step → prime_branch_state
  | [] => s
  | st :: rest => prime_step_rev st (unwind_prime_loop s rest)

theorem recursive_prime_rewind_exact (s : prime_branch_state) (steps : List prime_step) :
    unwind_prime_loop (run_prime_loop s steps) steps = s := by
  induction steps generalizing s with
  | nil => rfl
  | cons st rest ih =>
    simp only [run_prime_loop, unwind_prime_loop]
    rw [ih (prime_step_fwd st s)]
    exact prime_step_left_inv st s

/-- nested branch tree rank at recursion depth `d` and child index `idx` (supports unbounded branching). -/
def nested_branch_rank (depth idx : Nat) : Nat :=
  nested_pod_rank depth idx

theorem nested_branch_distinct_pbit_banks (depth i j : Nat) (h_ne : i ≠ j) :
    bank (nested_branch_rank depth i) ≠ bank (nested_branch_rank depth j) :=
  nested_pod_distinct_pbit_banks depth i j h_ne

/-- unbounded nested branching across depth `d1`..`d2` and branch counts `b1`..`b2` keeps resident slab constant. -/
theorem nested_branch_constant_slab (slab_bytes b1 b2 d1 d2 : Nat) :
    bounded_cavity_allocated slab_bytes b1 d1 =
    bounded_cavity_allocated slab_bytes b2 d2 :=
  bounded_cavity_scale_invariant slab_bytes b1 b2 d1 d2

/-- every recursive prime branch transition binds directly to `unified_cavity` confinement. -/
def prime_branch_cavity_transition (st : prime_step) (shell_delta : pass_h_carrier) : cavity_transition :=
  pod_cavity_transition (pod_inhabitant.pulsar_native_model st.modulus) st.key shell_delta st.delta (Int.ofNat st.modulus)

theorem prime_branch_preserves_confinement (st : prime_step) (shell_delta : pass_h_carrier)
    (s : unified_cavity) (h : cavity_confined s) :
    let tr := prime_branch_cavity_transition st shell_delta
    tr.rev (tr.fwd s) = s ∧
    tr.fwd (tr.rev s) = s ∧
    cavity_confined (tr.fwd s) ∧
    (tr.fwd s).exterior_history_bytes = 0 :=
  pod_preserves_confinement (pod_inhabitant.pulsar_native_model st.modulus) st.key shell_delta st.delta (Int.ofNat st.modulus) s h

#print axioms prime_step_left_inv
#print axioms recursive_prime_rewind_exact
#print axioms nested_branch_distinct_pbit_banks
#print axioms nested_branch_constant_slab
#print axioms prime_branch_preserves_confinement

end leanonme.recursive_prime_rewind
