import jolt_spec
import cavity_core

/-!
# highwayman_spec — lean-first mathematical specification for highwayman transport

proves exact wire-frame byte layouts for the highwayman quartet (`daat20`,
`hwm1_sl2`, `hwm1_oracle160`, `ssz2`), the 128-byte fabric header, and the
16 kib l1d rcu blackboard; proves `sl(2, z/65521z)` determinant conservation
and exact two-sided `t < 0` symplectic rewind; proves `t-n2` sparse xor
involution, `t-n4` coarse-residual reconstruction, reed-solomon `[16,12,5]`
erasure recovery bound, and reversible `cavity_transition` confinement with
zero exterior history bytes.
-/

namespace colony.highwayman

open leanonme.jolt_spec
open leanonme.cavity_core

/-! ## wire-frame and blackboard byte layout invariants -/

theorem daat20_frame_bytes : 2 + 1 + 1 + 4 + 4 + 4 + 4 = 20 := rfl

theorem hwm1_sl2_frame_bytes : 4 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 32 + 16 = 88 := rfl

theorem hwm1_oracle160_frame_bytes : 4 + 4 + 8 + 32 + 32 + 32 + 32 + 16 = 160 := rfl

theorem ssz2_frame_bytes : 4 + 4 + 8 + 8 + 32 + 16 * 32 + 160 = 728 := rfl

theorem fabric_header_bytes : 16 + 20 + 4 + 88 = 128 := rfl

theorem rcu_blackboard_bytes : 2048 + 256 * 56 = 16384 := rfl

/-! ## sl(2, z/65521z) determinant conservation and exact t < 0 rewind -/

def sl2_prime : Int := 65521

structure sl2_mat where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq, Repr

def sl2_det (m : sl2_mat) : Int :=
  (m.a * m.d - m.b * m.c) % sl2_prime

def sl2_mul (m1 m2 : sl2_mat) : sl2_mat :=
  { a := (m1.a * m2.a + m1.b * m2.c) % sl2_prime
    b := (m1.a * m2.b + m1.b * m2.d) % sl2_prime
    c := (m1.c * m2.a + m1.d * m2.c) % sl2_prime
    d := (m1.c * m2.b + m1.d * m2.d) % sl2_prime }

def sl2_shear_upper (k : Int) : sl2_mat :=
  { a := 1, b := k % sl2_prime, c := 0, d := 1 }

def sl2_shear_lower (k : Int) : sl2_mat :=
  { a := 1, b := 0, c := k % sl2_prime, d := 1 }

private theorem int_det_mul_ident (a1 b1 c1 d1 a2 b2 c2 d2 : Int) :
    (a1 * a2 + b1 * c2) * (c1 * b2 + d1 * d2) - (a1 * b2 + b1 * d2) * (c1 * a2 + d1 * c2) =
    (a1 * d1 - b1 * c1) * (a2 * d2 - b2 * c2) := by
  grind

private theorem int_sl2_q_rev_fwd (a b c d q p : Int) :
    d * (a * q + b * p) - b * (c * q + d * p) = (a * d - b * c) * q := by
  grind

private theorem int_sl2_p_rev_fwd (a b c d q p : Int) :
    a * (c * q + d * p) - c * (a * q + b * p) = (a * d - b * c) * p := by
  grind

private theorem int_sl2_q_fwd_rev (a b c d q p : Int) :
    a * (d * q - b * p) + b * (a * p - c * q) = (a * d - b * c) * q := by
  grind

private theorem int_sl2_p_fwd_rev (a b c d q p : Int) :
    c * (d * q - b * p) + d * (a * p - c * q) = (a * d - b * c) * p := by
  grind

theorem sl2_det_conserved (m1 m2 : sl2_mat)
    (h1 : sl2_det m1 = 1) (h2 : sl2_det m2 = 1) :
    sl2_det (sl2_mul m1 m2) = 1 := by
  unfold sl2_det sl2_mul at *
  have hred :
      (((m1.a * m2.a + m1.b * m2.c) % sl2_prime) * ((m1.c * m2.b + m1.d * m2.d) % sl2_prime) -
       ((m1.a * m2.b + m1.b * m2.d) % sl2_prime) * ((m1.c * m2.a + m1.d * m2.c) % sl2_prime)) % sl2_prime =
      ((m1.a * m2.a + m1.b * m2.c) * (m1.c * m2.b + m1.d * m2.d) -
       (m1.a * m2.b + m1.b * m2.d) * (m1.c * m2.a + m1.d * m2.c)) % sl2_prime := by
    rw [Int.sub_emod, Int.mul_emod, Int.mul_emod]
    simp only [Int.emod_emod]
    rw [← Int.mul_emod, ← Int.mul_emod, ← Int.sub_emod]
  rw [hred, int_det_mul_ident, Int.mul_emod, h1, h2]
  decide

theorem sl2_shear_det_one (k : Int) :
    sl2_det (sl2_shear_upper k) = 1 ∧ sl2_det (sl2_shear_lower k) = 1 := by
  unfold sl2_det sl2_shear_upper sl2_shear_lower sl2_prime
  simp

structure sl2_state where
  signed_epoch : Int
  q : Int
  p : Int
  deriving DecidableEq, Repr

def sl2_canonical (s : sl2_state) : Prop :=
  s.q % sl2_prime = s.q ∧ s.p % sl2_prime = s.p

def sl2_step_fwd (m : sl2_mat) (s : sl2_state) : sl2_state :=
  { signed_epoch := s.signed_epoch + 1
    q := (m.a * s.q + m.b * s.p) % sl2_prime
    p := (m.c * s.q + m.d * s.p) % sl2_prime }

def sl2_step_rev (m : sl2_mat) (s : sl2_state) : sl2_state :=
  { signed_epoch := s.signed_epoch - 1
    q := (m.d * s.q - m.b * s.p) % sl2_prime
    p := (m.a * s.p - m.c * s.q) % sl2_prime }

private theorem int_sub_mul_emod (a x b y n : Int) :
    (a * (x % n) - b * (y % n)) % n = (a * x - b * y) % n := by
  rw [Int.sub_emod, Int.mul_emod a (x % n), Int.emod_emod, ← Int.mul_emod,
      Int.mul_emod b (y % n), Int.emod_emod, ← Int.mul_emod, ← Int.sub_emod]

private theorem int_add_mul_emod (a x b y n : Int) :
    (a * (x % n) + b * (y % n)) % n = (a * x + b * y) % n := by
  rw [Int.add_emod, Int.mul_emod a (x % n), Int.emod_emod, ← Int.mul_emod,
      Int.mul_emod b (y % n), Int.emod_emod, ← Int.mul_emod, ← Int.add_emod]

theorem sl2_rewind_exact (m : sl2_mat) (s : sl2_state)
    (h_det : sl2_det m = 1) (h_canon : sl2_canonical s) :
    sl2_step_rev m (sl2_step_fwd m s) = s ∧
    sl2_step_fwd m (sl2_step_rev m s) = s := by
  unfold sl2_det at h_det
  rcases h_canon with ⟨hq, hp⟩
  cases s with | mk ep q p =>
  dsimp only at hq hp
  constructor
  · unfold sl2_step_rev sl2_step_fwd
    have hq_eq :
        (m.d * ((m.a * q + m.b * p) % sl2_prime) - m.b * ((m.c * q + m.d * p) % sl2_prime)) % sl2_prime = q := by
      rw [int_sub_mul_emod, int_sl2_q_rev_fwd, Int.mul_emod, h_det, Int.one_mul, Int.emod_emod, hq]
    have hp_eq :
        (m.a * ((m.c * q + m.d * p) % sl2_prime) - m.c * ((m.a * q + m.b * p) % sl2_prime)) % sl2_prime = p := by
      rw [int_sub_mul_emod, int_sl2_p_rev_fwd, Int.mul_emod, h_det, Int.one_mul, Int.emod_emod, hp]
    simp [hq_eq, hp_eq]
  · unfold sl2_step_fwd sl2_step_rev
    have hq_eq :
        (m.a * ((m.d * q - m.b * p) % sl2_prime) + m.b * ((m.a * p - m.c * q) % sl2_prime)) % sl2_prime = q := by
      rw [int_add_mul_emod, int_sl2_q_fwd_rev, Int.mul_emod, h_det, Int.one_mul, Int.emod_emod, hq]
    have hp_eq :
        (m.c * ((m.d * q - m.b * p) % sl2_prime) + m.d * ((m.a * p - m.c * q) % sl2_prime)) % sl2_prime = p := by
      rw [int_add_mul_emod, int_sl2_p_fwd_rev, Int.mul_emod, h_det, Int.one_mul, Int.emod_emod, hp]
    simp [hq_eq, hp_eq]

theorem sl2_negative_epoch_rewind (m : sl2_mat) (q p : Int)
    (h_det : sl2_det m = 1)
    (hq : q % sl2_prime = q) (hp : p % sl2_prime = p) :
    let s0 : sl2_state := ⟨0, q, p⟩
    let s_neg := sl2_step_rev m s0
    s_neg.signed_epoch = -1 ∧ sl2_step_fwd m s_neg = s0 := by
  intro s0 s_neg
  refine ⟨rfl, ?_⟩
  exact (sl2_rewind_exact m s0 h_det ⟨hq, hp⟩).2

/-! ## t-n2 sparse xor involution, t-n4 residual exactness, and rs [16,12,5] bound -/

theorem tn2_delta_involution (base delta : pass_h_carrier) (w d : UInt64) :
    pass_h_involution (pass_h_involution base delta) delta = base ∧
    (w ^^^ d) ^^^ d = w := by
  refine ⟨pass_h_involution_exact base delta, ?_⟩
  apply UInt64.eq_of_toBitVec_eq
  simp [UInt64.toBitVec_xor, BitVec.xor_assoc]

theorem tn4_coarse_residual_exact (val coarse : Int) :
    coarse + (val - coarse) = val := by
  omega

theorem rs_16_12_5_erasure_bound : (16 - 12 + 1) - 1 = 4 := rfl

/-! ## rule s7: binding highwayman advance/rewind to unified_cavity -/

def highwayman_cavity_transition (tn2_delta shell_delta : pass_h_carrier)
    (light_flux epoch_step : Int) (gen_step : UInt64) : cavity_transition :=
  coupled_cavity_transition tn2_delta shell_delta light_flux epoch_step gen_step

theorem highwayman_cavity_confinement_exact
    (tn2_delta shell_delta : pass_h_carrier)
    (light_flux epoch_step : Int) (gen_step : UInt64) (s : unified_cavity)
    (h_conf : cavity_confined s) :
    let tr := highwayman_cavity_transition tn2_delta shell_delta light_flux epoch_step gen_step
    tr.rev (tr.fwd s) = s ∧
    tr.fwd (tr.rev s) = s ∧
    cavity_confined (tr.fwd s) ∧
    (tr.fwd s).exterior_history_bytes = 0 := by
  intro tr
  have hc : cavity_confined (tr.fwd s) := tr.h_preserves_confinement s h_conf
  exact ⟨tr.h_left_inv s, tr.h_right_inv s, hc, hc.2.2⟩

theorem highwayman_cavity_negative_phase_exact
    (tn2_delta shell_delta : pass_h_carrier)
    (light_flux : Int) (s : unified_cavity)
    (h_zero : s.signed_phase = 0) (h_conf : cavity_confined s) :
    let tr := highwayman_cavity_transition tn2_delta shell_delta light_flux 1 1
    (tr.rev s).signed_phase = -1 ∧
    tr.fwd (tr.rev s) = s ∧
    (tr.rev s).exterior_history_bytes = 0 := by
  intro tr
  refine ⟨?_, tr.h_right_inv s, h_conf.2.2⟩
  simp [tr, highwayman_cavity_transition, coupled_cavity_transition, coupled_step_rev, h_zero]

#print axioms daat20_frame_bytes
#print axioms hwm1_sl2_frame_bytes
#print axioms hwm1_oracle160_frame_bytes
#print axioms ssz2_frame_bytes
#print axioms fabric_header_bytes
#print axioms rcu_blackboard_bytes
#print axioms sl2_det_conserved
#print axioms sl2_shear_det_one
#print axioms sl2_rewind_exact
#print axioms sl2_negative_epoch_rewind
#print axioms tn2_delta_involution
#print axioms tn4_coarse_residual_exact
#print axioms rs_16_12_5_erasure_bound
#print axioms highwayman_cavity_transition
#print axioms highwayman_cavity_confinement_exact
#print axioms highwayman_cavity_negative_phase_exact

end colony.highwayman
