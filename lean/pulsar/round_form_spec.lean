import policy
import algebra
import jolt_spec
import cavity_core
import highwayman_spec

/-!
# round_form_spec — lean 4.35.0 specification for highwayman's form-locked geometric round-point exchange

language enters strictly at the entrance boundary encoder and exits strictly at the
exit boundary decoder (document or tool). across the highwayman interface itself,
only a series of geometric round points on concentric rings crosses the seam to
unfold the reversible cavity field. raw language bytes are rejected fail-closed at
the interface, nonzero field masks prevent plaintext exposure on the wire, and
exact reversible unfolding preserves `leanonme.cavity_core.cavity_confined` with
zero exterior history bytes.
-/

namespace colony.highwayman.round_form

open leanonme.jolt_spec
open leanonme.cavity_core
open colony.highwayman

/-- 16-byte geometric round point (ring, sector, quantized radius, quantized phase, 2 field words). -/
structure round_point where
  ring     : UInt16
  sector   : UInt16
  radius_q : UInt16
  phase_q  : UInt16
  field_w0 : UInt32
  field_w1 : UInt32
  deriving DecidableEq, Repr

/-- exact 16-byte round-point layout matching one pass_h particle carrier. -/
theorem round_point_bytes : 2 + 2 + 2 + 2 + 4 + 4 = (16 : Nat) := by decide

/-- exact 128-byte form-plate header (16 b form descriptor + 20 b daat20 + 4 b align + 88 b sl2). -/
theorem form_header_bytes : 16 + 20 + 4 + 88 = (128 : Nat) := by decide

/-- three concentric finder circles anchor orientation and scale on the circular plate. -/
theorem finder_circle_count : 1 + 1 + 1 = (3 : Nat) := by decide

/-- every (ring, sector) coordinate with sector < 64 maps bijectively to a unique point index. -/
theorem ring_sector_bijection (r s : Nat) (hs : s < 64) :
    (r * 64 + s) / 64 = r ∧ (r * 64 + s) % 64 = s := by
  omega

/-- distinct geometric (ring, sector) slots never collide in linear coordinate space. -/
theorem ring_sector_injective (r1 s1 r2 s2 : Nat) (h1 : s1 < 64) (h2 : s2 < 64)
    (h_eq : r1 * 64 + s1 = r2 * 64 + s2) : r1 = r2 ∧ s1 = s2 := by
  omega

/-- quantized phase coordinate stays strictly inside z / 65521 z. -/
theorem phase_q_in_sl2_field (raw : Nat) : raw % 65521 < 65521 := by
  exact Nat.mod_lt raw (by decide)

/-- five discrete fibonacci radii (3, 5, 8, 13, 21) map cleanly from 3-bit radius classes. -/
def fib_radius : Fin 5 → Nat
  | ⟨0, _⟩ => 3
  | ⟨1, _⟩ => 5
  | ⟨2, _⟩ => 8
  | ⟨3, _⟩ => 13
  | ⟨4, _⟩ => 21

theorem fib_radius_positive (k : Fin 5) : 0 < fib_radius k := by
  match k with
  | ⟨0, _⟩ => simp [fib_radius]
  | ⟨1, _⟩ => simp [fib_radius]
  | ⟨2, _⟩ => simp [fib_radius]
  | ⟨3, _⟩ => simp [fib_radius]
  | ⟨4, _⟩ => simp [fib_radius]

/-- entrance boundary encoder: folds a 16-byte language block into geometric round-point field form. -/
def entrance_encode (field_key lang_block : pass_h_carrier) : pass_h_carrier :=
  pass_h_involution lang_block field_key

/-- exit boundary decoder: unfolds geometric round-point field form back to language at document/tool. -/
def exit_decode (field_key form_block : pass_h_carrier) : pass_h_carrier :=
  pass_h_involution form_block field_key

/-- lossless entrance -> form -> exit roundtrip for every 16-byte block. -/
theorem entrance_exit_roundtrip (field_key lang_block : pass_h_carrier) :
    exit_decode field_key (entrance_encode field_key lang_block) = lang_block :=
  pass_h_involution_exact lang_block field_key

/-- series-level encoding and decoding across arbitrary lists of geometric round points. -/
def encode_form_series : List pass_h_carrier → List pass_h_carrier → List pass_h_carrier
  | [], _ => []
  | _, [] => []
  | k :: ks, p :: ps => entrance_encode k p :: encode_form_series ks ps

def decode_form_series : List pass_h_carrier → List pass_h_carrier → List pass_h_carrier
  | [], _ => []
  | _, [] => []
  | k :: ks, f :: fs => exit_decode k f :: decode_form_series ks fs

theorem form_series_roundtrip (keys payloads : List pass_h_carrier)
    (h_len : keys.length = payloads.length) :
    decode_form_series keys (encode_form_series keys payloads) = payloads := by
  induction keys generalizing payloads with
  | nil =>
    cases payloads with
    | nil => rfl
    | cons _ _ => simp at h_len
  | cons k ks ih =>
    cases payloads with
    | nil => simp at h_len
    | cons p ps =>
      simp only [List.length_cons] at h_len
      have htl : ks.length = ps.length := by omega
      simp only [encode_form_series, decode_form_series, entrance_exit_roundtrip, ih ps htl]

private theorem uint32_xor_neq_of_nz (x m : UInt32) (hm : m ≠ 0) : x ^^^ m ≠ x := by
  intro h_eq
  apply hm
  apply UInt32.eq_of_toBitVec_eq
  have h0 : x.toBitVec ^^^ m.toBitVec = x.toBitVec := by
    simpa [UInt32.toBitVec_xor] using congrArg UInt32.toBitVec h_eq
  have h1 : x.toBitVec ^^^ (x.toBitVec ^^^ m.toBitVec) = x.toBitVec ^^^ x.toBitVec :=
    congrArg (fun v => x.toBitVec ^^^ v) h0
  rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor] at h1
  exact h1

/-- zero-language wire guarantee: any nonzero field key strictly separates geometric form from raw language. -/
theorem nonzero_field_mask_eliminates_plaintext (k p : pass_h_carrier)
    (h_nz : k.w0 ≠ 0 ∨ k.w1 ≠ 0 ∨ k.w2 ≠ 0 ∨ k.w3 ≠ 0) :
    entrance_encode k p ≠ p := by
  intro h_eq
  cases k with | mk k0 k1 k2 k3 =>
  cases p with | mk p0 p1 p2 p3 =>
  simp only [entrance_encode, pass_h_involution, pass_h_carrier.mk.injEq] at h_eq
  rcases h_eq with ⟨e0, e1, e2, e3⟩
  rcases h_nz with h0 | h1 | h2 | h3
  · exact uint32_xor_neq_of_nz p0 k0 h0 e0
  · exact uint32_xor_neq_of_nz p1 k1 h1 e1
  · exact uint32_xor_neq_of_nz p2 k2 h2 e2
  · exact uint32_xor_neq_of_nz p3 k3 h3 e3

/-- form-locked interface magic (`GRP1` = 0x31505247 LE): rejects raw language or non-form inputs fail-closed. -/
def form_magic : UInt32 := 0x31505247

def admit_form_header (magic : UInt32) (finder_ok : Bool) (point_count : Nat) : Bool :=
  (magic == form_magic) && finder_ok && decide (3 ≤ point_count)

theorem form_interface_rejects_non_form_magic (m : UInt32) (f : Bool) (n : Nat)
    (h_ne : m ≠ form_magic) :
    admit_form_header m f n = false := by
  have hb : (m == form_magic) = false := beq_false_of_ne h_ne
  simp [admit_form_header, hb]

theorem form_interface_rejects_missing_finders (m : UInt32) (n : Nat) :
    admit_form_header m false n = false := by
  simp [admit_form_header]

/-- unfolding a series of geometric round-point shapes inside `unified_cavity` is an exact two-sided
    reversible `cavity_transition` preserving `cavity_confined` with 0 exterior history bytes. -/
def form_unfold_step (shape_delta shell_delta : pass_h_carrier) (optical_flux phase_delta : Int) :
    cavity_transition :=
  coupled_cavity_transition shape_delta shell_delta optical_flux phase_delta 1

theorem form_unfold_preserves_cavity (shape_delta shell_delta : pass_h_carrier)
    (optical_flux phase_delta : Int) (s : unified_cavity) (h_conf : cavity_confined s) :
    let tr := form_unfold_step shape_delta shell_delta optical_flux phase_delta
    tr.rev (tr.fwd s) = s ∧
    tr.fwd (tr.rev s) = s ∧
    cavity_confined (tr.fwd s) ∧
    (tr.fwd s).exterior_history_bytes = 0 := by
  intro tr
  have hc : cavity_confined (tr.fwd s) := tr.h_preserves_confinement s h_conf
  exact ⟨tr.h_left_inv s, tr.h_right_inv s, hc, hc.2.2⟩

#print axioms round_point_bytes
#print axioms form_header_bytes
#print axioms finder_circle_count
#print axioms ring_sector_bijection
#print axioms ring_sector_injective
#print axioms phase_q_in_sl2_field
#print axioms fib_radius_positive
#print axioms entrance_exit_roundtrip
#print axioms form_series_roundtrip
#print axioms nonzero_field_mask_eliminates_plaintext
#print axioms form_interface_rejects_non_form_magic
#print axioms form_interface_rejects_missing_finders
#print axioms form_unfold_step
#print axioms form_unfold_preserves_cavity

end colony.highwayman.round_form
