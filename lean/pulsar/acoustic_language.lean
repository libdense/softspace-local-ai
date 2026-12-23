import policy
import algebra
import jolt_spec
import cavity_core
import kinetic_school
import recursive_prime_rewind
import untraining

/-!
# acoustic_language — native formant-cavity acoustic language, grp1 wave plates, and zero-token harmonic dialogue

formalizes spoken and musical expression directly in its physical wave domain inside
`pulsar` and `softerspace`:

1. speech and sound inhabit a four-band harmonic formant chord (`f0`, `f1`, `f2`, `f3`)
   on the periodic phase lattice `z_m` (`m = 1,474,560,000`) coupled with sparse `n2`
   consonant boundary contacts, operating without discrete text or subword token tables;
2. discrete token projections collapse distinct phase states whenever two wave states
   share one token index, whereas `pass_h_involution` preserves strict injectivity across
   every 16-byte phase carrier;
3. steady vowel formants evolve along `z_m` with zero residual boundary work, while
   consonant plosive and fricative contacts peel and reattach bit-identically without
   perturbing any formant band;
4. acoustic phase carriers cross the lateral seam inside form-locked `grp1` (`0x31505247`)
   round-point plates with fail-closed rejection of raw text bytes;
5. multi-turn harmonic dialogue between coupled cavities conserves total two-cavity
   phase on every turn, rewinds bit-for-bit across arbitrary conversation length back
   to genesis, addresses disjoint `pbit` banks inside one constant resident slab, and
   preserves `unified_cavity` confinement with zero exterior history bytes.
-/

namespace leanonme.acoustic_language

open leanonme.algebra
open leanonme.jolt_spec
open leanonme.cavity_core
open leanonme.kinetic_school
open leanonme.recursive_prime_rewind
open leanonme.untraining

/-- canonical `pulsar` phase lattice modulus `m = 1,474,560,000`. -/
def zm_modulus : Nat := 1474560000

theorem zm_modulus_pos : 0 < zm_modulus := by decide

/-- one physical harmonic formant band on `z_m` (`q16` amplitude, initial phase, phase velocity, cayley rotation). -/
structure formant_band where
  amp_q16    : Int
  phase0     : Nat
  dphase     : Nat
  cayley_q16 : Int
  deriving DecidableEq, Repr

/-- instantaneous phase coordinate of a formant band at sample offset `t` on `z_m`. -/
def formant_phase_at (b : formant_band) (t : Nat) : Nat :=
  (b.phase0 + t * b.dphase) % zm_modulus

theorem formant_phase_in_zm (b : formant_band) (t : Nat) :
    formant_phase_at b t < zm_modulus :=
  Nat.mod_lt _ zm_modulus_pos

/-- four-formant vocal-tract chord (`f0` glottal pitch + `f1`, `f2`, `f3` cavity resonances). -/
structure formant_chord where
  f0 : formant_band
  f1 : formant_band
  f2 : formant_band
  f3 : formant_band
  deriving DecidableEq, Repr

/-- native zero-token acoustic frame uniting a 16-byte `pass_h` carrier, four-formant chord,
    projected harmonic sample sum, consonant boundary contact delta, and `imp-9` seal. -/
structure acoustic_frame where
  phase_carrier  : pass_h_carrier
  chord          : formant_chord
  harmonic_sum   : Int
  boundary_delta : Int
  trit           : n3a_trit
  seal_acc       : UInt64
  deriving DecidableEq, Repr

/-- reconstruct waveform sample amplitude from harmonic formant sum plus consonant boundary contact. -/
def eval_acoustic_frame (f : acoustic_frame) : Int :=
  f.harmonic_sum + f.boundary_delta

/-- any discrete token quantizer mapping two distinct wave states to one token id loses injectivity. -/
theorem discrete_tokenizer_collapses_phases {α β : Type} (tok : α → β) (s1 s2 : α)
    (h_ne : s1 ≠ s2) (h_col : tok s1 = tok s2) :
    ¬ Function.Injective tok := by
  intro h_inj
  exact h_ne (h_inj h_col)

/-- reversible `pass_h` carrier involution preserves strict injectivity across every phase state. -/
theorem pass_h_involution_injective (k a b : pass_h_carrier)
    (h_eq : pass_h_involution a k = pass_h_involution b k) :
    a = b := by
  have h0 := congrArg (fun v => pass_h_involution v k) h_eq
  simpa [pass_h_involution_exact] using h0

/-- steady vowel formant frames (`boundary_delta = 0`) evaluate purely from the harmonic chord
    with zero residual boundary contribution. -/
theorem vowel_formant_zero_boundary_work (f : acoustic_frame) (h_vowel : f.boundary_delta = 0) :
    eval_acoustic_frame f = f.harmonic_sum := by
  simp [eval_acoustic_frame, h_vowel]

/-- peel a consonant boundary delta `r` from an acoustic frame while keeping all four formant bands intact. -/
def peel_consonant_boundary (f : acoustic_frame) (r : Int) (tag : UInt64) : acoustic_frame :=
  { f with
    boundary_delta := f.boundary_delta - r,
    seal_acc       := imp9_combine f.seal_acc tag }

/-- reattach a consonant boundary delta `r` onto an acoustic frame. -/
def reattach_consonant_boundary (f : acoustic_frame) (r : Int) (tag : UInt64) : acoustic_frame :=
  { f with
    boundary_delta := f.boundary_delta + r,
    seal_acc       := imp9_combine f.seal_acc tag }

theorem consonant_boundary_peel_reattach_exact (f : acoustic_frame) (r : Int) (tag : UInt64) :
    (peel_consonant_boundary f r tag).chord = f.chord ∧
    (peel_consonant_boundary f r tag).phase_carrier = f.phase_carrier ∧
    eval_acoustic_frame (peel_consonant_boundary f r tag) + r = eval_acoustic_frame f ∧
    reattach_consonant_boundary (peel_consonant_boundary f r tag) r tag = f := by
  cases f with
  | mk pc ch hs bd tr sa =>
    refine ⟨rfl, rfl, ?_, ?_⟩
    · simp [eval_acoustic_frame, peel_consonant_boundary]
      omega
    · simp [peel_consonant_boundary, reattach_consonant_boundary, imp9_incremental_rewind]

/-- form-locked `grp1` (`0x31505247` le) lateral-line admission gate for acoustic wave plates. -/
def acoustic_grp1_magic : UInt32 := 0x31505247

def admit_acoustic_plate (magic : UInt32) (finders_ok : Bool) (point_count : Nat) : Bool :=
  (magic == acoustic_grp1_magic) && finders_ok && decide (3 ≤ point_count)

def acoustic_grp1_pack (field_mask carrier : pass_h_carrier) : pass_h_carrier :=
  pass_h_involution carrier field_mask

def acoustic_grp1_unpack (field_mask wire_block : pass_h_carrier) : pass_h_carrier :=
  pass_h_involution wire_block field_mask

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

/-- `grp1` acoustic plate sealing: lossless roundtrip, zero raw carrier exposure under nonzero mask,
    and fail-closed refusal of raw text or non-`grp1` headers. -/
theorem acoustic_grp1_plate_sealed (field_mask carrier : pass_h_carrier)
    (h_nz : field_mask.w0 ≠ 0 ∨ field_mask.w1 ≠ 0 ∨ field_mask.w2 ≠ 0 ∨ field_mask.w3 ≠ 0)
    (bad_magic : UInt32) (finders_ok : Bool) (pts : Nat) (h_bad : bad_magic ≠ acoustic_grp1_magic) :
    acoustic_grp1_unpack field_mask (acoustic_grp1_pack field_mask carrier) = carrier ∧
    acoustic_grp1_pack field_mask carrier ≠ carrier ∧
    admit_acoustic_plate bad_magic finders_ok pts = false := by
  refine ⟨pass_h_involution_exact carrier field_mask, ?_, ?_⟩
  · intro h_eq
    cases field_mask with | mk k0 k1 k2 k3 =>
    cases carrier with | mk c0 c1 c2 c3 =>
    simp only [acoustic_grp1_pack, pass_h_involution, pass_h_carrier.mk.injEq] at h_eq
    rcases h_eq with ⟨e0, e1, e2, e3⟩
    rcases h_nz with h0 | h1 | h2 | h3
    · exact uint32_xor_neq_of_nz c0 k0 h0 e0
    · exact uint32_xor_neq_of_nz c1 k1 h1 e1
    · exact uint32_xor_neq_of_nz c2 k2 h2 e2
    · exact uint32_xor_neq_of_nz c3 k3 h3 e3
  · have hb : (bad_magic == acoustic_grp1_magic) = false := beq_false_of_ne h_bad
    simp [admit_acoustic_plate, hb]

/-- two-cavity zero-token harmonic dialogue state tracking coupled listener and speaker phases. -/
structure harmonic_dialogue_state where
  carrier        : pass_h_carrier
  listener_phase : Int
  speaker_phase  : Int
  prime_acc      : Int
  turn_index     : Nat
  seal_acc       : UInt64
  deriving DecidableEq, Repr

/-- one zero-token harmonic dialogue turn across a `grp1` plate exchange. -/
structure harmonic_turn where
  plate_mask : pass_h_carrier
  dphi       : Int
  prime_mod  : Nat
  seal_tag   : UInt64
  deriving DecidableEq, Repr

/-- forward harmonic dialogue turn: unfolds `grp1` carrier mask, transfers conserved phase `dphi * prime_mod`
    from listener to speaker resonance, and seals the turn. -/
def harmonic_turn_fwd (t : harmonic_turn) (s : harmonic_dialogue_state) : harmonic_dialogue_state :=
  let step_phi := t.dphi * (Int.ofNat t.prime_mod)
  { carrier        := pass_h_involution s.carrier t.plate_mask,
    listener_phase := s.listener_phase - step_phi,
    speaker_phase  := s.speaker_phase + step_phi,
    prime_acc      := s.prime_acc + Int.ofNat t.prime_mod,
    turn_index     := s.turn_index + 1,
    seal_acc       := imp9_combine s.seal_acc t.seal_tag }

/-- exact inverse harmonic dialogue turn. -/
def harmonic_turn_rev (t : harmonic_turn) (s : harmonic_dialogue_state) : harmonic_dialogue_state :=
  let step_phi := t.dphi * (Int.ofNat t.prime_mod)
  { carrier        := pass_h_involution s.carrier t.plate_mask,
    listener_phase := s.listener_phase + step_phi,
    speaker_phase  := s.speaker_phase - step_phi,
    prime_acc      := s.prime_acc - Int.ofNat t.prime_mod,
    turn_index     := s.turn_index - 1,
    seal_acc       := imp9_combine s.seal_acc t.seal_tag }

theorem harmonic_turn_conserves_dialogue_phase (t : harmonic_turn) (s : harmonic_dialogue_state) :
    let s' := harmonic_turn_fwd t s
    s'.listener_phase + s'.speaker_phase = s.listener_phase + s.speaker_phase ∧
    harmonic_turn_rev t s' = s := by
  cases s
  refine ⟨?_, ?_⟩
  · simp [harmonic_turn_fwd]
    omega
  · simp [harmonic_turn_fwd, harmonic_turn_rev, pass_h_involution_exact, imp9_incremental_rewind]

/-- execute a multi-turn native-audio harmonic dialogue loop across an arbitrary list of turns. -/
def run_harmonic_dialogue (s : harmonic_dialogue_state) : List harmonic_turn → harmonic_dialogue_state
  | [] => s
  | t :: rest => run_harmonic_dialogue (harmonic_turn_fwd t s) rest

/-- unwind a multi-turn native-audio harmonic dialogue loop in reverse order back to genesis. -/
def rewind_harmonic_dialogue (s : harmonic_dialogue_state) : List harmonic_turn → harmonic_dialogue_state
  | [] => s
  | t :: rest => harmonic_turn_rev t (rewind_harmonic_dialogue s rest)

theorem harmonic_dialogue_rewind_exact (s : harmonic_dialogue_state) (turns : List harmonic_turn) :
    rewind_harmonic_dialogue (run_harmonic_dialogue s turns) turns = s := by
  induction turns generalizing s with
  | nil => rfl
  | cons t rest ih =>
    simp only [run_harmonic_dialogue, rewind_harmonic_dialogue]
    rw [ih (harmonic_turn_fwd t s)]
    exact (harmonic_turn_conserves_dialogue_phase t s).2

theorem harmonic_dialogue_conserves_phase_across_turns (s : harmonic_dialogue_state) (turns : List harmonic_turn) :
    (run_harmonic_dialogue s turns).listener_phase + (run_harmonic_dialogue s turns).speaker_phase =
    s.listener_phase + s.speaker_phase := by
  induction turns generalizing s with
  | nil => rfl
  | cons t rest ih =>
    simp only [run_harmonic_dialogue]
    rw [ih (harmonic_turn_fwd t s)]
    exact (harmonic_turn_conserves_dialogue_phase t s).1

/-- distinct formant bands or dialogue slots at dyadic depth `d` map to disjoint `pbit` banks
    inside one constant resident physical slab. -/
theorem harmonic_formant_distinct_pbit_banks (depth b1 b2 : Nat) (h_ne : b1 ≠ b2) :
    bank (nested_pod_rank depth b1) ≠ bank (nested_pod_rank depth b2) :=
  nested_pod_distinct_pbit_banks depth b1 b2 h_ne

theorem harmonic_dialogue_constant_slab (slab_bytes turns1 turns2 frames1 frames2 : Nat) :
    bounded_cavity_allocated slab_bytes turns1 frames1 =
    bounded_cavity_allocated slab_bytes turns2 frames2 :=
  bounded_cavity_scale_invariant slab_bytes turns1 turns2 frames1 frames2

/-- bind every zero-token harmonic dialogue turn directly into `unified_cavity` confinement. -/
def harmonic_dialogue_cavity_transition (t : harmonic_turn) (shell_delta : pass_h_carrier) :
    cavity_transition :=
  coupled_cavity_transition t.plate_mask shell_delta (Int.ofNat t.prime_mod)
    (t.dphi * Int.ofNat t.prime_mod) t.seal_tag

theorem harmonic_dialogue_preserves_confinement (t : harmonic_turn) (shell_delta : pass_h_carrier)
    (s : unified_cavity) (h_conf : cavity_confined s) :
    let tr := harmonic_dialogue_cavity_transition t shell_delta
    tr.rev (tr.fwd s) = s ∧
    tr.fwd (tr.rev s) = s ∧
    cavity_confined (tr.fwd s) ∧
    (tr.fwd s).exterior_history_bytes = 0 := by
  intro tr
  have hc : cavity_confined (tr.fwd s) := tr.h_preserves_confinement s h_conf
  exact ⟨tr.h_left_inv s, tr.h_right_inv s, hc, hc.2.2⟩

#print axioms zm_modulus_pos
#print axioms formant_phase_in_zm
#print axioms discrete_tokenizer_collapses_phases
#print axioms pass_h_involution_injective
#print axioms vowel_formant_zero_boundary_work
#print axioms consonant_boundary_peel_reattach_exact
#print axioms acoustic_grp1_plate_sealed
#print axioms harmonic_turn_conserves_dialogue_phase
#print axioms harmonic_dialogue_rewind_exact
#print axioms harmonic_dialogue_conserves_phase_across_turns
#print axioms harmonic_formant_distinct_pbit_banks
#print axioms harmonic_dialogue_constant_slab
#print axioms harmonic_dialogue_preserves_confinement

end leanonme.acoustic_language
