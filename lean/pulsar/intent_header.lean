import cavity_core

/-!
# intent_header — dual-ledger intent contract, hypothesis partition, and closed-lexicon work orders

proves immutability of original user intent across discovery refinements, fail-closed
rejection of continuity/criteria/rule-lock drift, strict candidate reduction under
discriminating hypothesis partitions, closed-lexicon rejection of unknown work-order
tokens, and confinement preservation when advancing `leanonme.cavity_core.unified_cavity`.
-/

namespace leanonme.intent_header

open leanonme.cavity_core
open leanonme.jolt_spec

/-- dual-ledger intent contract (`idekontrakt`) separating immutable original user intent
    from co-discovered refinements while pinning criteria, continuity chain, and rule lock. -/
structure dual_intent_contract where
  original_intent_hash : UInt64
  discovered_hash : UInt64
  criteria_hash : UInt64
  continuity_hash : UInt64
  rule_lock_hash : UInt64
  deriving DecidableEq, Repr

/-- finite active hypothesis candidate set for discriminating co-discovery (`idekompassen`). -/
structure hypothesis_set where
  candidates : List UInt64
  deriving DecidableEq, Repr

/-- single-line packed work order over a closed lexicon (`selfdev-t`). -/
structure closed_work_order where
  mandate_tag : String
  known_tokens : List String
  round_tokens : List String
  done_tokens : List String
  next_tokens : List String
  deriving DecidableEq, Repr

private theorem uint64_xor_right_inj {x y z : UInt64} (h : x ^^^ z = y ^^^ z) : x = y := by
  have h1 : (x ^^^ z) ^^^ z = (y ^^^ z) ^^^ z := congrArg (fun w => w ^^^ z) h
  apply UInt64.eq_of_toBitVec_eq
  have hbv := congrArg UInt64.toBitVec h1
  simpa [UInt64.toBitVec_xor, BitVec.xor_assoc] using hbv

private theorem uint64_xor_left_inj {x y z : UInt64} (h : z ^^^ x = z ^^^ y) : x = y := by
  have h1 : z ^^^ (z ^^^ x) = z ^^^ (z ^^^ y) := congrArg (fun w => z ^^^ w) h
  apply UInt64.eq_of_toBitVec_eq
  have hbv := congrArg UInt64.toBitVec h1
  simpa [UInt64.toBitVec_xor, BitVec.xor_assoc] using hbv

/-- bijective-per-lane continuity combiner binding original intent, discovered ledger,
    criteria, rule lock, and previous continuity link. -/
def mix_continuity (orig disc crit lock prev : UInt64) : UInt64 :=
  orig ^^^ disc ^^^ crit ^^^ lock ^^^ prev

/-- exact continuity verification predicate against a prior continuity link. -/
def continuity_matches (c : dual_intent_contract) (prev : UInt64) : Bool :=
  c.continuity_hash ==
    mix_continuity c.original_intent_hash c.discovered_hash c.criteria_hash c.rule_lock_hash prev

/-- full pinned contract verifier checking original intent, criteria, rule lock, and
    exact continuity digest simultaneously. -/
def contract_pinned_valid (c : dual_intent_contract)
    (expected_orig expected_crit expected_lock prev : UInt64) : Bool :=
  (c.original_intent_hash == expected_orig) &&
  (c.criteria_hash == expected_crit) &&
  (c.rule_lock_hash == expected_lock) &&
  continuity_matches c prev

/-- advance the discovered refinement ledger while keeping original intent, criteria,
    and rule lock invariant and chaining the previous continuity digest. -/
def refine_contract (c : dual_intent_contract) (new_discovered_hash : UInt64) :
    dual_intent_contract :=
  { c with
    discovered_hash := new_discovered_hash
    continuity_hash := mix_continuity c.original_intent_hash new_discovered_hash
      c.criteria_hash c.rule_lock_hash c.continuity_hash }

/-- apply a finite sequence of discovery refinements to a dual intent contract. -/
def refine_chain (c : dual_intent_contract) : List UInt64 → dual_intent_contract
  | [] => c
  | d :: rest => refine_chain (refine_contract c d) rest

/-- theorem i1: advancing refinements preserves `original_intent_hash` identically. -/
theorem original_intent_immutable (c : dual_intent_contract) (new_discovered_hash : UInt64) :
    (refine_contract c new_discovered_hash).original_intent_hash = c.original_intent_hash := rfl

/-- corollary i1b: any finite chain of refinements preserves `original_intent_hash`. -/
theorem original_intent_immutable_chain (c : dual_intent_contract) (steps : List UInt64) :
    (refine_chain c steps).original_intent_hash = c.original_intent_hash := by
  induction steps generalizing c with
  | nil => rfl
  | cons d rest ih =>
    simpa [refine_chain, original_intent_immutable] using ih (refine_contract c d)

/-- theorem i2: altering `criteria_hash` or `rule_lock_hash` breaks exact continuity
    verification fail-closed. -/
theorem continuity_drift_rejected (c : dual_intent_contract) (prev crit' lock' : UInt64)
    (h_valid : continuity_matches c prev = true)
    (h_crit : crit' ≠ c.criteria_hash)
    (h_lock : lock' ≠ c.rule_lock_hash) :
    continuity_matches { c with criteria_hash := crit' } prev = false ∧
    continuity_matches { c with rule_lock_hash := lock' } prev = false := by
  have h_eq : c.continuity_hash =
      mix_continuity c.original_intent_hash c.discovered_hash c.criteria_hash c.rule_lock_hash prev := by
    simpa [continuity_matches] using h_valid
  constructor
  · unfold continuity_matches
    apply beq_false_of_ne
    intro h_same
    have h_mix :
        mix_continuity c.original_intent_hash c.discovered_hash crit' c.rule_lock_hash prev =
        mix_continuity c.original_intent_hash c.discovered_hash c.criteria_hash c.rule_lock_hash prev :=
      h_same.symm.trans h_eq
    unfold mix_continuity at h_mix
    have h1 := uint64_xor_right_inj h_mix
    have h2 := uint64_xor_right_inj h1
    have h3 := uint64_xor_left_inj h2
    exact h_crit h3
  · unfold continuity_matches
    apply beq_false_of_ne
    intro h_same
    have h_mix :
        mix_continuity c.original_intent_hash c.discovered_hash c.criteria_hash lock' prev =
        mix_continuity c.original_intent_hash c.discovered_hash c.criteria_hash c.rule_lock_hash prev :=
      h_same.symm.trans h_eq
    unfold mix_continuity at h_mix
    have h1 := uint64_xor_right_inj h_mix
    have h2 := uint64_xor_left_inj h1
    exact h_lock h2

/-- corollary i2b: even with a recomputed continuity digest, drifting criteria, rule lock,
    or original intent against pinned values fails closed. -/
theorem pinned_contract_rejects_drift (c : dual_intent_contract)
    (expected_orig expected_crit expected_lock prev : UInt64)
    (h_drift : c.original_intent_hash ≠ expected_orig ∨
               c.criteria_hash ≠ expected_crit ∨
               c.rule_lock_hash ≠ expected_lock) :
    contract_pinned_valid c expected_orig expected_crit expected_lock prev = false := by
  rcases h_drift with h_o | h_c | h_l
  · have hbo : (c.original_intent_hash == expected_orig) = false := beq_false_of_ne h_o
    simp [contract_pinned_valid, hbo]
  · have hbc : (c.criteria_hash == expected_crit) = false := beq_false_of_ne h_c
    simp [contract_pinned_valid, hbc]
  · have hbl : (c.rule_lock_hash == expected_lock) = false := beq_false_of_ne h_l
    simp [contract_pinned_valid, hbl]

/-- cardinality of an active hypothesis set. -/
def hypothesis_set.size (h : hypothesis_set) : Nat := h.candidates.length

/-- partition a hypothesis set by a discriminating boolean question. -/
def split_hypotheses (h : hypothesis_set) (q : UInt64 → Bool) :
    hypothesis_set × hypothesis_set :=
  (⟨h.candidates.filter q⟩, ⟨h.candidates.filter (fun x => !(q x))⟩)

private theorem filter_partition_length {α : Type} (xs : List α) (p : α → Bool) :
    (xs.filter p).length + (xs.filter (fun x => !(p x))).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    cases hp : p x <;> simp [List.filter, hp] <;> omega

/-- theorem i3: a discriminating question splitting `n` hypotheses into two nonempty
    partitions strictly shrinks the active candidate set (`a < a + b` and `b < a + b`)
    while conserving total candidates (`a + b = h.size`). -/
theorem partition_reduces_candidates (h : hypothesis_set) (q : UInt64 → Bool)
    (a b : Nat)
    (ha_eq : (split_hypotheses h q).1.size = a)
    (hb_eq : (split_hypotheses h q).2.size = b)
    (ha_pos : 0 < a) (hb_pos : 0 < b) :
    a + b = h.size ∧ a < a + b ∧ b < a + b := by
  have hsum : a + b = h.size := by
    rw [← ha_eq, ← hb_eq]
    simpa [split_hypotheses, hypothesis_set.size] using filter_partition_length h.candidates q
  exact ⟨hsum, by omega, by omega⟩

/-- flatten every token carried by a packed single-line work order. -/
def closed_work_order.all_tokens (wo : closed_work_order) : List String :=
  wo.mandate_tag :: (wo.known_tokens ++ wo.round_tokens ++ wo.done_tokens ++ wo.next_tokens)

/-- closed-lexicon validator requiring every work-order token to inhabit `lexicon`. -/
def work_order_in_lexicon (lexicon : List String) (wo : closed_work_order) : Bool :=
  wo.all_tokens.all (fun tok => lexicon.contains tok)

/-- theorem i4: any work-order token absent from the closed lexicon returns `false`. -/
theorem closed_lexicon_rejects_unknown (lexicon : List String) (wo : closed_work_order)
    (tok : String) (h_in : tok ∈ wo.all_tokens) (h_absent : tok ∉ lexicon) :
    work_order_in_lexicon lexicon wo = false := by
  unfold work_order_in_lexicon
  cases hall : wo.all_tokens.all (fun t => lexicon.contains t) with
  | false => rfl
  | true =>
    have hmem : lexicon.contains tok = true := (List.all_eq_true.mp hall) tok h_in
    simp only [List.contains_iff_mem] at hmem
    exact False.elim (h_absent hmem)

/-- pack two 64-bit contract digests into one 16-byte `pass_h_carrier` delta. -/
def contract_carrier (lo hi : UInt64) : pass_h_carrier :=
  ⟨lo.toUInt32, (lo >>> 32).toUInt32, hi.toUInt32, (hi >>> 32).toUInt32⟩

/-- advance a `unified_cavity` using a verified intent header; fails closed (identity)
    whenever continuity verification fails. -/
def intent_cavity_step (c : dual_intent_contract) (prev : UInt64)
    (dlight dphase : Int) (dgen : UInt64) (s : unified_cavity) : unified_cavity :=
  if continuity_matches c prev then
    coupled_step_fwd
      (contract_carrier c.original_intent_hash c.continuity_hash)
      (contract_carrier c.criteria_hash c.rule_lock_hash)
      dlight dphase dgen s
  else
    s

/-- exact two-sided reversible `cavity_transition` bound to a verified intent header. -/
def intent_cavity_transition (c : dual_intent_contract) (prev : UInt64)
    (dlight dphase : Int) (dgen : UInt64) : cavity_transition where
  fwd := intent_cavity_step c prev dlight dphase dgen
  rev := fun s =>
    if continuity_matches c prev then
      coupled_step_rev
        (contract_carrier c.original_intent_hash c.continuity_hash)
        (contract_carrier c.criteria_hash c.rule_lock_hash)
        dlight dphase dgen s
    else
      s
  h_left_inv := by
    intro s
    cases hm : continuity_matches c prev with
    | false => simp [intent_cavity_step, hm]
    | true =>
      simpa [intent_cavity_step, hm, coupled_cavity_transition] using
        (coupled_cavity_transition
          (contract_carrier c.original_intent_hash c.continuity_hash)
          (contract_carrier c.criteria_hash c.rule_lock_hash)
          dlight dphase dgen).h_left_inv s
  h_right_inv := by
    intro s
    cases hm : continuity_matches c prev with
    | false => simp [intent_cavity_step, hm]
    | true =>
      simpa [intent_cavity_step, hm, coupled_cavity_transition] using
        (coupled_cavity_transition
          (contract_carrier c.original_intent_hash c.continuity_hash)
          (contract_carrier c.criteria_hash c.rule_lock_hash)
          dlight dphase dgen).h_right_inv s
  h_preserves_confinement := by
    intro s h_conf
    cases hm : continuity_matches c prev with
    | false => simpa [intent_cavity_step, hm] using h_conf
    | true =>
      simpa [intent_cavity_step, hm, coupled_cavity_transition] using
        (coupled_cavity_transition
          (contract_carrier c.original_intent_hash c.continuity_hash)
          (contract_carrier c.criteria_hash c.rule_lock_hash)
          dlight dphase dgen).h_preserves_confinement s h_conf

/-- theorem i5: advancing a `leanonme.cavity_core.unified_cavity` with a valid intent
    header preserves `cavity_confined`. -/
theorem intent_header_preserves_cavity (c : dual_intent_contract) (prev : UInt64)
    (dlight dphase : Int) (dgen : UInt64) (s : unified_cavity)
    (h_valid : continuity_matches c prev = true)
    (h_conf : cavity_confined s) :
    cavity_confined (intent_cavity_step c prev dlight dphase dgen s) := by
  simpa [intent_cavity_transition, intent_cavity_step, h_valid] using
    (intent_cavity_transition c prev dlight dphase dgen).h_preserves_confinement s h_conf

#print axioms original_intent_immutable
#print axioms original_intent_immutable_chain
#print axioms continuity_drift_rejected
#print axioms pinned_contract_rejects_drift
#print axioms partition_reduces_candidates
#print axioms closed_lexicon_rejects_unknown
#print axioms intent_cavity_transition
#print axioms intent_header_preserves_cavity

end leanonme.intent_header
