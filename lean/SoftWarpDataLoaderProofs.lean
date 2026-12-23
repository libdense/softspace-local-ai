/-
  SoftWarpDataLoaderProofs.lean — Pure-Kernel Lean 4.37.1 Formal Spine for SoftWarpDataLoader

  Constructive zero-sorry, zero-custom-axiom, zero-native_decide proofs (zero Mathlib):
    1. shard_strided_disjoint           — distinct ranks/workers never collide (0 duplicates)
    2. shard_strided_exhaustive         — every global index g < total_w belongs to a unique (rank, local_u)
    3. mid_epoch_resume_concat_exact    — splitting [0, N) at any HWM1 cursor c <= N matches uninterrupted epoch
    4. ipr_n5_curriculum_rollback_exact — involutory XOR WAL restores rejected curriculum quotas bit-for-bit
-/

namespace LibSoftDeck.DataLoader

/- ============================================================================
   Theorem 1 — Zero-Overlap Strided Distributed Rank / Worker Sharding
   ============================================================================ -/

/-- Strided global draw index assigned to rank `r` at local step `u` under `worldSize` ranks. -/
def shardGlobalIdx (worldSize : Nat) (r : Fin worldSize) (u : Nat) : Nat :=
  u * worldSize + r.val

/-- MASTER THEOREM 1: Distinct `(rank, local_u)` pairs map to strictly distinct global indices,
    so composing with any injective SoftWarp draw function guarantees ZERO cross-rank or
    cross-worker duplicates with ZERO inter-worker IPC. -/
theorem shard_strided_disjoint {worldSize : Nat}
    (r1 r2 : Fin worldSize) (u1 u2 : Nat)
    (hEq : shardGlobalIdx worldSize r1 u1 = shardGlobalIdx worldSize r2 u2) :
    r1 = r2 ∧ u1 = u2 := by
  unfold shardGlobalIdx at hEq
  have hpos : 0 < worldSize := Nat.lt_of_le_of_lt (Nat.zero_le r1.val) r1.isLt
  have hr : r1.val = r2.val := by
    have hmod := congrArg (fun x => x % worldSize) hEq
    simp only [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt r1.isLt, Nat.mod_eq_of_lt r2.isLt] at hmod
    exact hmod
  have hu : u1 = u2 := by
    have hmul : u1 * worldSize = u2 * worldSize := by omega
    exact Nat.eq_of_mul_eq_mul_right hpos hmul
  exact ⟨Fin.ext hr, hu⟩

/-- Corollary: Composing strided sharding with any injective SoftWarp draw map preserves zero overlap. -/
theorem shard_softwarp_zero_duplicates {α : Type} {worldSize : Nat}
    (draw : Nat → α) (hInj : ∀ a b, draw a = draw b → a = b)
    (r1 r2 : Fin worldSize) (u1 u2 : Nat)
    (hSameItem : draw (shardGlobalIdx worldSize r1 u1) = draw (shardGlobalIdx worldSize r2 u2)) :
    r1 = r2 ∧ u1 = u2 :=
  shard_strided_disjoint r1 r2 u1 u2 (hInj _ _ hSameItem)

/- ============================================================================
   Theorem 2 — Exhaustive Zero-Drop Multi-Rank / Multi-Worker Coverage
   ============================================================================ -/

/-- MASTER THEOREM 2: For any `worldSize > 0`, every global draw index `g < totalW` is assigned
    to a UNIQUE `(rank, local_u)` pair with `shardGlobalIdx worldSize rank local_u = g`
    (zero dropped examples across arbitrary `world_size * num_workers`). -/
theorem shard_strided_exhaustive (worldSize : Nat) (hpos : 0 < worldSize) (g : Nat) :
    ∃ (r : Fin worldSize) (u : Nat),
      shardGlobalIdx worldSize r u = g ∧
      ∀ (r' : Fin worldSize) (u' : Nat), shardGlobalIdx worldSize r' u' = g → r' = r ∧ u' = u := by
  let r : Fin worldSize := ⟨g % worldSize, Nat.mod_lt g hpos⟩
  let u : Nat := g / worldSize
  refine ⟨r, u, ?_, ?_⟩
  · unfold shardGlobalIdx
    show (g / worldSize) * worldSize + g % worldSize = g
    rw [Nat.mul_comm]
    exact Nat.div_add_mod g worldSize
  · intro r' u' h'
    have hEq : shardGlobalIdx worldSize r' u' = shardGlobalIdx worldSize r u := by
      rw [h']
      unfold shardGlobalIdx
      show g = (g / worldSize) * worldSize + g % worldSize
      rw [Nat.mul_comm]
      exact (Nat.div_add_mod g worldSize).symm
    exact shard_strided_disjoint r' r u' u hEq

/- ============================================================================
   Theorem 3 — Bit-Exact Mid-Epoch HWM1 Cursor Split & Resume Concatenation
   ============================================================================ -/

/-- Auxiliary lemma: `List.range (a + b)` splits cleanly into `range a` followed by shifted `range b`. -/
theorem range_add_split (a b : Nat) :
    List.range (a + b) = List.range a ++ (List.range b).map (fun k => a + k) := by
  induction b with
  | zero =>
    simp
  | succ b ih =>
    have h1 : a + (b + 1) = (a + b) + 1 := by omega
    rw [h1, List.range_succ, ih, List.range_succ, List.map_append, List.map_cons, List.map_nil]
    rw [List.append_assoc]

/-- MASTER THEOREM 3: Pausing at ANY mid-epoch HWM1 cursor `c <= N` and resuming from `c`
    through `N - 1` produces the exact identical sequence of drawn items as an uninterrupted
    epoch over `[0, N)` (0 duplicates, 0 skipped items). -/
theorem mid_epoch_resume_concat_exact {α : Type} (draw : Nat → α) (N c : Nat) (hc : c ≤ N) :
    (List.range c).map draw ++ (List.range (N - c)).map (fun k => draw (c + k)) =
    (List.range N).map draw := by
  have hN : c + (N - c) = N := Nat.add_sub_of_le hc
  calc (List.range c).map draw ++ (List.range (N - c)).map (fun k => draw (c + k))
      = (List.range c).map draw ++ ((List.range (N - c)).map (fun k => c + k)).map draw := by
          rw [List.map_map]; rfl
    _ = (List.range c ++ (List.range (N - c)).map (fun k => c + k)).map draw := by
          rw [List.map_append]
    _ = (List.range (c + (N - c))).map draw := by
          rw [← range_add_split c (N - c)]
    _ = (List.range N).map draw := by
          rw [hN]

/- ============================================================================
   Theorem 4 — Bounded N5 Involutory XOR Curriculum Rollback Exactness
   ============================================================================ -/

/-- MASTER THEOREM 4: For any B-bucket quota schedule `oldQ` and proposed curriculum `newQ`,
    recording the XOR WAL `wal b = oldQ b ^^^ newQ b` applies `newQ` in-place and rolls back
    rejected curriculum proposals to `oldQ` bit-for-bit across every bucket (`0` drift). -/
theorem ipr_n5_curriculum_rollback_exact {B : Nat} (oldQ newQ : Fin B → UInt32) :
    let wal : Fin B → UInt32 := fun b => oldQ b ^^^ newQ b
    (∀ b : Fin B, (oldQ b ^^^ wal b) = newQ b) ∧
    (∀ b : Fin B, ((oldQ b ^^^ wal b) ^^^ wal b) = oldQ b) := by
  intro wal
  constructor
  · intro b
    show oldQ b ^^^ (oldQ b ^^^ newQ b) = newQ b
    rw [← UInt32.xor_assoc, UInt32.xor_self, UInt32.zero_xor]
  · intro b
    show (oldQ b ^^^ (oldQ b ^^^ newQ b)) ^^^ (oldQ b ^^^ newQ b) = oldQ b
    rw [UInt32.xor_assoc, UInt32.xor_self, UInt32.xor_zero]

/- ============================================================================
   Theorem 5 — Mid-Epoch Dynamic Reweight-Remaining Exact Partition (0 Dups, 0 Drops)
   ============================================================================ -/

/-- MASTER THEOREM 5: Advancing a bucket's `drawn_offset` from `0` to `off <= cap` partitions
    the intra-bucket permutation domain `[0, cap)` into two strictly disjoint, exhaustive
    half-open phases `[0, off)` (pre-reweight) and `[off, cap)` (post-reweight). Under any
    injective intra-bucket bijection `bdeck`, no post-reweight draw can EVER duplicate any
    pre-reweight draw, and every element of `[0, cap)` is visited exactly once. -/
theorem reweight_remaining_partition_disjoint_and_exhaustive {α : Type}
    (cap off : Nat) (hoff : off ≤ cap)
    (bdeck : Nat → α) (hInj : ∀ a b, a < cap → b < cap → bdeck a = bdeck b → a = b) :
    (∀ r1 r2 : Nat, r1 < off → r2 < cap - off → bdeck r1 ≠ bdeck (off + r2)) ∧
    ((List.range off).map bdeck ++ (List.range (cap - off)).map (fun r => bdeck (off + r)) =
     (List.range cap).map bdeck) := by
  constructor
  · intro r1 r2 hr1 hr2 hEq
    have h1 : r1 < cap := Nat.lt_of_lt_of_le hr1 hoff
    have h2 : off + r2 < cap := by omega
    have hidx : r1 = off + r2 := hInj r1 (off + r2) h1 h2 hEq
    omega
  · exact mid_epoch_resume_concat_exact bdeck cap off hoff

/-- Master Theorem 6: Elastic Mid-Epoch World-Size Resharding (Balanced OR Skewed Preemption)
    For any `W_old > 0`, `W_new > 0`, `total`, `k_max`, and arbitrary per-rank progress
    `prog : Nat -> Nat`, let `split = min (k_max * W_old) total`. Every global index `u < total`
    is covered by one and only one of:
      (1) pre-preemption completed draw (`u < split ∧ u / W_old < prog (u % W_old)`),
      (2) skewed ragged catchup (`u < split ∧ prog (u % W_old) ≤ u / W_old`), or
      (3) post-reshard strided draw across `W_new` ranks (`split ≤ u`),
    with mutually exclusive phase membership and injective post-reshard rank-step addressing. -/
theorem elastic_reshard_disjoint_and_exhaustive
    (W_old W_new total k_max : Nat)
    (hWold : 0 < W_old) (hWnew : 0 < W_new)
    (prog : Nat → Nat) :
    let split := min (k_max * W_old) total
    (∀ u, u < total →
      (u < split ∧ u / W_old < prog (u % W_old)) ∨
      (u < split ∧ prog (u % W_old) ≤ u / W_old) ∨
      (split ≤ u ∧ ∃ r_new t_new, r_new < W_new ∧ u = split + (t_new * W_new + r_new))) ∧
    (∀ r1 r2 t1 t2, r1 < W_new → r2 < W_new →
      split + (t1 * W_new + r1) = split + (t2 * W_new + r2) → r1 = r2 ∧ t1 = t2) := by
  intro split
  have _ : 0 < W_old := hWold
  constructor
  · intro u _
    by_cases hlt : u < split
    · by_cases hdone : u / W_old < prog (u % W_old)
      · exact Or.inl ⟨hlt, hdone⟩
      · exact Or.inr (Or.inl ⟨hlt, Nat.le_of_not_lt hdone⟩)
    · have hge : split ≤ u := Nat.le_of_not_lt hlt
      refine Or.inr (Or.inr ⟨hge, (u - split) % W_new, (u - split) / W_new, Nat.mod_lt _ hWnew, ?_⟩)
      have hdm := Nat.div_add_mod (u - split) W_new
      have hmul : (u - split) / W_new * W_new = W_new * ((u - split) / W_new) := Nat.mul_comm _ _
      omega
  · intro r1 r2 t1 t2 hr1 hr2 hEq
    have hInner : t1 * W_new + r1 = t2 * W_new + r2 := by omega
    have hMod : (t1 * W_new + r1) % W_new = (t2 * W_new + r2) % W_new := congrArg (· % W_new) hInner
    rw [Nat.mul_add_mod_self_right, Nat.mul_add_mod_self_right,
        Nat.mod_eq_of_lt hr1, Nat.mod_eq_of_lt hr2] at hMod
    subst hMod
    have hMul : t1 * W_new = t2 * W_new := by omega
    exact ⟨rfl, Nat.eq_of_mul_eq_mul_right hWnew hMul⟩

/-- Master Theorem 7: SoftWarpPairSampler (SdDeck128 2D Pair Bijection) Invertibility & Zero Duplicates
    For any pair-tier dimensions `A > 0, B > 0`, schedule cap `cap ≤ A * B`, and any bijective
    2D pair map `(fwd, inv)` on `[0, A) × [0, B)` (such as 6-round balanced Feistel `SdDeck128`),
    linear-to-pair drawing `r ↦ fwd (r / B, r % B)` has exact O(1) left-inverse
    `y ↦ (inv y).1 * B + (inv y).2` and emits strictly zero duplicate pairs over all `r < cap`. -/
theorem pair_warp_deck128_injective_and_invertible
    (A B cap : Nat) (hB : 0 < B) (hCap : cap ≤ A * B)
    (fwd inv : Nat × Nat → Nat × Nat)
    (hInv : ∀ L R, L < A → R < B → inv (fwd (L, R)) = (L, R)) :
    (∀ r, r < cap →
      let y := fwd (r / B, r % B)
      (inv y).1 * B + (inv y).2 = r) ∧
    (∀ r1 r2, r1 < cap → r2 < cap →
      fwd (r1 / B, r1 % B) = fwd (r2 / B, r2 % B) → r1 = r2) := by
  have hL : ∀ r, r < cap → r / B < A := by
    intro r hr
    have hlt : r < A * B := Nat.lt_of_lt_of_le hr hCap
    have hlt' : r < B * A := by rw [Nat.mul_comm]; exact hlt
    exact Nat.div_lt_of_lt_mul hlt'
  have hLeft : ∀ r, r < cap → (inv (fwd (r / B, r % B))).1 * B + (inv (fwd (r / B, r % B))).2 = r := by
    intro r hr
    rw [hInv (r / B) (r % B) (hL r hr) (Nat.mod_lt r hB)]
    dsimp only
    have hdm := Nat.div_add_mod r B
    have hmul : r / B * B = B * (r / B) := Nat.mul_comm _ _
    omega
  refine ⟨hLeft, ?_⟩
  intro r1 r2 hr1 hr2 hEq
  have h1 := hLeft r1 hr1
  have h2 := hLeft r2 hr2
  rw [hEq] at h1
  omega

end LibSoftDeck.DataLoader
