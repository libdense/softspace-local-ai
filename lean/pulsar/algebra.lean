import policy

/-!
# algebra — petabit bank bijection, reversible shears, and horizon-cap refutation
-/

namespace leanonme.algebra

open leanonme.policy

theorem native_prefix (before after : List card) (c : card) :
    (schedule (before ++ c :: after)).take ((schedule before).length + 2) =
      schedule before ++ [mk_action c .model, mk_action c .proof] := by
  rw [order_inside_each_card]
  simp [List.append_assoc, List.take_append]
  exact List.take_of_length_le (by omega)

def unconsumed {α : Type} (x : List α) (n : Nat) := x.drop n
def packet {α : Type} (x : List α) (n : Nat) := x.take n

theorem packet_no_loss {α : Type} (x : List α) (n : Nat) :
    packet x n ++ unconsumed x n = x :=
  List.take_append_drop n x

theorem packet_progress {α : Type} (x : List α) (n : Nat)
    (h : 0 < n) (k : 0 < x.length) :
    (unconsumed x n).length < x.length := by
  simp only [unconsumed, List.length_drop]
  omega

def bank (n : Nat) := (n / 1000000000000000, n % 1000000000000000)
def from_bank (a : Nat × Nat) := a.2 + 1000000000000000 * a.1

theorem bank_exact (n : Nat) : from_bank (bank n) = n :=
  Nat.mod_add_div n 1000000000000000

theorem bank_unique {i j : Nat} (h : bank i = bank j) : i = j := by
  rw [← bank_exact i, ← bank_exact j, h]

theorem pair_partition (i j m : Nat) (_lt : i < j) :
    (j < m ∨ (i < m ∧ m ≤ j) ∨ m ≤ i) ∧
    ¬ (j < m ∧ i < m ∧ m ≤ j) ∧
    ¬ (j < m ∧ m ≤ i) ∧ ¬ ((i < m ∧ m ≤ j) ∧ m ≤ i) := by
  omega

theorem offset_band (a b c d i k : Int) :
    ((a ≤ i ∧ i < b) ∧ (c ≤ i + k ∧ i + k < d)) ↔
    max a (c - k) ≤ i ∧ i < min b (d - k) := by
  omega

def kick (p : Int × Int) (j : Int) := (p.1 + j, p.2 - j)

theorem momentum_conserved (p : Int × Int) (j : Int) :
    (kick p j).1 + (kick p j).2 = p.1 + p.2 := by
  simp only [kick]
  omega

theorem kick_reverse (p : Int × Int) (j : Int) :
    kick (kick p j) (-j) = p := by
  apply Prod.ext <;> simp only [kick] <;> omega

def lift_x (f : Int → Int) (p : Int × Int) := (p.1 + f p.2, p.2)
def lift_y (f : Int → Int) (p : Int × Int) := (p.1, p.2 + f p.1)
def opp (f : Int → Int) := fun x => -(f x)
def exchange (f g : Int → Int) (p : Int × Int) := lift_x f (lift_y g (lift_x f p))

theorem lift_x_back (f : Int → Int) (p : Int × Int) :
    lift_x (opp f) (lift_x f p) = p := by
  apply Prod.ext <;> simp only [lift_x, opp] <;> omega

theorem lift_y_back (f : Int → Int) (p : Int × Int) :
    lift_y (opp f) (lift_y f p) = p := by
  apply Prod.ext <;> simp only [lift_y, opp] <;> omega

theorem exchange_reverse (f g : Int → Int) (p : Int × Int) :
    exchange (opp f) (opp g) (exchange f g p) = p := by
  simp only [exchange, lift_x_back, lift_y_back]

theorem no_horizon_cap {s_ty : Type} (p : refinement Nat Nat s_ty id) (bound : Nat)
    (cut : ∀ n, p.encode n = p.encode (min n bound)) : False := by
  have h := cut (bound + 1)
  have hm : min (bound + 1) bound = bound := by omega
  rw [hm] at h
  exact preserves_distinction p (bound + 1) bound (by simp) h

def move_left_or_right (select_left : Bool) (p : Int × Int) :=
  if select_left then (p.1, 0) else (0, p.2)

def pair_total (p : Int × Int) := p.1 + p.2

theorem equal_total_is_insufficient :
    pair_total (3, 8) = pair_total (4, 7) ∧
    pair_total (walk move_left_or_right (3, 8) [true]) ≠
      pair_total (walk move_left_or_right (4, 7) [true]) := by
  decide

#print axioms native_prefix
#print axioms packet_no_loss
#print axioms packet_progress
#print axioms bank_exact
#print axioms bank_unique
#print axioms pair_partition
#print axioms offset_band
#print axioms momentum_conserved
#print axioms kick_reverse
#print axioms lift_x_back
#print axioms lift_y_back
#print axioms exchange_reverse
#print axioms no_horizon_cap
#print axioms equal_total_is_insufficient

end leanonme.algebra
