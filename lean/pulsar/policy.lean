import Std

/-!
# policy — 8-phase lean-first execution order and refinement laws

specifies the mandatory 8-phase order (`model -> proof -> native1 -> native2 ->
native3 -> retire -> positive -> witness`), refinement distinction preservation,
and future-observation quotient separation.
-/

namespace leanonme.policy

structure card where
  key : String
  deps : List String
  digest : String
  deriving Repr, DecidableEq

inductive phase where
  | model | proof | native1 | native2 | native3 | retire | positive | witness
  deriving Repr, DecidableEq, Inhabited

structure action_item where
  key : String
  step : phase
  digest : String
  deriving Repr, DecidableEq

def mk_action (c : card) (s : phase) : action_item := ⟨c.key, s, c.digest⟩

def expand (c : card) : List action_item :=
  [.model, .proof, .native1, .native2, .native3, .retire, .positive, .witness].map (mk_action c)

def schedule (cs : List card) : List action_item :=
  cs.flatMap expand

def phase_name : phase → String
  | .model => "model"
  | .proof => "proof"
  | .native1 => "native1"
  | .native2 => "native2"
  | .native3 => "native3"
  | .retire => "retire"
  | .positive => "positive"
  | .witness => "witness"

def admitted_prefix (cs : List card) (prior : List action_item) : Bool :=
  prior == (schedule cs).take prior.length

def before_phase : phase → Nat
  | .model => 0
  | .proof => 1
  | .native1 => 2
  | .native2 => 3
  | .native3 => 4
  | .retire => 5
  | .positive => 6
  | .witness => 7

def ready (cs : List card) (prior : List action_item) (c : card) (p : phase) : Prop :=
  ∃ front back : List card, cs = front ++ c :: back ∧
    prior = schedule front ++ (expand c).take (before_phase p) ∧
    ∀ dep ∈ c.deps, ∃ d ∈ front, d.key = dep

theorem native_needs_lean (cs : List card) (prior : List action_item) (c : card)
    (h : ready cs prior c .native1) :
    mk_action c .model ∈ prior ∧ mk_action c .proof ∈ prior := by
  obtain ⟨front, back, _, eq, _⟩ := h
  rw [eq]
  simp [expand, before_phase]

theorem retire_needs_native (cs : List card) (prior : List action_item) (c : card)
    (h : ready cs prior c .retire) :
    mk_action c .native1 ∈ prior ∧ mk_action c .native2 ∈ prior ∧ mk_action c .native3 ∈ prior := by
  obtain ⟨front, back, _, eq, _⟩ := h
  rw [eq]
  simp [expand, before_phase]

theorem dependency_witnessed (cs : List card) (prior : List action_item)
    (c : card) (p : phase) (h : ready cs prior c p) (k : String) (hk : k ∈ c.deps) :
    ∃ d ∈ cs, d.key = k ∧ mk_action d .witness ∈ prior := by
  obtain ⟨front, back, eq, hprior, deps⟩ := h
  obtain ⟨d, mem, same⟩ := deps k hk
  refine ⟨d, ?_, same, ?_⟩
  · rw [eq]
    exact List.mem_append_left _ mem
  · rw [hprior]
    apply List.mem_append_left
    exact List.mem_flatMap.mpr ⟨d, mem, by simp [expand]⟩

theorem exact_prefix (cs : List card) (xs : List action_item)
    (h : admitted_prefix cs xs = true) :
    xs = (schedule cs).take xs.length := by
  simpa [admitted_prefix] using h

theorem order_inside_each_card (c : card) (front back : List card) :
    schedule (front ++ c :: back) =
      schedule front ++
      [mk_action c .model, mk_action c .proof, mk_action c .native1, mk_action c .native2,
       mk_action c .native3, mk_action c .retire, mk_action c .positive, mk_action c .witness] ++
      schedule back := by
  simp [schedule, expand, List.append_assoc]

def valid_graph (cards : List card) : Bool := Id.run do
  let mut seen : List String := []
  for c in cards do
    if c.key.isEmpty || c.digest.isEmpty || seen.contains c.key then return false
    if !(c.deps.all (fun k => seen.contains k)) then return false
    seen := c.key :: seen
  return true

structure refinement (input out state : Type) (law : input → out) where
  encode : input → state
  execute : state → state
  observe : state → out
  exact : ∀ i, observe (execute (encode i)) = law i

theorem preserves_distinction {i_ty o_ty s_ty : Type} {spec : i_ty → o_ty}
    (p : refinement i_ty o_ty s_ty spec) (i j : i_ty) (h : spec i ≠ spec j) :
    p.encode i ≠ p.encode j := by
  intro he
  exact h (by rw [← p.exact i, ← p.exact j, he])

structure factor (s_ty q_ty e_ty o_ty : Type) where
  project : s_ty → q_ty
  step : e_ty → s_ty → s_ty
  advance : e_ty → q_ty → q_ty
  see : s_ty → o_ty
  view : q_ty → o_ty
  seam : ∀ e s, project (step e s) = advance e (project s)
  now : ∀ s, view (project s) = see s

def walk {s_ty e_ty : Type} (f : e_ty → s_ty → s_ty) (s : s_ty) : List e_ty → s_ty
  | [] => s
  | e :: rest => walk f (f e s) rest

theorem all_prefixes {s_ty q_ty e_ty o_ty : Type} (p : factor s_ty q_ty e_ty o_ty)
    (s : s_ty) (events : List e_ty) :
    p.view (walk p.advance (p.project s) events) = p.see (walk p.step s events) := by
  induction events generalizing s with
  | nil => exact p.now s
  | cons e xs ih =>
    simp only [walk, ← p.seam]
    exact ih (p.step e s)

theorem future_separates {s_ty q_ty e_ty o_ty : Type} (p : factor s_ty q_ty e_ty o_ty)
    (a b : s_ty) (events : List e_ty)
    (h : p.see (walk p.step a events) ≠ p.see (walk p.step b events)) :
    p.project a ≠ p.project b := by
  intro same
  apply h
  rw [← all_prefixes p a, ← all_prefixes p b, same]

#print axioms native_needs_lean
#print axioms retire_needs_native
#print axioms dependency_witnessed
#print axioms exact_prefix
#print axioms order_inside_each_card
#print axioms preserves_distinction
#print axioms all_prefixes
#print axioms future_separates

end leanonme.policy
