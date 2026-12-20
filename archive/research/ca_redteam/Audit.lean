/- Observation deadlines and the local write relay. Lean 4.23.0, Std only. -/
import Std

namespace Audit

-- A decoded round is a unique pin or none (no compatible pin).
abbrev Report := Option Nat

def within (t : Nat) (a b c : Report) : Prop :=
  (a = some t ∧ b = some t) ∨ (b = some t ∧ c = some t) ∨ (a = some t ∧ c = some t)

def feasible (t : Nat) (a b : Report) := ∃ c, within t a b c

theorem afterOne (a : Report) (t : Nat) : within t a (some t) (some t) := by
  exact Or.inr (Or.inl ⟨rfl, rfl⟩)

theorem firstAnswer (a : Report) (question : Nat → Bool) (answer : Bool)
    (sound : ∀ t b c, within t a b c → question t = answer) :
    ∀ t, question t = answer := by
  intro t
  exact sound t _ _ (afterOne a t)

theorem afterTwo (t : Nat) (a b : Report) :
    feasible t a b ↔ a = some t ∨ b = some t := by
  constructor
  · rintro ⟨c, ⟨h, _⟩ | ⟨h, _⟩ | ⟨h, _⟩⟩
    · exact .inl h
    · exact .inr h
    · exact .inl h
  · rintro (h | h)
    · exact ⟨some t, .inr (.inr ⟨h, rfl⟩)⟩
    · exact ⟨some t, .inr (.inl ⟨h, rfl⟩)⟩

-- Information available from the two complete reports, before collapsing
-- their pin-wise intersection to a single checkpoint.
def forced : Report → Report → Report
  | none, b => b
  | a, none => a
  | some i, some j => if i = j then some i else none

theorem onlyOne (t : Nat) (a b : Report) :
    forced a b = some t ↔ feasible t a b ∧ ∀ u, feasible u a b → u = t := by
  cases a <;> cases b <;> simp [forced, afterTwo]
  rename_i i j
  constructor
  · rintro ⟨rfl, rfl⟩
    simp
  · rintro ⟨_, h⟩
    have x := h i (.inl rfl)
    have y := h j (.inr rfl)
    exact ⟨x.trans y.symm, x⟩

theorem twoValid (i j : Nat) (ne : i ≠ j) :
    feasible i (some i) (some j) ∧ feasible j (some i) (some j) ∧
    forced (some i) (some j) = none := by
  simp [afterTwo, forced, ne]

def checkpoint (a b : Report) : Report := if a = b then a else none

theorem lostInformation (i j : Nat) (ne : i ≠ j) :
    checkpoint (some i) none = checkpoint (some i) (some j) ∧
    forced (some i) none ≠ forced (some i) (some j) := by
  simp [checkpoint, forced, ne]

theorem noDecoder (f : Report → Report) :
    ∃ a b, f (checkpoint a b) ≠ forced a b := by
  by_cases e : f none = some 0
  · exact ⟨some 1, none, by simp [checkpoint, forced, e]⟩
  · exact ⟨some 0, none, by simpa [checkpoint, forced] using e⟩

-- On each input the record is toggled. Only a low record emits north to
-- the working switch one tick later. The alternative delays the input itself.
def north (bit : Bool) : List Bool → List Bool
  | [] => []
  | u :: us => (u && !bit) :: north (bit ^^ u) us

def singleWrite (bit : Bool) : List Bool → Prop
  | [] => True
  | u :: us => (bit && u) = false ∧ singleWrite (bit ^^ u) us

theorem relay (b : Bool) (inputs : List Bool) :
    north b inputs = inputs ↔ singleWrite b inputs := by
  induction inputs generalizing b with
  | nil => simp [north, singleWrite]
  | cons u us ih => cases b <;> cases u <;> simp [north, singleWrite, ih]

def finish (bit : Bool) : List Bool → Bool
  | [] => bit
  | u :: us => finish (bit ^^ u) us

theorem restored :
    finish false [true, true, true] = finish false [true] ∧
    ¬singleWrite false [true, true, true] ∧
    north false [true, true, true] ≠ [true, true, true] := by
  simp [finish, singleWrite, north]

end Audit
