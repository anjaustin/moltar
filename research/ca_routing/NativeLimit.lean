/- A dependency bound for the measured two-stage interface, under the
   direct one-site-per-pixel representation. The functions between sites
   may use arbitrary alphabets and arithmetic. This is a result about
   the interface model, not about every possible schedule of the chip. -/
import Std

namespace NativeLimit

abbrev Cell := Bool × Bool -- pulse, old orientation
abbrev Field := Nat → Cell

-- A single row with open north boundary, no signals from the south
-- and no later launches. The prefix through x is also a finite open row:
-- no cell farther to the east can affect the prefix.
def start (p : Bool) (x : Nat) : Cell := (p && x == 0, true)

def step (f : Field) (x : Nat) : Cell :=
  let fromWest := match x with
    | 0 => false
    | i+1 => (f i).1 && (f i).2
  (fromWest, (f x).2 ^^ (f x).1)

def run (p : Bool) : Nat → Field
  | 0 => start p
  | t+1 => step (run p t)

theorem front (p : Bool) (t x : Nat) (ahead : t ≤ x) :
    run p t x = (p && x == t, true) := by
  induction t generalizing x with
  | zero => rfl
  | succ t ih =>
    cases x with
    | zero => omega
    | succ x =>
      have ne : x+1 ≠ t := by omega
      simp [run,step,ih x (by omega),ih (x+1) (by omega),ne]

def Local (x radius : Nat) (read : Field → Bool) : Prop :=
  ∀ f g, (∀ i, i+radius ≥ x → i ≤ x+radius → f i = g i) → read f = read g

-- One pointwise transformation and one spatial stage, with a fixed
-- readout at the same site. Other rows are held constant and can be
-- incorporated into spatial. No constraint on the number of channels.
def output {A B : Type} (x radius : Nat) (point : Nat → Cell → A)
    (spatial : (Nat → Option A) → B) (decode : B → Bool) (f : Field) :=
  decode (spatial fun i =>
    if i+radius ≥ x ∧ i ≤ x+radius then some (point i (f i)) else none)

theorem footprint {A B : Type} (x radius : Nat) (point : Nat → Cell → A)
    (spatial : (Nat → Option A) → B) (decode : B → Bool) :
    Local x radius (output x radius point spatial decode) := by
  intro f g agree
  unfold output
  apply congrArg decode
  apply congrArg spatial
  funext i
  split
  · rename_i h
    rw [agree i h.1 h.2]
  · rfl

-- The starts differ only at 0. At tick k, site k must distinguish them.
theorem tooFar {k r : Nat} (far : r < k) {read : Field → Bool} (bound : Local k r read) :
    ¬ ∀ p, read (start p) = (run p k k).1 := by
  intro correct
  have same : read (start false) = read (start true) := by
    apply bound
    intro i lo _
    have ne : i ≠ 0 := by omega
    simp [start,ne]
  rw [correct,correct,front _ _ _ (by omega),front _ _ _ (by omega)] at same
  simp at same

theorem noTwoTicks {A B : Type} (point : Nat → Cell → A)
    (spatial : (Nat → Option A) → B) (decode : B → Bool) :
    ¬ ∀ p, output 2 1 point spatial decode (start p) = (run p 2 2).1 :=
  tooFar (by decide : 1 < 2) (footprint 2 1 point spatial decode)

end NativeLimit
