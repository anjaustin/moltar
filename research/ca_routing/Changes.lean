/-
  Two descriptions of the same synchronous binary rule. The first passes
  occupancy forward. The second uses only consecutive switch fields.
  A trace reports (switches, pending arrivals) before each external drive
  and once more at the end, including when traffic is still moving.
-/
import Std

namespace Changes

abbrev Field (α : Type) := α → Bool

structure Wiring (α : Type) where
  west : α → Option α
  south : α → Option α

variable {α : Type}

def receive (g : Wiring α) (east north : Field α) : Field α :=
  fun i => (g.west i).any east || (g.south i).any north

def occupy (pending drive : Field α) : Field α :=
  fun i => pending i || drive i

def flip (b a : Field α) : Field α := fun i => b i ^^ a i

-- Routing in terms of the old switch and the current occupation.
def sent (g : Wiring α) (b a : Field α) : Field α :=
  receive g (fun i => a i && b i) (fun i => a i && !(b i))

-- Routing in terms of falling and rising transitions alone.
def incoming (g : Wiring α) (before after : Field α) : Field α :=
  receive g (fun i => before i && !(after i)) (fun i => !(before i) && after i)

theorem detector (b a : Bool) : (b ^^ (b ^^ a)) = a := by
  cases b <;> cases a <;> rfl

theorem falling (b a : Bool) : (a && b) = (b && !(b ^^ a)) := by
  cases b <;> cases a <;> rfl

theorem rising (b a : Bool) : (a && !b) = (!b && (b ^^ a)) := by
  cases b <;> cases a <;> rfl

theorem signs (g : Wiring α) (b a : Field α) :
    sent g b a = incoming g b (flip b a) := by
  unfold sent incoming flip
  rw [funext fun i => falling (b i) (a i), funext fun i => rising (b i) (a i)]

-- Exchange the two output conventions and complement all stored bits.
-- The receivers see exactly the same activity.
def opposite (g : Wiring α) : Wiring α := ⟨g.south, g.west⟩

def complement (b : Field α) : Field α := fun i => !(b i)

theorem exchange (g : Wiring α) (b a : Field α) :
    sent (opposite g) (complement b) a = sent g b a ∧
    flip (complement b) a = complement (flip b a) := by
  constructor
  · funext i
    simp [sent, receive, opposite, complement, Bool.or_comm]
  · funext i
    change (!(b i) ^^ a i) = !(b i ^^ a i)
    cases b i <;> cases a i <;> rfl

-- The simulator additionally rejects drive on an already occupied site.
-- Both histories expose the same pending field for that check.
def pulseTrace (g : Wiring α) (b pending : Field α) :
    List (Field α) → List (Field α × Field α)
  | [] => [(b, pending)]
  | drive :: rest =>
    let a := occupy pending drive
    (b, pending) :: pulseTrace g (flip b a) (sent g b a) rest

def changeTrace (g : Wiring α) (prev cur : Field α) :
    List (Field α) → List (Field α × Field α)
  | [] => [(cur, incoming g prev cur)]
  | drive :: rest =>
    let due := incoming g prev cur
    let next := flip cur (occupy due drive)
    (cur, due) :: changeTrace g cur next rest

theorem traces (g : Wiring α) (prev cur : Field α) (inputs : List (Field α)) :
    pulseTrace g cur (incoming g prev cur) inputs = changeTrace g prev cur inputs := by
  induction inputs generalizing prev cur with
  | nil => rfl
  | cons drive rest ih =>
    simp only [pulseTrace, changeTrace, signs, ih]

theorem fromRest (g : Wiring α) (b : Field α) (inputs : List (Field α)) :
    pulseTrace g b (fun _ => false) inputs = changeTrace g b b inputs := by
  have quiet : incoming g b b = (fun _ => false) := by
    funext i
    simp only [incoming, receive]
    cases g.west i <;> cases g.south i <;> simp
  rw [← traces, quiet]

#print axioms detector
#print axioms falling
#print axioms rising
#print axioms signs
#print axioms exchange
#print axioms traces
#print axioms fromRest

end Changes
