/-
  A protected observation, a reference bit and a two-bit discrepancy counter.
  This is a 6 by 2 synchronous grid. Every reading is an occupancy bit.
  The only external choice in the return policy is which four-tick tail to send.
-/
import Std

namespace Prior

structure State where
  bits : Nat
  pending : Nat
  legal : Bool
  deriving DecidableEq

def rest (s : Nat) : State := ⟨s, 0, true⟩

def tick (s : State) (u : Nat) : State :=
  let a := s.pending ||| u
  let east := (a &&& s.bits &&& 2015) <<< 1
  let north := (a &&& (s.bits ^^^ 4095) &&& 63) <<< 6
  ⟨s.bits ^^^ a, east ||| north, s.legal && (s.pending &&& u == 0)⟩

abbrev Drive := List Nat

def run (s : State) (u : Drive) : State := u.foldl tick s

def tap (s : State) (u : Drive) (t i : Nat) : Bool :=
  ((run s (u.take t)).pending ||| (u[t]?.getD 0)).testBit i

-- The state code fixes the lower row to zero, upper row to 0 1 q 1 lo hi.
abbrev Count := Bool × Bool

def code (q : Bool) (m : Count) : State :=
  rest (640 + 256*q.toNat + 1024*m.1.toNat + 2048*m.2.toNat)

def down (m : Count) : Count := (!m.1, m.2 ^^ (!m.1))

def adjust (m : Count) (fire : Bool) : Count := if fire then down m else m

def predict (q : Bool) (m : Count) : Bool := q ^^ m.1

-- Raw pair: left corner at 0/3 for a and 1/5 for b.
def enroll (a b : Bool) : Drive :=
  [a.toNat, b.toNat, 0, (!a).toNat, 0, 4 + (!b).toNat, 4, 6, 64,
   0, 0, 0, 16, 0, 0, 32, 0, 0]

-- t is the launch tick at site 4. The other injections stay fixed.
def pair (a b : Bool) (t : Nat) : Drive :=
  let at4 := fun n => if t == n then 16 else 0
  [a.toNat, b.toNat, 0, (!a).toNat, 4 + at4 4, (!b).toNat, at4 6, 2 + at4 7, 64,
   0, 0, 8, 0, at4 13, 0, 32, 0, 0]

def ask := pair false false 7
def low := pair false false 4
def record (a b : Bool) := pair a b 6
def hold (a b : Bool) := pair a b 13
def tail (fire : Bool) : Drive := if fire then [16, 16, 0, 32] else [0, 0, 0, 0]

set_option maxRecDepth 4096
set_option maxHeartbeats 4000000

theorem setup :
    run (rest 0) (List.replicate 10 [64,0,0,0,0,0]).flatten = code false (false,false) :=
  by decide +kernel

theorem enrollment (a b : Bool) (m : Count) :
    let s := code false m
    tap s (enroll a b) 3 7 = (a && b) ∧
    run s (enroll a b) = code (a && b) m := by
  obtain ⟨l,h⟩ := m
  cases l <;> cases h <;> cases a <;> cases b <;> decide +kernel

theorem sensors (q : Bool) (m : Count) :
    let s := code q m
    tap s ask 9 11 = predict q m ∧ run s ask = s ∧
    tap s low 6 11 = m.1 ∧ run s low = s := by
  obtain ⟨l,h⟩ := m
  cases l <;> cases h <;> cases q <;> decide +kernel

theorem comparePair (q : Bool) (m : Count) (a b : Bool) :
    let s := code q m
    let e := a && b
    let d := q ^^ e
    tap s (hold a b) 3 7 = e ∧ tap s (record a b) 3 7 = e ∧
    tap s (hold a b) 6 9 = d ∧ tap s (record a b) 6 9 = d ∧
    run s (hold a b) = s ∧ run s (record a b) = code q (adjust m d) := by
  obtain ⟨l,h⟩ := m
  cases l <;> cases h <;> cases q <;> cases a <;> cases b <;> decide +kernel

theorem tailEffect (q fire : Bool) (m : Count) :
    run (code q m) (tail fire) = code q (adjust m fire) := by
  obtain ⟨l,h⟩ := m
  cases l <;> cases h <;> cases q <;> cases fire <;> decide +kernel

-- The signal at site 9 compares to q. The recorded low bit compares to the
-- forecast q XOR lo. These can disagree, even with a perfect observation.
theorem actualError (q : Bool) (m : Count) (a b : Bool) :
    tap (run (code q m) (record a b)) low 6 11 = (predict q m ^^ (a && b)) := by
  rw [(comparePair q m a b).2.2.2.2.2, (sensors q _).2.2.1]
  obtain ⟨l,h⟩ := m
  cases l <;> cases q <;> cases a <;> cases b <;> rfl

def updated (q : Bool) (m : Count) (a b : Bool) :=
  adjust (adjust m (q ^^ (a && b))) m.1

def observe (s : State) (a b : Bool) : State :=
  let measured := run s ask
  let bit := tap measured low 6 11
  let seen := run (run measured low) (record a b)
  run seen (tail bit)

theorem update (q : Bool) (m : Count) (a b : Bool) :
    observe (code q m) a b = code q (updated q m a b) ∧
    predict q (updated q m a b) = (a && b) := by
  constructor
  · obtain ⟨_,hp,hl,hr⟩ := sensors q m
    simp only [observe, hp, hl, hr, (comparePair q m a b).2.2.2.2.2, tailEffect, updated]
  · obtain ⟨l,h⟩ := m
    cases l <;> cases h <;> cases q <;> cases a <;> cases b <;> rfl

-- Commit to the forecast before each pair. Include the next forecast at EOF.
abbrev Input := Bool × Bool

def forecasts : State → List Input → List Bool
  | s, [] => [tap s ask 9 11]
  | s, (a,b) :: xs => tap s ask 9 11 :: forecasts (observe s a b) xs

theorem lastObservation (q : Bool) (m : Count) (xs : List Input) :
    forecasts (code q m) xs = predict q m :: xs.map (fun x => x.1 && x.2) := by
  induction xs generalizing m with
  | nil => simp only [forecasts, (sensors q m).1, List.map]
  | cons x xs ih =>
    obtain ⟨a,b⟩ := x
    simp only [forecasts, (sensors q m).1, (update q m a b).1, ih,
      (update q m a b).2, List.map]

-- Structural isolation for arbitrary streams, independently of the code above.
-- The detector at 7 sees activity before departure. Even its own switch is free.
def upstream (x y : Nat) : Prop :=
  x.testBit 0 = y.testBit 0 ∧ x.testBit 1 = y.testBit 1 ∧ x.testBit 6 = y.testBit 6

def inputsMatch (x y : Nat) : Prop := upstream x y ∧ x.testBit 7 = y.testBit 7

def sameReader (s r : State) : Prop :=
  upstream s.bits r.bits ∧ inputsMatch s.pending r.pending

theorem preserve {s r : State} {u v : Nat} (hs : sameReader s r) (hu : inputsMatch u v) :
    sameReader (tick s u) (tick r v) := by
  obtain ⟨⟨b0,b1,b6⟩,⟨p0,p1,p6⟩,_⟩ := hs
  obtain ⟨⟨u0,u1,u6⟩,_⟩ := hu
  have edge : (2015 : Nat).testBit 5 = false := by decide
  simp [-Nat.testBit_zero, sameReader, upstream, inputsMatch, tick, edge,
    b0, b1, b6, p0, p1, p6, u0, u1, u6]

inductive Aligned : Drive → Drive → Prop where
  | nil : Aligned [] []
  | cons {u v : Nat} {xs ys : Drive} :
      inputsMatch u v → Aligned xs ys → Aligned (u :: xs) (v :: ys)

theorem isolation {s r : State} {xs ys : Drive} (hs : sameReader s r)
    (h : Aligned xs ys) :
    sameReader (run s xs) (run r ys) := by
  induction h generalizing s r with
  | nil => exact hs
  | cons h _ ih => exact ih (preserve hs h)

theorem protectedReading {s r : State} {xs ys : Drive} {u v : Nat}
    (hs : sameReader s r) (h : Aligned xs ys) (hu : inputsMatch u v) :
    ((run s xs).pending ||| u).testBit 7 = ((run r ys).pending ||| v).testBit 7 := by
  rw [Nat.testBit_or, Nat.testBit_or, (isolation hs h).2.2, hu.2]

-- A second policy returns the actual error. Reverse a conditional decrement
-- by replaying it between two negations, before acting on the latched error.
def negateDrive : Drive := [48,16,16,48,0]
def neg (m : Count) : Count := (m.1, m.2 ^^ m.1)

theorem negation (q : Bool) (m : Count) :
    run (code q m) negateDrive = code q (neg m) := by
  obtain ⟨l,h⟩ := m
  cases l <;> cases h <;> cases q <;> decide +kernel

def assessWith (s : State) (a b x y : Bool) : Bool × State :=
  let seen := run (run s ask) (record a b)
  let error := tap seen low 6 11
  let rev := run (run seen low) negateDrive
  (error, run (run rev (record x y)) negateDrive)

def assess (s : State) (a b : Bool) := assessWith s a b a b

theorem replayEffect (q : Bool) (m : Count) (a b x y : Bool) :
    let d := q ^^ (a && b)
    let other := q ^^ (x && y)
    assessWith (code q m) a b x y =
      (predict q m ^^ (a && b), code q (neg (adjust (neg (adjust m d)) other))) := by
  have read := actualError q m a b
  rw [(comparePair q m a b).2.2.2.2.2] at read
  simp only [assessWith, (sensors q m).2.1, (comparePair q m a b).2.2.2.2.2,
    read, (sensors q _).2.2.2, negation, (comparePair q _ x y).2.2.2.2.2]

theorem restoredError (q : Bool) (m : Count) (a b : Bool) :
    assess (code q m) a b = (predict q m ^^ (a && b), code q m) := by
  have undo (d : Bool) : neg (adjust (neg (adjust m d)) d) = m := by
    obtain ⟨l,h⟩ := m
    cases l <;> cases h <;> cases d <;> rfl
  simp only [assess, replayEffect, undo]

-- Changing the replay cannot change the earlier error bit, but the next
-- forecast then follows the replayed predicate, even if it contradicts it.
theorem replayForecast (q : Bool) (m : Count) (a b x y : Bool) :
    let result := assessWith (code q m) a b x y
    tap (run result.2 (tail result.1)) ask 9 11 = (x && y) := by
  simp only [replayEffect, tailEffect, (sensors q _).1]
  obtain ⟨l,h⟩ := m
  cases l <;> cases q <;> cases a <;> cases b <;> cases x <;> cases y <;> rfl

def correct (s : State) (a b : Bool) : State :=
  let result := assess s a b
  run result.2 (tail result.1)

def corrected (q : Bool) (m : Count) (a b : Bool) :=
  adjust m (predict q m ^^ (a && b))

theorem errorUpdate (q : Bool) (m : Count) (a b : Bool) :
    correct (code q m) a b = code q (corrected q m a b) ∧
    predict q (corrected q m a b) = (a && b) ∧
    (correct (code q m) a b = code q m ↔ predict q m = (a && b)) := by
  simp only [correct, restoredError, tailEffect, corrected]
  obtain ⟨l,h⟩ := m
  cases l <;> cases h <;> cases q <;> cases a <;> cases b <;> decide +kernel

-- The same decoder, now with a conditional write only on actual mistakes.
def correctedForecasts : State → List Input → List Bool
  | s, [] => [tap s ask 9 11]
  | s, (a,b) :: xs => tap s ask 9 11 :: correctedForecasts (correct s a b) xs

theorem correctedStream (q : Bool) (m : Count) (xs : List Input) :
    correctedForecasts (code q m) xs = predict q m :: xs.map (fun x => x.1 && x.2) := by
  induction xs generalizing m with
  | nil => simp only [correctedForecasts, (sensors q m).1, List.map]
  | cons x xs ih =>
    obtain ⟨a,b⟩ := x
    simp only [correctedForecasts, (sensors q m).1, (errorUpdate q m a b).1, ih,
      (errorUpdate q m a b).2.1, List.map]

-- Opposite low bits stay opposite under *any* common drive. Below site 10
-- we require matching switches, and through site 10 matching activity.
def paired (s r : State) : Prop :=
  (∀ i : Fin 10, s.bits.testBit i.val = r.bits.testBit i.val) ∧
  (∀ i : Fin 11, s.pending.testBit i.val = r.pending.testBit i.val) ∧
  s.bits.testBit 10 ≠ r.bits.testBit 10

theorem pairedTick {s r : State} (u : Nat) (h : paired s r) :
    paired (tick s u) (tick r u) := by
  obtain ⟨bits, pending, diff⟩ := h
  refine ⟨?_, ?_, ?_⟩
  · intro i
    simp only [tick, Nat.testBit_xor, Nat.testBit_or, bits i, pending ⟨i.val, by omega⟩]
  · intro i
    simp only [tick, Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_and, Nat.testBit_xor,
      bits ⟨i.val-1, by omega⟩, bits ⟨i.val-6, by omega⟩,
      pending ⟨i.val-1, by omega⟩, pending ⟨i.val-6, by omega⟩]
  · simp only [tick, Nat.testBit_xor, Nat.testBit_or, pending ⟨10, by decide⟩]
    simpa using diff

theorem pairedRun {s r : State} (xs : Drive) (h : paired s r) :
    paired (run s xs) (run r xs) := by
  induction xs generalizing s r with
  | nil => exact h
  | cons u xs ih => exact ih (pairedTick u h)

theorem readCode (q : Bool) (m : Count) :
    ((code q m).bits.testBit 8 ^^ (code q m).bits.testBit 10) = predict q m := by
  obtain ⟨l,h⟩ := m
  cases l <;> cases h <;> cases q <;> decide +kernel

-- Four input pairs (q,h) partition the eight starts. For each pair, exactly
-- one of the two resulting forecasts can match a fixed binary target.
theorem noBlindCorrection (xs : Drive) (q h q₀ q₁ : Bool) (m₀ m₁ : Count)
    (left : run (code q (false,h)) xs = code q₀ m₀)
    (right : run (code q (true,h)) xs = code q₁ m₁) :
    predict q₀ m₀ ≠ predict q₁ m₁ := by
  have init : paired (code q (false,h)) (code q (true,h)) := by
    cases q <;> cases h <;> unfold paired <;> decide +kernel
  have out := pairedRun xs init
  rw [left, right] at out
  rw [← readCode, ← readCode q₁, out.1 ⟨8, by decide⟩]
  simpa using out.2.2

#print axioms setup
#print axioms enrollment
#print axioms sensors
#print axioms comparePair
#print axioms tailEffect
#print axioms actualError
#print axioms update
#print axioms lastObservation
#print axioms preserve
#print axioms isolation
#print axioms protectedReading
#print axioms negation
#print axioms replayEffect
#print axioms restoredError
#print axioms replayForecast
#print axioms errorUpdate
#print axioms correctedStream
#print axioms pairedTick
#print axioms pairedRun
#print axioms readCode
#print axioms noBlindCorrection

end Prior
