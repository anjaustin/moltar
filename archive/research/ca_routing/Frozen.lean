/- Two rows of seven switches, with an open north and east boundary.
   touched is a record of the union of all visits since the last audit began.
   It never enters the routing rule. -/
import Std

namespace Frozen

structure State where
  bits : Nat
  pending : Nat
  legal : Bool
  touched : Nat
  deriving DecidableEq

def tick (s : State) (u : Nat) : State :=
  let a := s.pending ||| u
  let east := (a &&& s.bits &&& 8127) <<< 1
  let north := (a &&& (s.bits ^^^ 16383) &&& 127) <<< 7
  ⟨s.bits ^^^ a, east ||| north, s.legal && (s.pending &&& u == 0), s.touched ||| a⟩

abbrev Drive := List Nat
def run (s : State) (us : Drive) := us.foldl tick s
def tap (s : State) (us : Drive) (t i : Nat) :=
  ((run s (us.take t)).pending ||| (us[t]?.getD 0)).testBit i

-- The lower row starts clear. Only the last column is used during a check.
abbrev Count := Bool × Bool
def forecast (q : Bool) (m : Count) := q ^^ m.1
def down (m : Count) : Count := (!m.1, m.2 ^^ !m.1)
def code (q : Bool) (m : Count) (top : Bool) (visits : Nat) : State :=
  ⟨1280 + 512*q.toNat + 2048*m.1.toNat + 4096*m.2.toNat + 8192*top.toNat,
   0, true, visits⟩

def ask : Drive := [0,0,0,1,4,1,0,18,128,0,0,8,0,0,0,32,0,0]
def boot (a b : Bool) : Drive :=
  (List.replicate 10 [128,0,0,0,0,0]).flatten ++
    [a.toNat,b.toNat,0,(!a).toNat,0,4+(!b).toNat,4,6,128,0,0,0,16,0,0,32,0,0] ++ ask
def sense (a b : Bool) : Drive :=
  [64, 64*a.toNat, 64*b.toNat, 0, 64*(!a).toNat, 0, 64*(!b).toNat, 64]
def repair : Drive := [16,16,0,32] ++ ask

set_option maxRecDepth 4096
set_option maxHeartbeats 4000000

-- A switch that stays fixed for an entire tick cannot be the source of a signal.
theorem silent (b a : Bool) (fixed : (b ^^ a) = b) :
    a = false ∧ (a && b) = false ∧ (a && !b) = false := by
  cases b <;> cases a <;> simp_all

theorem startup (a b : Bool) :
    let blank : State := ⟨0,0,true,0⟩
    tap blank (boot a b) 87 12 = (a && b) ∧
    run blank (boot a b) = code (a && b) (false,false) true 16383 := by
  cases a <;> cases b <;> decide +kernel

-- 8256 = bits 6 and 13 only. Thus every intermediate tick left the other
-- twelve switches alone, in addition to restoring the two reader switches.
theorem readOnly (q : Bool) (m : Count) (top a b : Bool) :
    let s := code q m top 0
    tap s (sense a b) 3 13 = (a && b) ∧
    run s (sense a b) = code q m top 8256 := by
  obtain ⟨l,h⟩ := m
  cases l <;> cases h <;> cases q <;> cases top <;> cases a <;> cases b <;> decide +kernel

theorem wake (q : Bool) (m : Count) (top : Bool) :
    let s := code q m top 8256
    tap s repair 13 12 = !(forecast q m) ∧
    run s repair = code q (down m) (top ^^ (m.1 || m.2)) 16383 := by
  obtain ⟨l,h⟩ := m
  cases l <;> cases h <;> cases q <;> cases top <;> decide +kernel

-- The host retains p, the previously issued forecast. Permission is an input
-- for one check only. Resetting touched starts a fresh audit of that check.
def check (s : State) (p a b grant : Bool) : State × Bool :=
  let start := {s with touched := 0}
  let e := tap start (sense a b) 3 13
  let seen := run start (sense a b)
  if grant && (p ^^ e) then (run seen repair, tap seen repair 13 12) else (seen, p)

theorem permission (q : Bool) (m : Count) (top a b grant : Bool) (log : Nat) :
    check (code q m top log) (forecast q m) a b grant =
      if grant && (forecast q m ^^ (a && b)) then
        (code q (down m) (top ^^ (m.1 || m.2)) 16383, a && b)
      else (code q m top 8256, forecast q m) := by
  have reset : {code q m top log with touched := 0} = code q m top 0 := rfl
  simp only [check, reset, (readOnly q m top a b).1, (readOnly q m top a b).2,
    (wake q m top).1, (wake q m top).2]
  cases forecast q m <;> cases a <;> cases b <;> cases grant <;> rfl

theorem cache (q : Bool) (m : Count) :
    forecast q (down m) = !(forecast q m) := by
  obtain ⟨l,h⟩ := m
  cases q <;> cases l <;> rfl

-- Every accepted repair re-establishes the same code and cache invariant.
theorem preserved (q : Bool) (m : Count) (top a b grant : Bool) (log : Nat) :
    ∃ m' t' n, check (code q m top log) (forecast q m) a b grant =
      (code q m' t' n, forecast q m') := by
  rw [permission]
  split
  · rename_i hw
    refine ⟨down m, top ^^ (m.1 || m.2), 16383, ?_⟩
    rw [cache]
    generalize forecast q m = p at *
    cases p <;> cases a <;> cases b <;> cases grant <;> simp_all
  · exact ⟨m, top, 8256, rfl⟩

abbrev Input := Bool × Bool
def locked : State → Bool → List Input → List (State × Bool)
  | _, _, [] => []
  | s, p, (a,b) :: xs =>
    let next := check s p a b false
    next :: locked next.1 next.2 xs

-- No assumption on the observations, including streams of contradictions.
theorem frozenStream (q : Bool) (m : Count) (top : Bool) (log : Nat) (xs : List Input) :
    locked (code q m top log) (forecast q m) xs =
      List.replicate xs.length (code q m top 8256, forecast q m) := by
  induction xs generalizing log with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨a,b⟩ := x
    simp [locked, permission, ih, List.replicate_succ]

#print axioms silent
#print axioms startup
#print axioms readOnly
#print axioms wake
#print axioms permission
#print axioms cache
#print axioms preserved
#print axioms frozenStream

end Frozen
