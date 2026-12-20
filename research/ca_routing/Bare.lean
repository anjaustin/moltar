/- An 11-by-11 open grid with one initial pulse mask. No copied signals,
   external clocked launches or external writes during the computation.
   All departures use the old orientation. Lean 4.23.0, Std only. -/
import Std

namespace Bare

def atSite (x y : Nat) := 1 <<< (x + 11*y)
def mark (v : Bool) (x y : Nat) := v.toNat * atSite x y
def line (y : Nat) := 511 <<< (11*y) -- x = 0..8
def edge := (List.range 11).foldl (fun m y => m ||| atSite 10 y) 0
def top := 2047 <<< 110
def full := (1 <<< 121) - 1

structure State where
  b : Nat
  p : Nat
  escaped : Bool
  visits : Nat

def step (z : State) : State :=
  let e := z.p &&& z.b
  let n := z.p &&& (z.b ^^^ full)
  let leak := z.escaped || (e &&& edge != 0) || (n &&& top != 0)
  ⟨z.b ^^^ z.p, ((e &&& (edge ^^^ full)) <<< 1) ||| ((n &&& (top ^^^ full)) <<< 11),
   leak, z.visits ||| z.p⟩

def start (x₀ x₁ y q₀ q₁ cut : Bool) : State :=
  -- West arm: teacher, gate, record and working site are at x=0..3
  -- on row 8; south arm interchanges coordinates and directions.
  let b := atSite 0 8 + mark (!cut) 2 8 + (31 <<< (8*11+3)) +
           atSite 8 1 + mark cut 8 2 + (15 <<< (3*11+4)) + line 9 + line 10
  let p := mark x₀ 1 8 + mark x₁ 8 1 + mark (!y) 0 8 + mark (!y) 8 0 +
           mark q₀ 3 4 + mark q₁ 4 3
  ⟨b,p,false,0⟩

def records := atSite 2 8 + atSite 8 2
def working := atSite 3 8 + atSite 8 3
def output (s : State) := s.p.testBit (8 + 11*8)

set_option maxHeartbeats 8000000
set_option maxRecDepth 8192

-- visits accumulates every tick, including the silent intervals before
-- and after the only possible write. No pulse crosses a tile boundary
-- through the read at tick 9. An isolated tile drains by tick 14.
theorem teach (x₀ x₁ y q₀ q₁ cut : Bool) :
    let d₀ := x₀ && !y
    let d₁ := x₁ && !y
    let t2 := step (step (start x₀ x₁ y q₀ q₁ cut))
    let t3 := step t2
    let t4 := step t3
    let t8 := step (step (step (step { t4 with visits := t3.p })))
    let t9 := step t8
    let t10 := step t9
    let t14 := step (step (step (step t10)))
    t2.visits &&& records = 0 ∧
    t2.p &&& records = mark d₀ 2 8 + mark d₁ 8 2 ∧
    t3.p &&& working = mark (d₀ && !cut) 3 8 + mark (d₁ && !cut) 8 3 ∧
    t4.p &&& working = mark q₀ 3 8 + mark q₁ 8 3 ∧
    t14.visits &&& records = 0 ∧ t10.escaped = false ∧ t14.p = 0 ∧
    output t8 = ((d₀ || d₁) && !cut) ∧
    output t9 = ((q₀ && (!d₀ || cut)) || (q₁ && (!d₁ || cut))) := by
  cases x₀ <;> cases x₁ <;> cases y <;> cases q₀ <;> cases q₁ <;> cases cut <;> decide +kernel

def run (s : State) : Nat → State
  | 0 => s
  | n+1 => step (run s n)

theorem stopped (s : State) (empty : s.p = 0) (n : Nat) : run s n = s := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [run,ih]
    obtain ⟨b,p,e,v⟩ := s
    simp only at empty
    subst p
    simp [step]

-- Each raw bit is a candidate literal. The readout is the OR of the
-- literals that have not been excluded by a negative example.
def disj (a b x₀ x₁ : Bool) := (a && x₀) || (b && x₁)

theorem retained (a b x₀ x₁ : Bool) :
    let y := disj a b x₀ x₁
    let l := !(x₀ && !y)
    let r := !(x₁ && !y)
    (a → l) ∧ (b → r) ∧ disj l r x₀ x₁ = y := by
  cases a <;> cases b <;> cases x₀ <;> cases x₁ <;> decide

end Bare
