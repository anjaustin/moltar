/-
  Lean 4.23.0, standard library only. The finite grid, the comparison
  circuit and word composition are separate specifications. The geometric
  argument connecting them is in README.md.
-/
import Std

namespace Routing

def q (s : Int) : Int := min 127 (max 0 ((s + 8) / 16))

theorem coefficients (p b w u s v : Bool) :
    let east := q (6*w.toNat + 6*u.toNat)
    let north := q (16*s.toNat - 16*(v.toNat : Int))
    let turn := q (16*p.toNat - 16*(b.toNat : Int))
    let hold := q (16*b.toNat - 16*(p.toNat : Int))
    q (8*east + 8*north) = ((w && u) || (s && !v)).toNat ∧
    q (16*turn + 16*hold) = (p ^^ b).toNat := by
  cases p <;> cases b <;> cases w <;> cases u <;> cases s <;> cases v <;> decide

theorem carryLaw (p b : Bool) :
    b.toNat + p.toNat = (p ^^ b).toNat + 2 * (p && b).toNat := by
  cases p <;> cases b <;> decide

-- A cell receiving n separate visits sends floor((n+b)/2) east.
def visits : Nat → Bool → Nat × Nat
  | 0, b => (b.toNat, 0)
  | n+1, b =>
    let rest := visits n (!b)
    (rest.1, b.toNat + rest.2)

theorem splitVisits (n : Nat) (b : Bool) :
    visits n b = ((n+b.toNat)%2, (n+b.toNat)/2) := by
  induction n generalizing b with
  | zero => cases b <;> decide
  | succ n ih =>
    cases b <;> simp [visits, ih] <;> omega

-- Each input pair is (initial bit, number of arrivals from the south).
-- The outputs are the new word and total eastward overflow.
def rowSum : List (Bool × Nat) → Nat → Nat × Nat
  | [], carry => (0, carry)
  | (b,n) :: xs, carry =>
    let d := visits (n+carry) b
    let rest := rowSum xs d.2
    (d.1 + 2*rest.1, rest.2)

def weighted : List (Bool × Nat) → Nat
  | [] => 0
  | (b,n) :: xs => b.toNat + n + 2*weighted xs

theorem rowLaw (xs : List (Bool × Nat)) (carry : Nat) :
    (rowSum xs carry).1 + 2^xs.length * (rowSum xs carry).2 = weighted xs + carry := by
  induction xs generalizing carry with
  | nil => simp [rowSum, weighted]
  | cons x xs ih =>
    obtain ⟨b,n⟩ := x
    have h := ih ((n+carry+b.toNat)/2)
    simp only [rowSum, splitVisits, weighted, List.length_cons, Nat.pow_succ,
      Nat.mul_right_comm (2^xs.length) 2]
    omega

-- 3x3 synchronous execution. Row 0 is the south edge. Movement masks
-- exclude the eastmost column (0xdb) and northern row (0x3f).
def clock (v : Nat × Nat) (inject : Nat) : Nat × Nat :=
  let b := v.1
  let p := v.2 ||| inject
  (b ^^^ p, ((p &&& b &&& 0xdb) <<< 1) |||
             ((p &&& (511 ^^^ b) &&& 0x3f) <<< 3))

def frame (advance : Bool) (state : Nat × Nat) (a b : Bool) : Bool × Nat × Nat :=
  let u := 2*(!a).toNat
  let v := 8*(!b).toNat
  let mid := [2*a.toNat, 8*b.toNat, 1, 0,
              if advance then u ||| v else u, if advance then 0 else v].foldl clock state
  (mid.2.testBit 8, [1, 4, 0, 64, 0, 0].foldl clock mid)

def gate (state : Nat) := frame false (state, 0)

def lookup (op : Nat) (a b : Bool) : Bool := op.testBit (a.toNat + 2*b.toNat)

def small : List Nat :=
  [35, 228, 12, 136, 146, 209, 73, 137, 0, 219, 87, 242, 128, 218, 72, 222]

set_option maxRecDepth 4096
set_option maxHeartbeats 4000000

-- All sixteen programs and four queries, including exact restoration.
theorem gates : (List.range 16).all (fun op =>
    [false, true].all fun a => [false, true].all fun b =>
      let state := small[op]?.getD 512
      state < 256 && gate state a b == (lookup op a b, state, 0)) = true := by
  decide +kernel

-- Equal pulse counts in different orders. The earlier pulse at site 2
-- avoids a collision. The two settled programs differ only at site 5.
theorem change :
    [1,1,1,1,4,1,0,0,0,0].foldl clock (0,0) = (41,0) ∧
    [1,1,1,4,1,1,0,0,0,0].foldl clock (0,0) = (9,0) ∧
    (41 ^^^ 9 : Nat) = 2^5 ∧
    [false,true].all (fun a => [false,true].all fun b =>
      gate 41 a b == (a && b, 41, 0) && gate 9 a b == (a ^^ b, 9, 0)) = true := by
  decide +kernel

-- Move one late input one tick earlier. No operation decoder appears
-- in frame or clock. These four names are the reference specification.
inductive Mode where
  | andGate | norGate | nandGate | orGate
open Mode

def code : Mode → Nat × Nat
  | andGate => (43,0)
  | norGate => (283,0)
  | nandGate => (139,0)
  | orGate => (187,0)

def nextMode : Mode → Mode
  | andGate => norGate
  | norGate => nandGate
  | nandGate => orGate
  | orGate => andGate

def answer (m : Mode) (a b : Bool) : Bool :=
  match m with
  | andGate => a && b
  | norGate => !(a || b)
  | nandGate => !(a && b)
  | orGate => a || b

def advance (m : Mode) (a b : Bool) := if a || b then m else nextMode m

-- Each isolated boundary pulse gets five ticks to leave the grid.
def inject (state : Nat × Nat) (pulse : Nat) :=
  [pulse, 0, 0, 0, 0].foldl clock state

def seeds : List (List Nat) :=
  [[0,0,0,6], [0,0,0,0,2,2], [0,0,0,0,3], [3,6], [1], [0,3], [0], [0,6],
   [], [0,1], [0,0,0,1,1], [0,0,3,3,3,6], [6,6], [0,0], [3], [0,0,0,0,0,0,6]]

theorem coldStart : (List.range 16).all (fun op =>
    let ports := seeds[op]?.getD []
    ports.all (fun k => [0,1,2,3,6].contains k) &&
    ports.foldl (fun s k => inject s (1 <<< k)) (0,0) == (small[op]?.getD 512,0)) = true := by
  decide +kernel

theorem allStates : (List.range 512).all (fun s =>
    [false,true].all fun a => [false,true].all fun b =>
      let fixed := gate s a b
      let moving := frame true (s,0) a b
      fixed.2 == (s,0) && fixed.1 == moving.1 && moving.2.2 == 0 &&
        (if a || b then moving.2.1 == s else true)) = true := by
  decide +kernel

def trigger (s : Nat × Nat) := (frame true s false false).2

theorem fourthPower : (List.range 512).all (fun s =>
    trigger (trigger (trigger (trigger (s,0)))) == (s,0)) = true := by
  decide +kernel

-- Two 00 writes. B=0 at tick 4 or 6; all other injections identical.
def delayed (s : Nat × Nat) := [0,0,1,0,2,0,9,4,0,64,0,0].foldl clock s

theorem orderMemory :
    let x := delayed (trigger (0,0))
    let y := trigger (delayed (0,0))
    x = (48,0) ∧ y = (272,0) ∧
    frame false x false true = (false,x) ∧ frame false y false true = (true,y) := by
  decide +kernel

-- Four isolated boundary pulses from a blank field. Each gets five ticks.
theorem boot : [1,1,1,8].foldl inject (0,0) = code andGate := by decide +kernel

theorem oneFrame (m : Mode) (a b : Bool) :
    frame true (code m) a b = (answer m a b, code (advance m a b)) := by
  cases m <;> cases a <;> cases b <;> decide +kernel

def run (s : Nat × Nat) : List (Bool × Bool) → List Bool × Nat × Nat
  | [] => ([],s)
  | (a,b) :: xs =>
    let r := frame true s a b
    let rest := run r.2 xs
    (r.1 :: rest.1, rest.2)

def spec (m : Mode) : List (Bool × Bool) → List Bool × Nat × Nat
  | [] => ([],code m)
  | (a,b) :: xs =>
    let rest := spec (advance m a b) xs
    (answer m a b :: rest.1, rest.2)

theorem streams (m : Mode) (xs : List (Bool × Bool)) :
    run (code m) xs = spec m xs := by
  induction xs generalizing m with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨a,b⟩ := x
    simp only [run, spec, oneFrame, ih]

-- A pulse is classified by two cuts of its label: strictly before the
-- probe, and no later than the probe. A marker changes only the second cut.
abbrev Time := Bool × Bool
def bit (b : Bool) : Time := (b,b)
def marker : Time := (false,true)

def cut (k t : Nat) : Time := (decide (t < k), decide (t ≤ k))
def earlier (a b : Time) : Time := (a.1 || b.1, a.2 || b.2)
def later (a b : Time) : Time := (a.1 && b.1, a.2 && b.2)

theorem compareCuts (k x y : Nat) :
    earlier (cut k x) (cut k y) = cut k (min x y) ∧
    later (cut k x) (cut k y) = cut k (max x y) := by
  simp [earlier, later, cut, Nat.min_def, Nat.max_def]
  split <;> simp_all <;> omega

-- Two successive visits, with idle ticks omitted. Old bit true routes east.
def visit (b : Bool) (t : Time) : Bool × Time × Time :=
  (!b, if b then t else bit false, if b then bit false else t)

def swap (b : Bool) (w s : Time) : Time × Time :=
  if b then (earlier w s, later w s) else (later w s, earlier w s)

theorem twoVisits (b : Bool) (w s : Time) :
    let first := visit b (earlier w s)
    let last := visit first.1 (later w s)
    last.1 = b ∧
    (earlier first.2.1 last.2.1, earlier first.2.2 last.2.2) = swap b w s := by
  cases b <;> simp [visit, swap, earlier, later, bit]

abbrev Triple := Time × Time × Time

-- Three cells west to east. Return north departures and whether a
-- marker visited the last cell, before its departure.
def row (r : Nat) (w : Time) (s : Triple) : Triple × Bool :=
  let x := swap (r.testBit 0) w s.1
  let y := swap (r.testBit 1) x.1 s.2.1
  let z := swap (r.testBit 2) y.1 s.2.2
  ((x.2, y.2, z.2), y.1 == marker || s.2.2 == marker)

def tile (r : Nat) (a b c : Bool) : Bool × Bool × Bool × Bool :=
  let t0 := row r (bit a) (bit false, bit c, bit false)
  let t1 := row (r >>> 3) marker t0.1
  let t2 := row (r >>> 6) (bit b) t1.1
  let t3 := row (r >>> 9) (bit false) t2.1
  let t4 := row (r >>> 12) (bit false) t3.1
  (t3.2, t4.1.1.1, t4.1.2.1.1, t4.1.2.2.1)

def logic : List Nat :=
  [32685,32692,32538,32529,32758,32502,32738,32494,
   32766,32298,29142,32342,32757,31402,32734,32501]

-- No north edge is strictly before this marker, even with carry-in set.
theorem operations : (List.range 16).all (fun op =>
    [false,true].all fun a => [false,true].all fun b => [false,true].all fun c =>
      tile (logic[op]?.getD 0) a b c == (lookup op a b, false, false, false)) = true := by
  decide +kernel

def addBit (a b c : Bool) : Bool × Bool :=
  let t := tile 9180 a b c
  (t.1, t.2.2.2)

theorem fullAdder (a b c : Bool) :
    let t := tile 9180 a b c
    t.2.1 = false ∧ t.2.2.1 = false ∧
    (addBit a b c).1.toNat + 2 * (addBit a b c).2.toNat = a.toNat + b.toNat + c.toNat := by
  cases a <;> cases b <;> cases c <;> decide +kernel

-- A list of operand pairs is little endian. The empty suffix is the
-- physical extra slice with a=b=0, which exposes the carry as a sum bit.
def value (f : Bool × Bool → Bool) : List (Bool × Bool) → Nat
  | [] => 0
  | x :: xs => (f x).toNat + 2 * value f xs

def ripple : List (Bool × Bool) → Bool → Nat
  | [], c => (addBit false false c).1.toNat
  | (a,b) :: xs, c =>
    let d := addBit a b c
    d.1.toNat + 2 * ripple xs d.2

theorem addition (xs : List (Bool × Bool)) (carry : Bool) :
    ripple xs carry = value Prod.fst xs + value Prod.snd xs + carry.toNat := by
  induction xs generalizing carry with
  | nil => cases carry <;> decide +kernel
  | cons x xs ih =>
    obtain ⟨a,b⟩ := x
    simp only [ripple, ih, value]
    have h := (fullAdder a b carry).2.2
    omega

#print axioms coefficients
#print axioms carryLaw
#print axioms splitVisits
#print axioms rowLaw
#print axioms gates
#print axioms change
#print axioms coldStart
#print axioms allStates
#print axioms fourthPower
#print axioms orderMemory
#print axioms boot
#print axioms oneFrame
#print axioms streams
#print axioms compareCuts
#print axioms twoVisits
#print axioms operations
#print axioms fullAdder
#print axioms addition

end Routing
