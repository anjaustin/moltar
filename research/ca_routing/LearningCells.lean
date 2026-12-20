/- Synchronous five-site learning leaves and four-site OR gates. Lean 4.23.0.
   A clocked wire copies an occupancy bit, never an orientation. No outputs
   are fed to the specifications as inputs. "b" means already excluded. -/
import Std

namespace LearningCells

structure State where
  bits : Nat
  pending : Nat
  legal : Bool
  touched : Nat
  deriving DecidableEq

def tick (east north width : Nat) (s : State) (drive : Nat) : State :=
  let a := s.pending ||| drive
  let e := (a &&& s.bits &&& east) <<< 1
  let n := (a &&& (31 ^^^ s.bits) &&& north) <<< width
  ⟨s.bits ^^^ a, e ||| n, s.legal && (s.pending &&& drive == 0), s.touched ||| a⟩

def fresh (s : State) : State := ⟨s.bits,s.pending,true,0⟩
def pulse (b : Bool) (n : Nat) := b.toNat * n
def tap (s : State) (i : Nat) := s.pending.testBit i
abbrev Aux := Bool × Bool × Bool × Bool

-- The two terminal sites may retain arbitrary orientations and pending
-- arrivals at the start of a frame. None of their exits lead back in.
def code (old b : Bool) (z : Aux) : State :=
  let v := if old then 2 else 4
  ⟨pulse b (if old then 5 else 3) + pulse z.1 v + pulse z.2.1 16,
   pulse z.2.2.1 v + pulse z.2.2.2 16, true, 0⟩

def aux (old : Bool) (s : State) : Aux :=
  let i := if old then 1 else 2
  (s.bits.testBit i, s.bits.testBit 4, tap s i, tap s 4)

-- First experiment: W,V,R,G,Z. V north of W; R isolated; Z east of G.
-- A pair of copies of V reads G. Z can drive W and R simultaneously.
def original (s : State) (x neg : Bool) : Bool × State :=
  let f := tick 8 1 1
  let t1 := f s (x.toNat + pulse neg 8)
  let a := tap t1 1
  let t3 := f (f t1 x.toNat) (pulse a 8)
  let t4 := f t3 (pulse a 8)
  (a, f t4 (pulse neg 8 + pulse (tap t3 4) 5))

set_option maxHeartbeats 8000000
set_option maxRecDepth 8192

theorem originalLaw (b x neg : Bool) (z : Aux) :
    let (a,u) := original (code true b z) x neg
    a = (x && !b) ∧ u.legal = true ∧
    u.touched &&& 4 = pulse (a && neg) 4 ∧
    fresh u = code true (b || (x && neg)) (aux true u) := by
  obtain ⟨i,j,k,l⟩ := z
  cases i <;> cases j <;> cases k <;> cases l <;>
    cases b <;> cases x <;> cases neg <;> decide +kernel

-- Common OR tree node. Its two data ports toggle twice; exactly the
-- second left and first right departures can reach the top-right sink.
def join (z left right : Bool) : Bool × State :=
  let f := tick 5 3 2
  let a := f ⟨pulse z 8,0,true,0⟩ (pulse left 4)
  let b := f a (pulse left 4 + pulse right 2)
  (tap b 3, f b (pulse right 2))

theorem joinLaw (z left right : Bool) :
    let (a,u) := join z left right
    a = (left || right) ∧ u.legal = true ∧ u.pending = 0 ∧
    u.bits = pulse (z ^^ a) 8 := by
  cases z <;> cases left <;> cases right <;> decide +kernel

inductive Tree where
  | leaf (v : Bool)
  | node (sink : Bool) (left right : Tree)

def readTree : Tree → Bool
  | .leaf v => v
  | .node z l r => (join z (readTree l) (readTree r)).1

def values : Tree → List Bool
  | .leaf v => [v]
  | .node _ l r => values l ++ values r

theorem treeLaw (t : Tree) : readTree t = (values t).any id := by
  induction t with
  | leaf v => simp [values,readTree]
  | node z l r hl hr =>
    have h : (join z (readTree l) (readTree r)).1 = (readTree l || readTree r) :=
      (joinLaw z (readTree l) (readTree r)).1
    rw [readTree, h, hl, hr, values, List.any_append]

-- Second experiment: R,W,V form a vertical column; G,Z a horizontal row.
-- There is no copy into W on a write: the pulse must travel north from R.
def cell := tick 8 3 1

def phase (s : State) (x enable : Bool) : State :=
  let t1 := cell s (pulse x 2 + pulse enable 8)
  let a := tap t1 2
  let t3 := cell (cell t1 (pulse x 2)) (pulse a 8)
  let t4 := cell t3 (pulse a 8)
  cell (cell t4 (pulse enable 8 + (tap t3 4).toNat)) 0

theorem phaseLaw (b x enable : Bool) (z : Aux) :
    let u := phase (code false b z) x enable
    u.legal = true ∧ u.touched &&& 1 = ((!b) && x && enable).toNat ∧
    fresh u = code false (b || (x && enable)) (aux false u) := by
  obtain ⟨i,j,k,l⟩ := z
  cases i <;> cases j <;> cases k <;> cases l <;>
    cases b <;> cases x <;> cases enable <;> decide +kernel

abbrev Bits := Bool × Bool × Bool × Bool
def parity (x : Bits) := x.1 ^^ x.2.1 ^^ x.2.2.1 ^^ x.2.2.2

structure Result where
  first : Bool
  second : Bool
  vote : Bool
  state : State

-- Four selected raw data bits (unselected positions are zeros). The
-- repeated data clears G after the two reads. W always returns to b.
def probe (s : State) (x : Bits) : Result :=
  let a := pulse x.1 8
  let b := pulse x.2.1 8
  let c := pulse x.2.2.1 8
  let d := pulse x.2.2.2 8
  let t5 := [a,b,c,d,8].foldl cell s
  let t6 := cell t5 8
  let pos := tap t5 4
  let t7 := cell t6 (a + pulse pos 2)
  let final := [b + pulse pos 2,c,d,0,0,0,0].foldl cell t7
  ⟨pos,tap t6 4,tap t7 2,final⟩

theorem probeLaw (b : Bool) (z : Aux) (x : Bits) :
    let r := probe (code false b z) x
    r.first = parity x ∧ r.second = !(parity x) ∧ r.vote = (parity x && !b) ∧
    r.state.legal = true ∧ r.state.pending = 0 ∧ r.state.touched &&& 1 = 0 ∧
    fresh r.state = code false b (aux false r.state) := by
  obtain ⟨i,j,k,l⟩ := z
  obtain ⟨a,c,d,e⟩ := x
  cases i <;> cases j <;> cases k <;> cases l <;>
    cases b <;> cases a <;> cases c <;> cases d <;> cases e <;> decide +kernel

structure Outcome where
  vote : Bool
  legal : Bool
  writes : Nat
  state : State

def train (s : State) (x : Bits) (y : Bool) : Outcome :=
  let r := probe s x
  let a := phase (fresh r.state) r.first (!y)
  let u := phase (fresh a) r.second y
  ⟨r.vote, r.state.legal && a.legal && u.legal,
   (r.state.touched &&& 1) + (a.touched &&& 1) + (u.touched &&& 1), fresh u⟩

theorem trainLaw (b : Bool) (z : Aux) (x : Bits) (y : Bool) :
    let r := train (code false b z) x y
    r.vote = (parity x && !b) ∧ r.legal = true ∧
    r.writes = (!b && (parity x ^^ y)).toNat ∧
    r.state = code false (b || (parity x ^^ y)) (aux false r.state) := by
  unfold train
  have p' := probeLaw b z x
  generalize probe (code false b z) x = q at p' ⊢
  obtain ⟨q1,q2,qv,ql,_,qt,qs⟩ := p'
  simp only [q1,q2,qv,ql,qt,qs]
  have a := phaseLaw b (parity x) (!y) (aux false q.state)
  generalize phase (code false b (aux false q.state)) (parity x) (!y) = u at a ⊢
  obtain ⟨ul,ut,us⟩ := a
  simp only [ul,ut,us]
  have c := phaseLaw (b || (parity x && !y)) (!(parity x)) y (aux false u)
  generalize phase (code false (b || (parity x && !y)) (aux false u)) (!(parity x)) y = w at c ⊢
  obtain ⟨wl,wt,ws⟩ := c
  have read (s : State) : aux false (fresh s) = aux false s := rfl
  simp only [wl,wt,read]
  rw [ws]
  cases b <;> cases y <;> cases hp : parity x <;> simp

abbrev Row := Bits × Option Bool
abbrev Observation := Bool × Bool × Nat

def row (s : State) (x : Bits) : Option Bool → Outcome
  | some y => train s x y
  | none =>
    let r := probe s x
    ⟨r.vote,r.state.legal,r.state.touched &&& 1,fresh r.state⟩

def conflict (x : Bits) : Option Bool → Bool
  | some y => parity x ^^ y
  | none => false

theorem rowLaw (b : Bool) (z : Aux) (x : Bits) (y : Option Bool) :
    let r := row (code false b z) x y
    r.vote = (parity x && !b) ∧ r.legal = true ∧ r.writes = (!b && conflict x y).toNat ∧
    r.state = code false (b || conflict x y) (aux false r.state) := by
  cases y with
  | some y => exact trainLaw b z x y
  | none =>
    obtain ⟨_,_,v,h,_,t,p⟩ := probeLaw b z x
    simp only [row,conflict,Bool.or_false,Bool.and_false]
    exact ⟨v,h,t,p⟩

def run (s : State) : List Row → List Observation
  | [] => []
  | (x,y) :: xs =>
    let r := row s x y
    (r.vote,r.legal,r.writes) :: run r.state xs

def expected (b : Bool) : List Row → List Observation
  | [] => []
  | (x,y) :: xs =>
    (parity x && !b,true,(!b && conflict x y).toNat) :: expected (b || conflict x y) xs

theorem streams (xs : List Row) (b : Bool) (z : Aux) :
    run (code false b z) xs = expected b xs := by
  induction xs generalizing z b with
  | nil => rfl
  | cons p xs ih =>
    obtain ⟨x,y⟩ := p
    obtain ⟨v,h,w,u⟩ := rowLaw b z x y
    rw [run, v, h, w, u, ih, expected]

theorem frozen (xs : List Row) (z : Aux) :
    run (code false true z) xs = List.replicate xs.length (false,true,0) := by
  rw [streams]
  induction xs with
  | nil => rfl
  | cons p xs ih =>
    obtain ⟨x,y⟩ := p
    simp [expected,ih,List.replicate_succ]

-- Two consecutive reads of a horizontal pair. These are the timed
-- primitives used by tables.py; they work for either sink orientation.
def both (z a b : Bool) : Bool × Bool × State :=
  let f := tick 1 0 1
  let t2 := f (f ⟨pulse z 2,0,true,0⟩ a.toNat) b.toNat
  let t3 := f t2 b.toNat
  (tap t2 1,tap t3 1,f (f t3 a.toNat) 0)

theorem bothLaw (z a b : Bool) :
    let r := both z a b
    r.1 = (a && b) ∧ r.2.1 = (!a && b) ∧
    r.2.2.legal = true ∧ r.2.2.pending = 0 ∧
    r.2.2.bits = pulse (r.2.2.bits.testBit 1) 2 := by
  cases z <;> cases a <;> cases b <;> decide +kernel

-- Two ANDs followed by a join. One pulse slot per signal, with delays
-- and fan-out provided by the same fixed copy mechanism as the learner.
def select (z : Bits) (x left right : Bool) : Bool :=
  let rail := both z.1 x true
  let l := (both z.2.1 rail.2.1 left).1
  let r := (both z.2.2.1 rail.1 right).1
  (join z.2.2.2 l r).1

theorem selectLaw (z : Bits) (x left right : Bool) :
    select z x left right = if x then right else left := by
  obtain ⟨a,b,c,d⟩ := z
  cases a <;> cases b <;> cases c <;> cases d <;>
    cases x <;> cases left <;> cases right <;> decide +kernel

inductive Circuit where
  | fixed (value : Bool)
  | mux (left right : Circuit)

def compile : Nat → (List Bool → Bool) → Circuit
  | 0, f => .fixed (f [])
  | n+1, f => .mux (compile n (fun xs => f (false :: xs)))
                    (compile n (fun xs => f (true :: xs)))

-- "sinks" permits arbitrary terminal orientations even at different
-- nodes, indexed by the binary path from the root.
def eval (sinks : List Bool → Bits) (path : List Bool) : Circuit → List Bool → Bool
  | .fixed v, _ => v
  | .mux l r, xs => select (sinks path) (xs.headD false)
      (eval sinks (false :: path) l xs.tail) (eval sinks (true :: path) r xs.tail)

theorem everyTable (sinks : List Bool → Bits) (path xs : List Bool) (f : List Bool → Bool) :
    eval sinks path (compile xs.length f) xs = f xs := by
  induction xs generalizing path f with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.length_cons,compile,eval,selectLaw,List.headD_cons,List.tail_cons,ih]
    cases a <;> rfl

end LearningCells
