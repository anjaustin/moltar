/- Four open rectangles, clocked copies between selected sites, 35 ticks.
   Packed sites 0..11: protected 6x2 field; 12..13: sensor S (vertical);
   14..15: prediction H; 16..17: warning W (both horizontal).
   Only pending occupancy at fixed sources enters the extra connections. -/
import Std

namespace Reconsider

structure State where
  bits : Nat
  pending : Nat
  legal : Bool
  touched : Nat
  deriving DecidableEq

def rest (x : Nat) : State := ⟨x,0,true,0⟩
def S : Nat := 4096
def H : Nat := 16384
def W : Nat := 65536
def pulse (b : Bool) (mask : Nat) := b.toNat * mask

def tick (s : State) (u : Nat) : State :=
  let a := s.pending ||| u
  let east := (a &&& s.bits &&& (2015 + H + W)) <<< 1
  let up := a &&& (s.bits ^^^ 262143)
  let north := ((up &&& 63) <<< 6) ||| ((up &&& S) <<< 1)
  ⟨s.bits ^^^ a, east ||| north, s.legal && (s.pending &&& u == 0), s.touched ||| a⟩

def tap (s : State) (i : Nat) := s.pending.testBit i
def run (s : State) (us : List Nat) := us.foldl tick s

abbrev Count := Bool × Bool
def pred (q : Bool) (m : Count) := q ^^ m.1
def down (m : Count) : Count := (!m.1, m.2 ^^ !m.1)
def core (q : Bool) (m : Count) :=
  640 + 256*q.toNat + 1024*m.1.toNat + 2048*m.2.toNat

-- The three terminal switches have no in-board successors.
abbrev Ends := Bool × Bool × Bool
def code (q : Bool) (m : Count) (w : Bool) (z : Ends) :=
  core q m + pulse (pred q m) H + pulse w W +
    pulse z.1 8192 + pulse z.2.1 32768 + pulse z.2.2 131072

def init (a b : Bool) : State :=
  let setup := (List.replicate 10 [64,0,0,0,0,0]).flatten
  let fill := [a.toNat,b.toNat,0,(!a).toNat,0,4+(!b).toNat,4,6,64,0,0,0,16,0,0,32,0,0]
  let t87 := run (rest 0) (setup ++ fill ++ [0,0,0,1,4,1,0,18,64])
  run t87 [0,pulse (tap t87 11) H,8,0,0,0,32,0,0]

structure Signals where
  forecast : Bool
  evidence : Bool
  mismatch : Bool
  warning : Bool
  commit : Bool
  armed : Bool
  deriving DecidableEq

-- tN is the state before injection at tick N. All sampled sites are sinks
-- or the protected output, none of which receive an external injection.
def cycle (x : Nat) (a b : Bool) : Signals × State :=
  let t1 := tick (rest x) H
  let t5 := run t1 [H,S,pulse a S,pulse b S]
  let t7 := run t5 [0,pulse (!a) S + pulse (tap t5 13) H]
  let t8 := tick t7 H
  let t9 := tick t8 (pulse (!b) S + pulse (tap t7 13) H)
  let t10 := tick t9 (S+W)
  let t11 := tick t10 (W + pulse (tap t9 13) H)
  let t12 := tick t11 (pulse (tap t8 15) W)
  let t13 := tick t12 (pulse (tap t8 15) W)
  let c := tap t12 17
  let t14 := tick t13 (pulse (tap t10 17) W + pulse c (H+16))
  let t15 := tick t14 (pulse (tap t13 17) W + pulse c (H+16))
  let t16 := tick t15 (pulse (tap t14 15) H)
  let t26 := run t16 ([32,0,0,0,1,4,1,0,18,64].map (pulse c))
  let t28 := run t26 [0,pulse (tap t26 11) H]
  let final := run t28 ([8,0,0,0,32,0,0].map (pulse c))
  (⟨tap t1 15, tap t5 13, tap t8 15, tap t10 17, c, tap t13 17⟩, final)

structure Control where
  p : Bool
  w : Bool
  deriving DecidableEq

def fire (v : Control) (e : Bool) := v.w && (v.p ^^ e)
def warning (v : Control) (e : Bool) := (!v.w) && (v.p ^^ e)
def update (v : Control) (e : Bool) : Control := ⟨v.p ^^ fire v e, warning v e⟩
def signals (v : Control) (e : Bool) : Signals :=
  ⟨v.p, e, v.p ^^ e, v.w, fire v e, warning v e⟩

def nextCount (v : Control) (m : Count) (e : Bool) :=
  if fire v e then down m else m

def ends (s : State) : Ends :=
  (s.bits.testBit 13, s.bits.testBit 15, s.bits.testBit 17)

set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

theorem startup (a b : Bool) :
    let s := init a b
    s.legal = true ∧ s.pending = 0 ∧
    s.bits = code (a && b) (false,false) false (false,false,false) := by
  cases a <;> cases b <;> decide +kernel

-- All 512 cases. touched is an OR over the 35 ticks, so an even number
-- of transient changes cannot masquerade as an untouched protected field.
theorem transition (q : Bool) (m : Count) (w a b : Bool) (z : Ends) :
    let v : Control := ⟨pred q m, w⟩
    let e := a && b
    let r := cycle (code q m w z) a b
    r.1 = signals v e ∧ r.2.legal = true ∧ r.2.pending = 0 ∧
    r.2.touched &&& 4095 = pulse (fire v e) 4095 ∧
    r.2.bits = code q (nextCount v m e) (warning v e) (ends r.2) := by
  obtain ⟨l,h⟩ := m
  obtain ⟨s,u,k⟩ := z
  cases l <;> cases h <;> cases q <;> cases w <;> cases a <;> cases b <;>
    cases s <;> cases u <;> cases k <;> decide +kernel

theorem nextControl (q : Bool) (m : Count) (w e : Bool) :
    let v : Control := ⟨pred q m, w⟩
    (⟨pred q (nextCount v m e), warning v e⟩ : Control) = update v e := by
  obtain ⟨l,h⟩ := m
  cases l <;> cases q <;> cases w <;> cases e <;> rfl

abbrev Input := Bool × Bool
def actual : Nat → List Input → List Signals
  | _, [] => []
  | x, (a,b) :: xs =>
    let r := cycle x a b
    r.1 :: actual r.2.bits xs

def expected : Control → List Bool → List Signals
  | _, [] => []
  | v, e :: xs => signals v e :: expected (update v e) xs

theorem streams (q : Bool) (m : Count) (w : Bool) (z : Ends) (xs : List Input) :
    actual (code q m w z) xs =
    expected ⟨pred q m,w⟩ (xs.map (fun x => x.1 && x.2)) := by
  induction xs generalizing m w z with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨a,b⟩ := x
    have h := transition q m w a b z
    simp only [actual, List.map, expected, h.1, h.2.2.2.2, ih, nextControl]

def audited : Nat → List Input → Prop
  | _, [] => True
  | x, (a,b) :: xs =>
    let r := cycle x a b
    r.2.legal = true ∧ r.2.pending = 0 ∧
      r.2.touched &&& 4095 = pulse r.1.commit 4095 ∧ audited r.2.bits xs

theorem everyCheck (q : Bool) (m : Count) (w : Bool) (z : Ends) (xs : List Input) :
    audited (code q m w z) xs := by
  induction xs generalizing m w z with
  | nil => trivial
  | cons x xs ih =>
    obtain ⟨a,b⟩ := x
    obtain ⟨sig,legal,drained,mask,out⟩ := transition q m w a b z
    rw [audited]
    refine ⟨legal,drained,?_,?_⟩
    · rw [sig]; exact mask
    · rw [out]; apply ih

theorem fromBlank (a b : Bool) (xs : List Input) :
    audited (init a b).bits xs ∧ actual (init a b).bits xs =
      expected ⟨a && b,false⟩ (xs.map (fun x => x.1 && x.2)) := by
  rw [(startup a b).2.2, streams]
  exact ⟨everyCheck _ _ _ _ _, by cases a <;> cases b <;> rfl⟩

-- The input examples in the next three theorems are observations e, not
-- latent truth labels seen by the circuit.
theorem twoEqual (v : Control) (e : Bool) :
    update (update v e) e = ⟨e,false⟩ := by
  obtain ⟨p,w⟩ := v
  cases p <;> cases w <;> cases e <;> rfl

theorem isolated (p : Bool) :
    let v : Control := ⟨p,false⟩
    fire v (!p) = false ∧ fire (update v (!p)) p = false ∧
    update (update v (!p)) p = v := by
  cases p <;> decide

-- The flag records whether the previous observation was wrong for this
-- fixed target. A final unpaired wrong sample is allowed.
def separated (y : Bool) : Bool → List Bool → Prop
  | _, [] => True
  | prev, e :: xs => (prev = true → e = y) ∧ separated y (y ^^ e) xs

theorem stable (y prev : Bool) (xs : List Bool) (ok : separated y prev xs) :
    ∀ r ∈ expected ⟨y,prev⟩ xs, r.forecast = y ∧ r.commit = false := by
  induction xs generalizing prev with
  | nil => simp [expected]
  | cons e xs ih =>
    obtain ⟨one,rest⟩ := ok
    have h : fire ⟨y,prev⟩ e = false ∧ update ⟨y,prev⟩ e = ⟨y, y ^^ e⟩ := by
      cases prev <;> cases y <;> cases e <;> simp_all [update, fire, warning]
    rw [expected, h.2]
    intro r hr
    rcases List.mem_cons.mp hr with rfl | mem
    · exact ⟨rfl,h.1⟩
    · exact ih _ rest r mem

-- The controller remembers the previous observation as p XOR w. It takes
-- the current observation exactly when the last two observations agree.
theorem lastTwo (v : Control) (e : Bool) :
    ((update v e).p ^^ (update v e).w) = e ∧
    (update v e).p = (if (v.p ^^ v.w) = e then e else v.p) := by
  obtain ⟨p,w⟩ := v
  cases p <;> cases w <;> cases e <;> decide

-- Histories below are stored newest first. The initial reading is q.
def after (q : Bool) : List Bool → Control
  | [] => ⟨q,false⟩
  | e :: xs => update (after q xs) e

theorem previous (q : Bool) (xs : List Bool) :
    ((after q xs).p ^^ (after q xs).w) = xs.headD q := by
  cases xs with
  | nil => cases q <;> rfl
  | cons e xs => exact (lastTwo (after q xs) e).1

-- A deterministic forecast may depend on the entire history. Require it
-- to hold on agreement, ignore a single exception following agreement,
-- and accept a repeated observation by its second occurrence.
structure Policy (q : Bool) (f : List Bool → Bool) : Prop where
  initial : f [] = q
  hold : ∀ xs e, e = f xs ∨ xs.headD q = f xs → f (e :: xs) = f xs
  pair : ∀ xs e, f (e :: e :: xs) = e

theorem meets (q : Bool) : Policy q (fun xs => (after q xs).p) := by
  refine ⟨rfl,?_,?_⟩
  · intro xs e h
    rw [after, (lastTwo _ _).2, previous]
    split
    · rename_i he
      rcases h with r | r
      · exact r
      · exact he.symm.trans r
    · rfl
  · intro xs e
    rw [after, after, twoEqual]

theorem unique {q : Bool} {f : List Bool → Bool} (spec : Policy q f) (xs : List Bool) :
    f xs = (after q xs).p := by
  induction xs with
  | nil => exact spec.initial
  | cons e xs ih =>
    rw [after, (lastTwo _ _).2, previous, ← ih]
    by_cases h : e = f xs ∨ xs.headD q = f xs
    · rw [spec.hold xs e h]
      split
      · rename_i he
        rcases h with r | r
        · exact r.symm
        · exact r.symm.trans he
      · rfl
    · have same : xs.headD q = e := by
        cases hx : xs.headD q <;> cases hf : f xs <;> cases e <;> simp_all
      rw [if_pos same]
      cases xs with
      | nil => simp [spec.initial] at h
      | cons x xs =>
        change x = e at same
        subst x
        exact spec.pair xs e

-- No policy with isolated-error protection can accept a clean change
-- earlier: the first prefix of a sustained change is that same exception.
theorem earliest {q : Bool} {f : List Bool → Bool} (spec : Policy q f) :
    f [!q] ≠ !q ∧ f [!q,!q] = !q := by
  have h := spec.hold [] (!q) (Or.inr spec.initial.symm)
  rw [h, spec.initial, spec.pair]
  cases q <;> decide

-- All four states are reachable even from a fixed enrollment. Any
-- representation supporting the current forecast and the two possible
-- next forecasts must distinguish them, even if it never exposes w.
theorem reachable (q : Bool) (v : Control) : ∃ xs, after q xs = v := by
  obtain ⟨p,w⟩ := v
  cases w
  · exact ⟨[p,p],twoEqual (after q []) p⟩
  · refine ⟨[!p,p,p],?_⟩
    rw [after,after,after,twoEqual]
    cases p <;> rfl

def view (v : Control) := (v.p, (update v false).p, (update v true).p)

theorem distinguish (u v : Control) (same : view u = view v) : u = v := by
  obtain ⟨a,b⟩ := u
  obtain ⟨c,d⟩ := v
  revert same
  cases a <;> cases b <;> cases c <;> cases d <;> decide

-- Source limit independent of grids, storage capacity and policy. Forecast
-- number n may use just the first n observations (indices 0 through n-1).
abbrev Predictor := (Nat → Bool) → Nat → Bool
def Causal (f : Predictor) :=
  ∀ (a b : Nat → Bool) (n : Nat), (∀ i < n, a i = b i) → f a n = f b n

def burst (p : Bool) (k i : Nat) := if i < k then !p else p

-- Any response after n observations of a lasting change is also made
-- on an n-observation glitch followed by the old regime forever.
theorem ambiguity {f : Predictor} (causal : Causal f) (p : Bool) (n : Nat) :
    f (fun _ => !p) n = f (burst p n) n := by
  apply causal
  intro i hi
  simp [burst,hi]

theorem delay {f : Predictor} (causal : Causal f) (p : Bool) (k : Nat)
    (reject : ∀ m ≤ k, ∀ n, f (burst p m) n = p) :
    ∀ n ≤ k, f (fun _ => !p) n = p := by
  intro n hn
  exact (ambiguity causal p n).trans (reject n hn n)

theorem noPerfectFilter {f : Predictor} (causal : Causal f) (p : Bool)
    (reject : ∀ m n, f (burst p m) n = p) :
    ¬ ∃ n, f (fun _ => !p) n = !p := by
  rintro ⟨n,h⟩
  rw [ambiguity causal p n, reject] at h
  cases p <;> contradiction

#print axioms startup
#print axioms transition
#print axioms nextControl
#print axioms streams
#print axioms everyCheck
#print axioms fromBlank
#print axioms twoEqual
#print axioms isolated
#print axioms stable
#print axioms lastTwo
#print axioms previous
#print axioms meets
#print axioms unique
#print axioms earliest
#print axioms reachable
#print axioms distinguish
#print axioms ambiguity
#print axioms delay
#print axioms noPerfectFilter

end Reconsider
