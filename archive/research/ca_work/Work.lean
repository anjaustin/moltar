/- Cost and protection contracts, Lean 4.23.0, Std only.
   A pulse visits the switch on the clock when the pulse is observed.
   Scheduled copies of the observed bit cost separate slots. -/
import Std

namespace Work

-- Two visits to the working switch, separated by a single tick.
-- The vertical terminal receives a pulse exactly when the old bit was low.
def snapshot (blocked : Bool) : Bool × Bool × Bool :=
  let next := !blocked
  (!blocked, !next, !next)

theorem snapshotLaw (blocked : Bool) :
    snapshot blocked = (!blocked, blocked, blocked) := by
  cases blocked <;> decide

def uses (m : Nat) :=
  (m.testBit 0).toNat + (m.testBit 1).toNat + (m.testBit 2).toNat + (m.testBit 3).toNat

structure State where
  bits : Nat
  pending : Nat
  visits : Nat
  legal : Bool

-- A 2×2 join in southwest-first order, masks 5 for east and 3 for north.
def tick (s : State) (drive : Nat) : State :=
  let a := s.pending ||| drive
  let e := (a &&& s.bits &&& 5) <<< 1
  let n := (a &&& (15 ^^^ s.bits) &&& 3) <<< 2
  ⟨s.bits ^^^ a, e ||| n, s.visits + uses a, s.legal && (s.pending &&& drive == 0)⟩

def gate (z l r : Bool) : Bool × State :=
  let a := tick ⟨8*z.toNat, 0, 0, true⟩ (4*l.toNat)
  let b := tick a (4*l.toNat+2*r.toNat)
  (b.pending.testBit 3, tick b (2*r.toNat))

def cost (l r : Bool) := 2*l.toNat + 2*r.toNat + (l || r).toNat

theorem gateLaw (z l r : Bool) :
    let (v,s) := gate z l r
    v = (l || r) ∧ s.visits = cost l r ∧ s.legal = true ∧
      s.pending = 0 ∧ s.bits = 8*(z ^^ v).toNat := by
  cases z <;> cases l <;> cases r <;> decide +kernel

theorem symmetric (l r : Bool) : cost l r = cost r l ∧ (l || r) = (r || l) := by
  cases l <;> cases r <;> decide

-- Each list describes the unaffected sibling signals on a leaf-to-root path.
-- Sibling subtrees have identical internal costs before and after the removal.
def path (active : Bool) : List Bool → Nat
  | [] => 0
  | b :: bs => cost active b + path (active || b) bs

def saved : List Bool → Nat
  | [] => 0
  | true :: _ => 2
  | false :: bs => 3 + saved bs

theorem difference (bs : List Bool) : path true bs = path false bs + saved bs := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    cases b <;> simp [path, saved, cost] <;> omega

theorem upper (bs : List Bool) : saved bs ≤ 3*bs.length := by
  induction bs with
  | nil => simp [saved]
  | cons b bs ih => cases b <;> simp [saved] <;> omega

theorem lower (b : Bool) (bs : List Bool) : 2 ≤ saved (b :: bs) := by
  cases b <;> simp [saved] <;> omega

theorem noOtherWitness (d : Nat) : saved (List.replicate d false) = 3*d := by
  induction d with
  | zero => rfl
  | succ d ih => rw [List.replicate_succ, saved, ih]; omega

def paired (live x : Bool) (yes no : List Bool) :=
  path (live && x) yes + path (live && !x) no

theorem pairedDifference (x : Bool) (yes no : List Bool) :
    paired true x yes no = paired false x yes no + saved (if x then yes else no) := by
  cases x <;> simp [paired, difference] <;> omega

theorem strictBound (x a b : Bool) (ys ns : List Bool) (h : ys.length = ns.length) :
    let before := paired true x (a::ys) (b::ns)
    let after := paired false x (a::ys) (b::ns)
    after + 2 ≤ before ∧ before ≤ after + 3*(ys.length+1) := by
  have h1 := lower a ys
  have h2 := lower b ns
  have h3 := upper (a::ys)
  have h4 := upper (b::ns)
  simp only [List.length_cons] at h3 h4
  dsimp only
  rw [pairedDifference]
  cases x <;> simp <;> omega

-- Each level adds two copies per active child plus visits at distinct parents.
def tree (children : Nat) : List Nat → Nat
  | [] => 0
  | p :: ps => 2*children + p + tree p ps

def messages (children : Nat) : List Nat → Nat
  | [] => 0
  | p :: ps => 2*children + messages p ps

theorem accounting (m : Nat) (levels : List Nat) :
    tree m levels = messages m levels + levels.sum := by
  induction levels generalizing m with
  | nil => simp [tree, messages]
  | cons p ps ih => simp only [tree, messages, List.sum_cons, ih p]; omega

-- Each occupied block has one or two polarities. A sufficient condition,
-- independent of the particular query, for one level to be no dearer.
theorem blockBound (a b aligned spread : Nat)
    (one : b ≤ spread) (two : aligned ≤ 2*a) (packing : 2*a ≤ b) :
    aligned ≤ spread := by omega

inductive AtMost : List Nat → List Nat → Prop where
  | nil : AtMost [] []
  | cons {x y : Nat} {xs ys : List Nat} : x ≤ y → AtMost xs ys → AtMost (x::xs) (y::ys)

theorem cheaperTree (m n : Nat) (a b : List Nat) (leaves : m ≤ n)
    (levels : AtMost a b) :
    tree m a ≤ tree n b ∧ messages m a ≤ messages n b := by
  induction levels generalizing m n with
  | nil => simp [tree, messages]
  | cons h _ ih =>
    have := ih _ _ h
    simp only [tree, messages]
    omega

theorem emptyPath (d : Nat) : path false (List.replicate d false) = 0 := by
  induction d with
  | zero => rfl
  | succ d ih => simp [List.replicate_succ, path, cost, ih]

theorem oneSurvivor (n d : Nat) (x : Bool) :
    3*n + paired true x (List.replicate d false) (List.replicate d false) = 3*n + 3*d := by
  rw [pairedDifference]
  simp [paired, emptyPath, noOtherWitness]

-- Recovery: each pin has three eligibility bits. Only exclusions are written.
def exclusion (a b c : Bool) : Bool :=
  decide (2 ≤ (!a).toNat + (!b).toNat + (!c).toNat)

def reliable (truth a b c : Bool) : Prop :=
  (a = truth ∧ b = truth) ∨ (a = truth ∧ c = truth) ∨ (b = truth ∧ c = truth)

theorem recovery (truth a b c : Bool) (ok : reliable truth a b c) :
    (!(exclusion a b c)) = truth ∧ ((a && b) = true → truth = true) := by
  cases truth <;> cases a <;> cases b <;> cases c <;>
    simp [reliable, exclusion] at ok ⊢

theorem twoBad (truth : Bool) : (!(exclusion (!truth) (!truth) truth)) ≠ truth := by
  cases truth <;> decide

-- Equal observations (true,false) are possible for either true wire status.
theorem disagreement (choose : Bool → Bool → Bool) :
    ∃ truth, (true = truth ∨ false = truth) ∧ choose true false ≠ truth := by
  cases h : choose true false
  · exact ⟨true, Or.inl rfl, by decide⟩
  · exact ⟨false, Or.inr rfl, by decide⟩

-- Every prefix including the intermediate states must keep the old bit.
def held (i : Nat) (value : Bool) (initial : Nat) : List Nat → Prop
  | [] => initial.testBit i = value
  | a :: xs => initial.testBit i = value ∧ held i value (initial ^^^ a) xs

theorem protection (i initial : Nat) (pulses : List Nat) :
    held i (initial.testBit i) initial pulses ↔ ∀ a ∈ pulses, a.testBit i = false := by
  induction pulses generalizing initial with
  | nil => simp [held]
  | cons a xs ih =>
    simp only [held, true_and, List.forall_mem_cons, eq_self]
    by_cases h : a.testBit i = false
    · have same : (initial ^^^ a).testBit i = initial.testBit i := by simp [Nat.testBit_xor, h]
      rw [← same, ih]
      simp [h]
    · have first : ∀ (v : Bool) (s : Nat), held i v s xs → s.testBit i = v := by
        intro v s hv
        cases xs with
        | nil => exact hv
        | cons _ _ => exact hv.1
      constructor
      · intro hh
        have eq := first _ _ hh
        cases j : initial.testBit i <;> simp [Nat.testBit_xor, j, h] at eq
      · intro k; exact False.elim (h k.1)

end Work
