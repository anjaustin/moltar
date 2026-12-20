/- Limits of the open routing rule. Standard Lean 4, no fixed board size. -/
import Std

namespace Persistence

variable {ι : Type}
abbrev Field (ι : Type) := ι → Bool

structure Net (ι : Type) where
  west : ι → Option ι
  south : ι → Option ι

structure State (ι : Type) where
  bits : Field ι
  due : Field ι

def active (s : State ι) (u : Field ι) (i : ι) := s.due i || u i

def step (g : Net ι) (s : State ι) (u : Field ι) : State ι :=
  let a := active s u
  ⟨fun i => s.bits i ^^ a i, fun j =>
    (g.west j).any (fun i => a i && s.bits i) ||
    (g.south j).any (fun i => a i && !s.bits i)⟩

-- Part I. No frame boundaries, time periodicity or rank assumption.
def Edge (g : Net ι) (i j : ι) (east : Bool) : Prop :=
  (if east then g.west j else g.south j) = some i

inductive Path (g : Net ι) : ι → ι → Nat → Prop where
  | here (i : ι) : Path g i i 0
  | hop {i j k : ι} {e : Bool} {d : Nat} :
      Edge g i j e → Path g j k d → Path g i k (d+1)

structure Stream (g : Net ι) where
  state : Nat → State ι
  input : Nat → Field ι
  law : ∀ t, state (t+1) = step g (state t) (input t)

variable {g : Net ι}
def hit (s : Stream g) (i : ι) (t : Nat) := active (s.state t) (s.input t) i
def ready (s : Stream g) (i : ι) (e : Bool) (t : Nat) :=
  ((s.state t).bits i == e).toNat

def visits (s : Stream g) (i : ι) (t : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => visits s i t n + (hit s i (t+n)).toNat

theorem localBound (b a e other : Bool) :
    a.toNat + (b == e).toNat ≤
    2 * ((a && (b == e)) || other).toNat + ((b ^^ a) == e).toNat := by
  cases b <;> cases a <;> cases e <;> cases other <;> decide

theorem edgeTick (s : Stream g) {i j : ι} {e : Bool} (edge : Edge g i j e) (t : Nat) :
    (hit s i t).toNat + ready s i e t ≤
    2 * (hit s j (t+1)).toNat + ready s i e (t+1) := by
  let a := active (s.state t) (s.input t)
  cases e
  · have h := localBound ((s.state t).bits i) (a i) false
        ((g.west j).any (fun k => a k && (s.state t).bits k) || s.input (t+1) j)
    change g.south j = some i at edge
    simp only [hit, ready, s.law t, step, active, edge, Option.any, a] at *
    simpa [Bool.or_assoc, Bool.or_comm, Bool.or_left_comm] using h
  · have h := localBound ((s.state t).bits i) (a i) true
        ((g.south j).any (fun k => a k && !(s.state t).bits k) || s.input (t+1) j)
    change g.west j = some i at edge
    simp only [hit, ready, s.law t, step, active, edge, Option.any, a] at *
    simpa [Bool.or_assoc] using h

theorem edgeVisits (s : Stream g) {i j : ι} {e : Bool} (edge : Edge g i j e)
    (t n : Nat) :
    visits s i t n + ready s i e t ≤ 2 * visits s j (t+1) n + ready s i e (t+n) := by
  induction n with
  | zero => simp [visits]
  | succ n ih =>
    have h := edgeTick s edge (t+n)
    rw [visits, visits, show t+1+n = t+n+1 by omega, ← Nat.add_assoc t n 1]
    omega

theorem pathVisits (s : Stream g) {i k : ι} {d : Nat} (path : Path g i k d)
    (t n : Nat) :
    visits s i t n < 2^d * (visits s k (t+d) n + 1) := by
  induction path generalizing t with
  | here => simp
  | @hop i j k e d edge _ ih =>
    have a := edgeVisits s edge t n
    have b := ih (t+1)
    have last : ready s i e (t+n) ≤ 1 := by
      unfold ready
      cases (s.state (t+n)).bits i <;> cases e <;> decide
    rw [show t+1+d = t+(d+1) by omega] at b
    rw [Nat.pow_succ, Nat.mul_comm (2^d), Nat.mul_assoc]
    omega

theorem forcedVisit (s : Stream g) {i k : ι} {d : Nat} (path : Path g i k d)
    (t n : Nat) (many : 2^d ≤ visits s i t n) :
    0 < visits s k (t+d) n := by
  have h := pathVisits s path t n
  cases hz : visits s k (t+d) n with
  | zero => rw [hz] at h; simp at h; omega
  | succ => omega

-- No idle suffix at k if i receives unbounded visits after every start.
theorem noFreeze (s : Stream g) {i k : ι} {d : Nat} (path : Path g i k d)
    (busy : ∀ t m, ∃ n, m ≤ visits s i t n) :
    ¬ ∃ start, ∀ t ≥ start, hit s k t = false := by
  rintro ⟨t, quiet⟩
  have zero (n : Nat) : visits s k (t+d) n = 0 := by
    induction n with
    | zero => rfl
    | succ n ih => simp [visits, ih, quiet (t+d+n) (by omega)]
  obtain ⟨n,h⟩ := busy t (2^d)
  have pos := forcedVisit s path t n h
  rw [zero] at pos
  omega

-- The support of an endlessly repeated drive alone decides which sites
-- can stay frozen. First trace a visit backwards to a physical input.
theorem cause (s : Stream g) (rest : ∀ i, (s.state 0).due i = false)
    {i k : ι} {d : Nat} (path : Path g i k d) (t : Nat) (seen : hit s i t = true) :
    ∃ j u l, s.input u j = true ∧ Path g j k l := by
  induction t generalizing i d with
  | zero =>
    simp [hit, active, rest] at seen
    exact ⟨i,0,d,seen,path⟩
  | succ t ih =>
    unfold hit active at seen
    rcases Bool.or_eq_true_iff.mp seen with arrived | launch
    · rw [s.law t] at arrived
      simp only [step] at arrived
      rcases Bool.or_eq_true_iff.mp arrived with left | below
      · cases edge : g.west i with
        | none => simp [edge] at left
        | some j =>
          simp [edge] at left
          exact ih (Path.hop (e := true) edge path) left.1
      · cases edge : g.south i with
        | none => simp [edge] at below
        | some j =>
          simp [edge] at below
          exact ih (Path.hop (e := false) edge path) below.1
    · exact ⟨i,t+1,d,launch,path⟩

theorem recurring (s : Stream g) {i : ι}
    (often : ∀ t, ∃ u ≥ t, s.input u i = true) (t m : Nat) :
    ∃ n, m ≤ visits s i t n := by
  induction m with
  | zero => exact ⟨0,Nat.zero_le _⟩
  | succ m ih =>
    obtain ⟨n,hn⟩ := ih
    obtain ⟨u,hu,launch⟩ := often (t+n)
    have mono (k : Nat) : n ≤ k → m ≤ visits s i t k := by
      induction k with
      | zero =>
        intro le
        have : n = 0 := by omega
        rwa [this] at hn
      | succ k hk =>
        intro le
        by_cases e : n = k+1
        · rwa [e] at hn
        · exact Nat.le_trans (hk (by omega)) (Nat.le_add_right _ _)
    have h : hit s i u = true := by simp [hit, active, launch]
    refine ⟨u-t+1,?_⟩
    rw [visits, show t+(u-t) = u by omega, h]
    exact Nat.succ_le_succ (mono _ (by omega))

-- If k can fall permanently silent on one run, then *no* run from rest
-- using only that run's recurring input sites can ever touch k. Switch
-- settings, launch times, collisions and the order of the inputs may differ.
theorem frozenForAll (s other : Stream g) (k : ι)
    (quiet : ∃ start, ∀ t ≥ start, hit s k t = false)
    (rest : ∀ i, (other.state 0).due i = false)
    (support : ∀ i u, other.input u i = true → ∀ t, ∃ v ≥ t, s.input v i = true)
    (t : Nat) : hit other k t = false := by
  cases h : hit other k t with
  | false => rfl
  | true =>
    obtain ⟨i,u,d,launch,path⟩ := cause other rest (Path.here k) t h
    exact False.elim (noFreeze s path (recurring s (support i u launch)) quiet)

-- Part II. Equal launches from equal pending fields. Finite rectangles use
-- rank (x,y) = x+y. The proof needs only strict increase on every edge.
structure Ranking (g : Net ι) where
  rank : ι → Nat
  less : ∀ {i j e}, Edge g i j e → rank i < rank j

def Agree (r : Ranking g) (i : ι) (x y : Field ι) :=
  ∀ j, r.rank j < r.rank i → x j = y j

def Prefix (r : Ranking g) (i : ι) (s t : State ι) :=
  Agree r i s.bits t.bits ∧ ∀ j, r.rank j ≤ r.rank i → s.due j = t.due j

theorem sameStep {r : Ranking g} {i : ι} {s t : State ι}
    (h : Prefix r i s t) (u : Field ι) :
    Prefix r i (step g s u) (step g t u) ∧
    ((step g s u).bits i ^^ (step g t u).bits i) = (s.bits i ^^ t.bits i) := by
  have same (j : ι) (lt : r.rank j ≤ r.rank i) : active s u j = active t u j := by
    simp only [active, h.2 j lt]
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro j hj
    simp only [step, h.1 j hj, same j (Nat.le_of_lt hj)]
  · intro j hj
    have prev {k e} (he : Edge g k j e) : s.bits k = t.bits k ∧ active s u k = active t u k := by
      have lt := Nat.lt_of_lt_of_le (r.less he) hj
      exact ⟨h.1 k lt, same k (Nat.le_of_lt lt)⟩
    simp only [step]
    congr 1
    · cases hw : g.west j with
      | none => rfl
      | some k =>
        obtain ⟨b,a⟩ := prev (e := true) hw
        simp only [Option.any, b, a]
    · cases hs : g.south j with
      | none => rfl
      | some k =>
        obtain ⟨b,a⟩ := prev (e := false) hs
        simp only [Option.any, b, a]
  · simp only [step, same i (Nat.le_refl _)]
    cases s.bits i <;> cases t.bits i <;> cases active t u i <;> rfl

def Triangular (r : Ranking g) (f : Field ι → Field ι) :=
  ∀ (i : ι) (x y : Field ι), Agree r i x y → (f x i ^^ f y i) = (x i ^^ y i)

def block (g : Net ι) (pending : Field ι) (us : List (Field ι)) (x : Field ι) :=
  (us.foldl (step g) ⟨x,pending⟩).bits

theorem triangular (r : Ranking g) (pending : Field ι) (us : List (Field ι)) :
    Triangular r (block g pending us) := by
  have general (i : ι) (s t : State ι) (h : Prefix r i s t) :
      ((us.foldl (step g) s).bits i ^^ (us.foldl (step g) t).bits i) =
        (s.bits i ^^ t.bits i) := by
    induction us generalizing s t with
    | nil => rfl
    | cons u us ih =>
      obtain ⟨hs,hd⟩ := sameStep h u
      exact (ih _ _ hs).trans hd
  intro i x y h
  exact general i ⟨x,pending⟩ ⟨y,pending⟩ ⟨h, fun _ _ => rfl⟩

def power {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | n+1, x => f (power f n x)

theorem powerAdd {α : Type} (f : α → α) (m n : Nat) (x : α) :
    power f (m+n) x = power f n (power f m x) := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg f ih

variable {r : Ranking g} {f : Field ι → Field ι}

theorem powerTriangular (hf : Triangular r f) (n : Nat) :
    Triangular r (power f n) := by
  induction n with
  | zero => exact fun _ _ _ _ => rfl
  | succ n ih =>
    intro i x y h
    have ha : Agree r i (power f n x) (power f n y) := by
      intro j hj
      have hp := ih j x y (fun k hk => h k (Nat.lt_trans hk hj))
      rw [h j hj] at hp
      simpa using hp
    exact (hf i _ _ ha).trans (ih i x y h)

theorem rankReturn (hf : Triangular r f) (n : Nat) (x : Field ι) :
    ∀ i, r.rank i < n → power f (2^n) x i = x i := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    intro i hi
    have h := powerTriangular hf (2^n) i (power f (2^n) x) x
      (fun j hj => ih j (by omega))
    rw [Nat.pow_succ, Nat.mul_two, powerAdd]
    rw [Bool.xor_comm (power f (2^n) x i) (x i)] at h
    simpa using h

theorem period (hf : Triangular r f) (height : Nat) (bound : ∀ i, r.rank i < height)
    (x : Field ι) : power f (2^height) x = x :=
  funext (fun i => rankReturn hf height x i (bound i))

theorem noReset (hf : Triangular r f) (height : Nat) (bound : ∀ i, r.rank i < height)
    {x y : Field ι} (same : f x = f y) : x = y := by
  have pos : 0 < 2^height := Nat.two_pow_pos _
  have eq : power f (2^height) x = power f (2^height) y := by
    rw [show 2^height = 1+(2^height-1) by omega, powerAdd, powerAdd]
    exact congrArg (power f (2^height-1)) same
  rwa [period hf height bound x, period hf height bound y] at eq

-- Any fixed decoder, even one with many physical representatives per output.
-- Iterated physical blocks require that pending is restored at each boundary.
theorem noPermanentFix (hf : Triangular r f) (height : Nat) (bound : ∀ i, r.rank i < height)
    (read : Field ι → Bool) (x : Field ι) (target : Bool)
    (eventual : ∃ k, ∀ n, k ≤ n → read (power f n x) = target) : read x = target := by
  have back (n : Nat) : power f (n * 2^height) x = x := by
    induction n with
    | zero => simp [power]
    | succ n ih => rw [Nat.succ_mul, powerAdd, ih, period hf height bound]
  obtain ⟨k,hk⟩ := eventual
  have ans := hk (k * 2^height) (Nat.le_mul_of_pos_right _ (Nat.two_pow_pos _))
  rwa [back] at ans

-- Part III. Even if there is no drain, a periodic drive eventually has
-- periodic responses. Here s.state 0 may have arbitrary pending traffic.
def Repeats (f : Nat → Bool) (start p : Nat) :=
  ∀ t ≥ start, f (t+p) = f t

theorem twice {f : Nat → Bool} {n p : Nat} (h : Repeats f n p) :
    Repeats f n (p+p) := by
  intro t ht
  rw [← Nat.add_assoc, h (t+p) (by omega), h t ht]

theorem alternating (s : Stream g) (i : ι) {n p : Nat}
    (ha : Repeats (hit s i) n p) :
    Repeats (fun t => (s.state t).bits i) n (p+p) := by
  intro t ht
  -- Comparing two copies offset by p: their XOR is constant.
  have fixed (k : Nat) :
      ((s.state (t+k+p)).bits i ^^ (s.state (t+k)).bits i) =
      ((s.state (t+p)).bits i ^^ (s.state t).bits i) := by
    induction k with
    | zero => rfl
    | succ k ih =>
      rw [← Nat.add_assoc, show t+k+1+p = t+k+p+1 by omega,
        s.law (t+k+p), s.law (t+k)]
      change ((_ ^^ hit s i (t+k+p)) ^^ (_ ^^ hit s i (t+k))) = _
      rw [ha (t+k) (by omega), ← ih]
      cases (s.state (t+k+p)).bits i <;> cases (s.state (t+k)).bits i <;>
        cases hit s i (t+k) <;> rfl
  have h := fixed p
  rw [Bool.xor_comm ((s.state (t+p)).bits i) ((s.state t).bits i)] at h
  rw [← Nat.add_assoc]
  simpa using h

theorem periodicRanks (r : Ranking g) (s : Stream g) (p : Nat)
    (drive : ∀ t, s.input (t+p) = s.input t) (n : Nat) :
    ∀ i, r.rank i < n →
      Repeats (fun t => (s.state t).bits i) n (2^n*p) ∧
      Repeats (fun t => (s.state t).due i) n (2^n*p) := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    intro i hi
    let d := 2^n*p
    have input (t : Nat) : s.input (t+d) = s.input t := by
      have aux (k : Nat) : s.input (t+k*p) = s.input t := by
        induction k with
        | zero => simp
        | succ k hk => rw [Nat.succ_mul, ← Nat.add_assoc, drive, hk]
      exact aux (2^n)
    have received : Repeats (fun t => (s.state t).due i) (n+1) d := by
      rintro (_ | t) ht
      · omega
      have prev {j e} (he : Edge g j i e) :
          (s.state (t+d)).bits j = (s.state t).bits j ∧ hit s j (t+d) = hit s j t := by
        obtain ⟨b,a⟩ := ih j (by have := r.less he; omega)
        refine ⟨b t (by omega), ?_⟩
        have h : (s.state (t+d)).due j = (s.state t).due j := a t (by omega)
        simp only [hit, active, input, h]
      change (s.state (t+1+d)).due i = (s.state (t+1)).due i
      rw [show t+1+d = t+d+1 by omega, s.law (t+d), s.law t]
      simp only [step]
      congr 1
      · cases hw : g.west i with
        | none => rfl
        | some j =>
          obtain ⟨b,a⟩ := prev (e := true) hw
          unfold hit at a
          simp only [Option.any, b, a]
      · cases hs : g.south i with
        | none => rfl
        | some j =>
          obtain ⟨b,a⟩ := prev (e := false) hs
          unfold hit at a
          simp only [Option.any, b, a]
    have ha : Repeats (hit s i) (n+1) d := by
      intro t ht
      simp only [hit, active, input, received t ht]
    rw [Nat.pow_succ, Nat.mul_two, Nat.add_mul]
    exact ⟨alternating s i ha, twice received⟩

theorem continuousPeriod (r : Ranking g) (s : Stream g) (p height : Nat)
    (drive : ∀ t, s.input (t+p) = s.input t) (bound : ∀ i, r.rank i < height)
    (t : Nat) (ht : height ≤ t) :
    s.state (t + 2^height*p) = s.state t := by
  have h (i : ι) := periodicRanks r s p drive height i (bound i)
  have b := funext fun i => (h i).1 t ht
  have a := funext fun i => (h i).2 t ht
  have same := congr (congrArg (@State.mk ι) b) a
  exact same

-- Concrete open rectangles, positive extents whenever a site is present.
abbrev Site (w h : Nat) := Fin w × Fin h

def rectangle (w h : Nat) : Net (Site w h) where
  west := fun (x,y) => if 0 < x.val then some (⟨x.val-1, by omega⟩, y) else none
  south := fun (x,y) => if 0 < y.val then some (x, ⟨y.val-1, by omega⟩) else none

def diagonal (w h : Nat) : Ranking (rectangle w h) where
  rank := fun i => i.1.val + i.2.val
  less := by
    rintro i ⟨x,y⟩ e he
    cases e <;> simp [Edge, rectangle] at he <;>
      obtain ⟨_,rfl⟩ := he <;> simp <;> omega

theorem rectanglePeriod {w h : Nat} (p : Field (Site w h)) (us : List (Field (Site w h)))
    (x : Field (Site w h)) :
    power (block (rectangle w h) p us) (2^(w+h-1)) x = x := by
  apply period (triangular (diagonal w h) p us)
  rintro ⟨i,j⟩
  simp only [diagonal]
  omega

#print axioms localBound
#print axioms edgeTick
#print axioms edgeVisits
#print axioms pathVisits
#print axioms forcedVisit
#print axioms noFreeze
#print axioms cause
#print axioms recurring
#print axioms frozenForAll
#print axioms sameStep
#print axioms triangular
#print axioms powerAdd
#print axioms powerTriangular
#print axioms rankReturn
#print axioms period
#print axioms noReset
#print axioms noPermanentFix
#print axioms twice
#print axioms alternating
#print axioms periodicRanks
#print axioms continuousPeriod
#print axioms rectanglePeriod

end Persistence
