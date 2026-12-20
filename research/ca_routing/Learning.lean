/- Lean 4.23.0, Std only. A bank may be any finite list of binary functions
   on an arbitrary input type. False mode learns a disjunction of bank entries;
   true mode learns a single bank member by testing both label polarities.
   The emitted prediction is the OR of currently surviving responses. -/
import Std

namespace Learning

variable {X : Type}
abbrev Bank (X : Type) := List (X → Bool)
def vote (v : Bank X) (x : X) := v.any (fun h => h x)

def keep (strict y z : Bool) : Bool :=
  if y then !strict || z else !z

def step (s : Bool) (v : Bank X) (x : X) (y : Bool) :=
  v.filter (fun h => keep s y (h x))

def fit (s : Bool) (v : Bank X) : List (X × Bool) → Bank X
  | [] => v
  | (x,y) :: rest => fit s (step s v x y) rest

def labels (goal : Bank X) (xs : List X) :=
  xs.map (fun x => (x, vote goal x))

def safe (s : Bool) (goal : Bank X) : Prop :=
  ∀ x h, h ∈ goal → keep s (vote goal x) (h x) = true

theorem disjunction (g : Bank X) : safe false g := by
  intro x h mem
  by_cases hx : h x = true
  · have yes : vote g x = true := List.any_eq_true.mpr ⟨h,mem,hx⟩
    simp [keep,yes]
  · simp [keep,Bool.not_eq_true _ ▸ hx]

theorem single (h : X → Bool) : safe true [h] := by
  intro x k mem
  obtain rfl := List.mem_singleton.mp mem
  cases e : k x <;> simp [vote,keep,e]

theorem criterion (s : Bool) (v : Bank X) (xs : List (X × Bool)) (h : X → Bool) :
    h ∈ fit s v xs ↔ h ∈ v ∧ ∀ p ∈ xs, keep s p.2 (h p.1) = true := by
  induction xs generalizing v with
  | nil => simp [fit]
  | cons p ps ih =>
    obtain ⟨x,y⟩ := p
    simp [fit,ih,step,and_assoc]

theorem version (v : Bank X) (xs : List (X × Bool)) (h : X → Bool) :
    h ∈ fit true v xs ↔ h ∈ v ∧ ∀ p ∈ xs, h p.1 = p.2 := by
  have eq (y z : Bool) : keep true y z = true ↔ z = y := by
    cases y <;> cases z <;> decide
  simp only [criterion,eq]

theorem shrink (s : Bool) (v : Bank X) (xs : List (X × Bool)) :
    (fit s v xs).Sublist v := by
  induction xs generalizing v with
  | nil => exact List.Sublist.refl _
  | cons p ps ih =>
    obtain ⟨x,y⟩ := p
    exact (ih (step s v x y)).trans List.filter_sublist

theorem survives {g v : Bank X} {s : Bool} (ok : safe s g) (inside : g.Sublist v) (x : X) :
    g.Sublist (step s v x (vote g x)) := by
  have h := inside.filter (fun h => keep s (vote g x) (h x))
  rw [List.filter_eq_self.mpr (ok x)] at h
  exact h

theorem retains {g v : Bank X} {s : Bool} (ok : safe s g) (inside : g.Sublist v) (xs : List X) :
    g.Sublist (fit s v (labels g xs)) := by
  induction xs generalizing v with
  | nil => exact inside
  | cons x xs ih => exact ih (survives ok inside x)

theorem positive {g v : Bank X} (inside : g.Sublist v) (x : X) (yes : vote g x = true) :
    vote v x = true := by
  obtain ⟨h,mem,hx⟩ := List.any_eq_true.mp yes
  exact List.any_eq_true.mpr ⟨h,inside.subset mem,hx⟩

theorem consistent {g v : Bank X} {s : Bool} (ok : safe s g) (inside : g.Sublist v)
    (xs : List X) (x : X) (mem : x ∈ xs) :
    vote (fit s v (labels g xs)) x = vote g x := by
  cases e : vote g x with
  | true => exact positive (retains ok inside xs) x e
  | false =>
    apply List.any_eq_false.mpr
    intro h surv hx
    have seen : (x, vote g x) ∈ labels g xs := List.mem_map.mpr ⟨x,mem,rfl⟩
    have bad := ((criterion _ _ _ _).mp surv).2 _ seen
    simp [keep,e,hx] at bad

def errors (s : Bool) (g v : Bank X) : List X → Nat
  | [] => 0
  | x :: xs => (vote v x ^^ vote g x).toNat + errors s g (step s v x (vote g x)) xs

theorem charge {g v : Bank X} (s : Bool) (inside : g.Sublist v) (x : X) :
    (vote v x ^^ vote g x).toNat + (step s v x (vote g x)).length ≤ v.length := by
  have le : (step s v x (vote g x)).length ≤ v.length := List.length_filter_le _ _
  cases ey : vote g x with
  | true =>
    rw [ey] at le
    simpa [positive inside x ey] using le
  | false =>
    rw [ey] at le
    cases ep : vote v x with
    | false => simpa using le
    | true =>
      obtain ⟨h,mem,hx⟩ := List.any_eq_true.mp ep
      have strict : (step s v x false).length < v.length :=
        List.length_filter_lt_length_iff_exists.mpr ⟨h,mem,by simp [keep,hx]⟩
      change 1 + _ ≤ _
      omega

-- Holds for arbitrary order, repetitions, and adaptively chosen examples.
theorem mistakeBound {g v : Bank X} {s : Bool} (ok : safe s g) (inside : g.Sublist v)
    (xs : List X) : errors s g v xs + g.length ≤ v.length := by
  induction xs generalizing v with
  | nil => simpa [errors] using inside.length_le
  | cons x xs ih =>
    have prev := ih (survives ok inside x)
    have now := charge s inside x
    rw [errors]
    omega

theorem finiteClass {v : Bank X} {h : X → Bool} (mem : h ∈ v) (xs : List X) :
    errors true [h] v xs + 1 ≤ v.length :=
  mistakeBound (single h) (List.singleton_sublist.mpr mem) xs

-- A forced answer may exist even when multiple candidates survive.
theorem forced {v : Bank X} {xs : List (X × Bool)} {h : X → Bool}
    (surv : h ∈ fit true v xs) (x : X)
    (unanimous : ∀ k ∈ fit true v xs, k x = h x) :
    vote (fit true v xs) x = h x := by
  cases e : h x with
  | true => exact List.any_eq_true.mpr ⟨h,surv,e⟩
  | false =>
    apply List.any_eq_false.mpr
    intro k mem
    simp [unanimous k mem,e]

theorem ambiguity {v : Bank X} {xs : List (X × Bool)} {h k : X → Bool}
    (a : h ∈ fit true v xs) (b : k ∈ fit true v xs) (x : X) (different : h x ≠ k x)
    (algorithm : List (X × Bool) → X → Bool) :
    (∀ p ∈ xs, h p.1 = p.2 ∧ k p.1 = p.2) ∧
    (algorithm xs x ≠ h x ∨ algorithm xs x ≠ k x) := by
  refine ⟨fun p m => ⟨((version _ _ _).mp a).2 p m, ((version _ _ _).mp b).2 p m⟩, ?_⟩
  by_cases e : algorithm xs x = h x
  · exact Or.inr (e.symm ▸ different)
  · exact Or.inl e

-- If the label function is unconstrained, every unobserved point admits
-- two completions. The algorithm may have kept the whole transcript.
theorem unrestricted [DecidableEq X] (f : X → Bool) (xs : List X)
    (x : X) (missing : x ∉ xs) (algorithm : List (X × Bool) → X → Bool) :
    ∃ k : X → Bool, (∀ z ∈ xs, k z = f z) ∧
      algorithm (xs.map fun z => (z,f z)) x ≠ k x := by
  let p := algorithm (xs.map fun z => (z,f z)) x
  refine ⟨fun z => if z = x then !p else f z, ?_, ?_⟩
  · intro z hz
    exact if_neg (fun eq : z = x => missing (eq ▸ hz))
  · change p ≠ if x = x then !p else f x
    simp

/- A finite-sample risk bound, stated entirely in integer counts.
   A list D is a population with multiplicities; draws D m enumerates the
   D.length ^ m equally weighted samples drawn independently with replacement.
   There is no assumption that a particular training set identifies a target. -/

def draws (d : List X) : Nat → List (List X)
  | 0 => [[]]
  | m+1 => d.flatMap fun x => (draws d m).map (x :: ·)

theorem productCount (d : List X) (samples : List (List X)) (good : X → Bool) :
    (d.flatMap fun x => samples.map (x :: ·)).countP (fun xs => xs.all good) =
      d.countP good * samples.countP (fun xs => xs.all good) := by
  induction d with
  | nil => simp
  | cons x d ih =>
    rw [List.flatMap_cons, List.countP_append, ih, List.countP_map, List.countP_cons]
    cases h : good x <;> simp [Function.comp_def,h,Nat.add_mul,Nat.add_comm]

theorem goodDraws (d : List X) (m : Nat) (good : X → Bool) :
    (draws d m).countP (fun xs => xs.all good) = (d.countP good)^m := by
  induction m with
  | zero => simp [draws]
  | succ m ih => rw [draws, productCount, ih, Nat.pow_succ, Nat.mul_comm]

theorem sampleCount (d : List X) (m : Nat) : (draws d m).length = d.length^m := by
  have eq (xs : List X) : xs.all (fun _ => true) = true := List.all_eq_true.mpr (by simp)
  simpa [eq] using goodDraws d m (fun _ => true)

def subsets (v : List X) : List (List X) :=
  match v with
  | [] => [[]]
  | h :: t => subsets t ++ (subsets t).map (h :: ·)

theorem subsetCount (v : List X) : (subsets v).length = 2^v.length := by
  induction v with
  | nil => simp [subsets]
  | cons h t ih => simp [subsets,ih,Nat.pow_succ,Nat.mul_two]

theorem covered {u v : List X} (inside : u.Sublist v) : u ∈ subsets v := by
  induction inside with
  | slnil => simp [subsets]
  | cons _ _ ih => exact List.mem_append_left _ ih
  | cons₂ a _ ih => exact List.mem_append_right _ (List.mem_map.mpr ⟨_,ih,rfl⟩)

theorem splitCount (d : List X) (p : X → Bool) :
    d.countP p + d.countP (fun x => !p x) = d.length := by
  induction d with
  | nil => rfl
  | cons x d ih =>
    simp only [List.countP_cons,List.length_cons]
    cases h : p x <;> simp <;> omega

theorem countOr (d : List X) (p q : X → Bool) :
    d.countP (fun x => p x || q x) ≤ d.countP p + d.countP q := by
  induction d with
  | nil => simp
  | cons x d ih =>
    simp only [List.countP_cons]
    cases hp : p x <;> cases hq : q x <;> simp <;> omega

theorem unionCount {A : Type} (d : List X) (v : List A) (p : A → X → Bool) (bound : Nat)
    (each : ∀ a, d.countP (p a) ≤ bound) :
    d.countP (fun x => v.any (fun a => p a x)) ≤ v.length * bound := by
  induction v with
  | nil => simp
  | cons a v ih =>
    have h := countOr d (p a) (fun x => v.any (fun b => p b x))
    simp only [List.any_cons,List.length_cons,Nat.add_mul,Nat.one_mul]
    have ha := each a
    omega

theorem countImplies (d : List X) (p q : X → Bool) (imp : ∀ x, p x = true → q x = true) :
    d.countP p ≤ d.countP q := by
  induction d with
  | nil => simp
  | cons x d ih =>
    simp only [List.countP_cons]
    by_cases h : p x = true
    · simp [h, imp x h, ih]
    · rw [if_neg h]; omega

def right (g v : Bank X) (x : X) := vote v x == vote g x
def wrong (d : List X) (g v : Bank X) := d.countP (fun x => !right g v x)

-- At most 2^|v| * (N-k)^m ordered samples give an output with ≥ k errors
-- on a population of size N, for every lawful goal and any m, k.
theorem generalization {s : Bool} {g v : Bank X} (ok : safe s g) (inside : g.Sublist v)
    (d : List X) (m k : Nat) :
    (draws d m).countP (fun xs => decide (k ≤ wrong d g (fit s v (labels g xs)))) ≤
      2^v.length * (d.length-k)^m := by
  let bad := fun (u : Bank X) (xs : List X) => decide (k ≤ wrong d g u) && xs.all (right g u)
  have each : ∀ u, (draws d m).countP (bad u) ≤ (d.length-k)^m := by
    intro u
    by_cases h : k ≤ wrong d g u
    · have eq : bad u = fun xs => xs.all (right g u) := by funext xs; simp [bad,h]
      rw [eq,goodDraws]
      have c := splitCount d (right g u)
      unfold wrong at h
      exact Nat.pow_le_pow_left (by omega) _
    · simp [bad,h]
  have bound := unionCount (draws d m) (subsets v) bad _ each
  rw [subsetCount] at bound
  apply Nat.le_trans _ bound
  apply countImplies
  intro xs high
  refine List.any_eq_true.mpr ⟨fit s v (labels g xs),covered (shrink _ _ _),?_⟩
  unfold bad
  rw [Bool.and_eq_true]
  refine ⟨high, List.all_eq_true.mpr ?_⟩
  intro x mem
  exact beq_iff_eq.mpr (consistent ok inside xs x mem)

/- Symmetry of parity families. The bank is a multiset; changing one
   candidate into another by pointwise XOR must permute the whole bank.
   This includes every affine family with equal multiplicities. -/
def translate (a b h : X → Bool) (x : X) := h x ^^ (a x ^^ b x)

def symmetric (v : Bank X) : Prop :=
  ∀ a ∈ v, ∀ b ∈ v, (v.map (translate a b)).Perm v

theorem remainsSymmetric {v : Bank X} (sym : symmetric v) (x : X) (y : Bool) :
    symmetric (step true v x y) := by
  intro a ha b hb
  obtain ⟨ma,ea⟩ := List.mem_filter.mp ha
  obtain ⟨mb,eb⟩ := List.mem_filter.mp hb
  have eq : a x = b x := by
    cases y <;> cases u : a x <;> cases w : b x <;> simp_all [keep]
  let p := fun h : X → Bool => keep true y (h x)
  have same : p ∘ translate a b = p := by
    funext h
    simp [p,translate,eq]
  have perm := (sym a ma b mb).filter p
  rw [List.filter_map,same] at perm
  exact perm

theorem afterLabels {v : Bank X} (sym : symmetric v) (xs : List (X × Bool)) :
    symmetric (fit true v xs) := by
  induction xs generalizing v with
  | nil => exact sym
  | cons p xs ih => exact ih (remainsSymmetric sym p.1 p.2)

theorem balanced {v : Bank X} {a b : X → Bool} (sym : symmetric v) (ha : a ∈ v) (hb : b ∈ v)
    (x : X) (different : a x ≠ b x) :
    v.countP (fun h => h x) = v.countP (fun h => !h x) := by
  have perm := (sym a ha b hb).countP_eq (fun h => h x)
  rw [List.countP_map] at perm
  apply Eq.trans perm.symm
  apply List.countP_congr
  intro h _
  cases u : a x <;> cases w : b x <;> simp_all [Function.comp_def,translate]

-- Score any answer against all surviving targets, with equal weight.
def misses (v : Bank X) (x : X) (answer : Bool) := v.countP (fun h => h x ^^ answer)

theorem optimal {v : Bank X} (sym : symmetric v) (x : X) (answer : Bool) :
    misses v x (vote v x) ≤ misses v x answer := by
  cases e : vote v x with
  | false =>
    have no := List.any_eq_false.mp e
    have z : misses v x false = 0 := by simpa [misses,List.countP_eq_zero] using no
    rw [z]; omega
  | true =>
    obtain ⟨a,ha,yes⟩ := List.any_eq_true.mp e
    by_cases existsNo : ∃ b ∈ v, b x = false
    · obtain ⟨b,hb,no⟩ := existsNo
      have eq := balanced sym ha hb x (by simp [yes,no])
      cases answer <;> simp [misses,eq]
    · have z : misses v x true = 0 := by
        apply List.countP_eq_zero.mpr
        intro b hb
        have h : b x ≠ false := fun e => existsNo ⟨b,hb,e⟩
        simp [h]
      rw [z]; omega

-- Every mistake in a symmetric bank halves the number of survivors.
theorem halves {v : Bank X} {h : X → Bool} (sym : symmetric v) (mem : h ∈ v) (x : X)
    (err : vote v x ≠ h x) :
    2 * (step true v x (h x)).length = v.length := by
  cases y : h x with
  | true =>
    have yes : vote v x = true := List.any_eq_true.mpr ⟨h,mem,y⟩
    exact False.elim (err (yes.trans y.symm))
  | false =>
    have yes : vote v x = true := by cases e : vote v x <;> simp_all
    obtain ⟨g,hg,gx⟩ := List.any_eq_true.mp yes
    have eq := balanced sym hg mem x (by simp [gx,y])
    have count := splitCount v (fun f => f x)
    change 2 * (v.filter (fun f => !f x)).length = _
    rw [← List.countP_eq_length_filter]
    omega

theorem logBound {v : Bank X} {h : X → Bool} (sym : symmetric v) (mem : h ∈ v) (xs : List X) :
    2 ^ errors true [h] v xs ≤ v.length := by
  induction xs generalizing v with
  | nil => exact List.length_pos_of_mem mem
  | cons x xs ih =>
    have e : vote [h] x = h x := by simp [vote]
    have still : h ∈ step true v x (h x) := by
      apply List.mem_filter.mpr
      exact ⟨mem,by cases h x <;> simp [keep]⟩
    have next := ih (remainsSymmetric sym x (h x)) still
    rw [errors,e,Nat.pow_add]
    by_cases right : vote v x = h x
    · simp only [right,Bool.xor_self,Bool.toNat_false,Nat.pow_zero,Nat.one_mul]
      exact Nat.le_trans next (List.length_filter_le _ _)
    · have one : (vote v x ^^ h x).toNat = 1 := by
        cases a : vote v x <;> cases b : h x <;> simp_all
      rw [one,Nat.pow_one]
      exact Nat.le_trans (Nat.mul_le_mul_left 2 next) (Nat.le_of_eq (halves sym mem x right))

def add (d h : X → Bool) (x : X) := h x ^^ d x
def double (v : Bank X) (d : X → Bool) := v ++ v.map (add d)

theorem affineStep {v : Bank X} (sym : symmetric v) (d : X → Bool) :
    symmetric (double v d) := by
  have flip : ((double v d).map (add d)).Perm (double v d) := by
    have cancel : add d ∘ add d = id := by
      funext h x
      change (h x ^^ d x ^^ d x) = h x
      cases h x <;> cases d x <;> rfl
    simp only [double,List.map_append,List.map_map,cancel,List.map_id_fun]
    exact List.perm_append_comm
  have extend (a b : X → Bool) (ma : a ∈ v) (mb : b ∈ v) :
      ((double v d).map (translate a b)).Perm (double v d) := by
    have commute : translate a b ∘ add d = add d ∘ translate a b := by
      funext h x
      simp only [Function.comp_apply,add,translate]
      cases h x <;> cases a x <;> cases b x <;> cases d x <;> rfl
    unfold double
    rw [List.map_append,List.map_map,commute,← List.map_map]
    have p := sym a ma b mb
    exact p.append (p.map (add d))
  have cross (a b : X → Bool) (ma : a ∈ v) (mb : b ∈ v) :
      ((double v d).map (translate a (add d b))).Perm (double v d) := by
    have eq : translate a (add d b) = add d ∘ translate a b := by
      funext h x
      simp only [Function.comp_apply,add,translate]
      cases h x <;> cases a x <;> cases b x <;> cases d x <;> rfl
    rw [eq,← List.map_map]
    exact ((extend a b ma mb).map (add d)).trans flip
  intro a ha b hb
  simp only [double,List.mem_append,List.mem_map] at ha hb
  rcases ha with ma | ⟨i,mi,rfl⟩ <;> rcases hb with mb | ⟨j,mj,rfl⟩
  · exact extend a b ma mb
  · exact cross a j ma mj
  · have eq : translate (add d i) b = translate b (add d i) := by
      funext h x
      simp only [translate,Bool.xor_comm (add d i x) (b x)]
    rw [eq]
    exact cross b i mb mi
  · have eq : translate (add d i) (add d j) = translate i j := by
      funext h x
      simp only [translate,add]
      cases i x <;> cases j x <;> cases d x <;> rfl
    rw [eq]
    exact extend i j mi mj

theorem singletonSymmetric (h : X → Bool) : symmetric [h] := by
  intro a ha b hb
  have e : a = h := List.mem_singleton.mp ha
  have f : b = h := List.mem_singleton.mp hb
  have fix : translate h h h = h := by funext x; simp [translate]
  simp [e,f,fix]

-- The tested bank, in lane order: masks 9,12,3,6.
abbrev Word := Bool × Bool × Bool × Bool
def h9 (x : Word) := x.1 ^^ x.2.2.2
def h12 (x : Word) := x.2.2.1 ^^ x.2.2.2
def h3 (x : Word) := x.1 ^^ x.2.1
def h6 (x : Word) := x.2.1 ^^ x.2.2.1
def bank : Bank Word := [h9,h12,h3,h6]

theorem physicalBank : symmetric bank := by
  let d := fun x : Word => x.1 ^^ x.2.2.1
  let e := fun x : Word => x.2.1 ^^ x.2.2.2
  have eq : double (double [h9] d) e = bank := by
    change [h9,add d h9,add e h9,add e (add d h9)] = [h9,h12,h3,h6]
    congr 1
    simp only [List.cons.injEq,and_true]
    refine ⟨?_,?_,?_⟩ <;> funext ⟨a,b,c,f⟩ <;>
      cases a <;> cases b <;> cases c <;> cases f <;> rfl
  rw [← eq]
  exact affineStep (affineStep (singletonSymmetric _) _) _

theorem twoMistakes {h : Word → Bool} (mem : h ∈ bank) (xs : List Word) :
    errors true [h] bank xs ≤ 2 := by
  have bound := logBound physicalBank mem xs
  apply Nat.le_of_not_gt
  intro larger
  have low := Nat.pow_le_pow_right (n:=2) (by decide) (show 3 ≤ errors true [h] bank xs by omega)
  have sz : bank.length = 4 := rfl
  omega

theorem sharp : errors true [h9] bank [(false,true,false,false),(false,false,true,false)] = 2 := by
  decide +kernel

end Learning
