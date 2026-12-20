/- Application contracts. Lean 4.23.0, Std only.
   A column is read bottom-up, one optional west arrival per site.
   Labels have a common offset so all of them are natural numbers.
   The geometry relating these edge lists to ticks is in ca_applications_reflect.md. -/
import Std

namespace Applications

structure Column where
  up : Option Nat
  east : List Nat

-- Incorporate the next occupied row. An empty row simply forwards `up`.
def receive (a : Nat) : Column → Column
  | ⟨none, ys⟩ => ⟨some a, ys⟩
  | ⟨some b, ys⟩ =>
    ⟨some (min a b), if a = b then ys else max a b :: ys⟩

def column : List Nat → Column
  | [] => ⟨none, []⟩
  | a :: xs => receive a (column xs)

-- Lists are stored top first: the recursive call handles the lower rows.
def Good (xs : List Nat) : Column → Prop
  | ⟨none, ys⟩ => xs = [] ∧ ys = []
  | ⟨some b, ys⟩ =>
    b ∈ xs ∧ (∀ v ∈ xs, b ≤ v) ∧ ys.length < xs.length ∧
    (∀ v, v ∈ ys ↔ v ∈ xs ∧ b < v)

theorem extend (a : Nat) (xs : List Nat) (c : Column) (h : Good xs c) :
    Good (a :: xs) (receive a c) := by
  obtain ⟨_ | b, ys⟩ := c
  · simp [Good] at h
    simp [receive, Good, h.1, h.2]
  · simp only [Good] at h
    obtain ⟨hb, least, shorter, members⟩ := h
    simp only [receive, Good, List.mem_cons, List.length_cons]
    rcases Nat.lt_trichotomy a b with lt | eq | gt
    · simp only [Nat.min_eq_left (Nat.le_of_lt lt), Nat.max_eq_right (Nat.le_of_lt lt),
        if_neg (Nat.ne_of_lt lt), List.mem_cons, List.length_cons]
      refine ⟨.inl trivial, ?_, by omega, ?_⟩
      · rintro v (rfl | hv)
        · exact Nat.le_refl _
        · exact Nat.le_trans (Nat.le_of_lt lt) (least v hv)
      · intro v
        rw [members v]
        by_cases hv : v ∈ xs
        · have := least v hv
          grind
        · grind
    · subst a
      simp only [Nat.min_self, if_true]
      refine ⟨.inl trivial, ?_, by omega, ?_⟩
      · rintro v (rfl | hv)
        · exact Nat.le_refl _
        · exact least v hv
      · intro v
        rw [members v]
        grind
    · simp only [Nat.min_eq_right (Nat.le_of_lt gt), Nat.max_eq_left (Nat.le_of_lt gt),
        if_neg (Nat.ne_of_gt gt), List.mem_cons, List.length_cons]
      refine ⟨.inr hb, ?_, by omega, ?_⟩
      · rintro v (rfl | hv)
        · exact Nat.le_of_lt gt
        · exact least v hv
      · intro v
        rw [members v]
        grind

theorem columnSpec (xs : List Nat) : Good xs (column xs) := by
  induction xs with
  | nil => simp [column, Good]
  | cons a xs ih => exact extend a xs _ ih

def outputs : Nat → List Nat → List Nat
  | 0, _ => []
  | w+1, xs =>
    match column xs with
    | ⟨none, _⟩ => []
    | ⟨some m, ys⟩ => m :: outputs w ys

theorem rankSpec (w : Nat) (xs : List Nat) :
    (outputs w xs).Pairwise (· < ·) ∧
    (∀ v ∈ outputs w xs, v ∈ xs) ∧
    (∀ v ∈ xs, v ∉ outputs w xs →
      (outputs w xs).length = w ∧ ∀ u ∈ outputs w xs, u < v) := by
  induction w generalizing xs with
  | zero => simp [outputs]
  | succ w ih =>
    have h := columnSpec xs
    unfold outputs
    cases hc : column xs with
    | mk up ys =>
      rw [hc] at h
      cases up with
      | none =>
        simp [Good] at h
        simp [h.1]
      | some m =>
        simp only [Good] at h
        obtain ⟨hm, least, _, members⟩ := h
        obtain ⟨sorted, sub, missing⟩ := ih ys
        simp only [List.pairwise_cons, List.mem_cons, List.length_cons]
        refine ⟨⟨fun u hu => ((members u).mp (sub u hu)).2, sorted⟩, ?_, ?_⟩
        · rintro v (rfl | hv)
          · exact hm
          · exact ((members v).mp (sub v hv)).1
        · intro v hv hn
          have ne : v ≠ m := fun eq => hn (.inl eq)
          have lt : m < v := by have := least v hv; omega
          have miss := missing v ((members v).mpr ⟨hv, lt⟩) (fun hv' => hn (.inr hv'))
          refine ⟨by rw [miss.1], ?_⟩
          rintro u (rfl | hu)
          · exact lt
          · exact miss.2 u hu

theorem fullWidth (w : Nat) (xs : List Nat) (size : xs.length ≤ w) (v : Nat) :
    v ∈ outputs w xs ↔ v ∈ xs := by
  induction w generalizing xs with
  | zero => simp at size; simp [size, outputs]
  | succ w ih =>
    have h := columnSpec xs
    unfold outputs
    cases hc : column xs with
    | mk up ys =>
      rw [hc] at h
      cases up with
      | none =>
        simp [Good] at h
        simp [h.1]
      | some m =>
        simp only [Good] at h
        obtain ⟨hm, least, shorter, members⟩ := h
        simp only [List.mem_cons, ih ys (by omega), members]
        constructor
        · rintro (rfl | hv)
          · exact hm
          · exact hv.1
        · intro hv
          have := least v hv
          exact (Nat.eq_or_lt_of_le this).elim (fun eq => .inl eq.symm) (fun lt => .inr ⟨hv,lt⟩)

theorem taggedOrder (n a b i j : Nat) (hi : i < n) (hj : j < n) :
    n*a+i < n*b+j ↔ a < b ∨ (a = b ∧ i < j) := by
  have step : ∀ p q : Nat, p < q → n*p + n ≤ n*q := by
    intro p q lt
    rw [← Nat.mul_succ]
    exact Nat.mul_le_mul_left n lt
  rcases Nat.lt_trichotomy a b with lt | eq | gt
  · have := step a b lt
    omega
  · subst b; omega
  · have := step b a gt
    omega

-- The image transform: the low bit of the stored sum is the change bit.
theorem boundary (a s : Bool) :
    ((a.toNat + s.toNat) % 2 == 1) = (a ^^ s) := by
  cases a <;> cases s <;> decide

def changes (prev : Bool) : List Bool → List Bool
  | [] => []
  | a :: xs => (a ^^ prev) :: changes a xs

def recover (prev : Bool) : List Bool → List Bool
  | [] => []
  | d :: xs => (d ^^ prev) :: recover (d ^^ prev) xs

theorem reconstruct (xs : List Bool) (prev : Bool) :
    recover prev (changes prev xs) = xs := by
  induction xs generalizing prev with
  | nil => rfl
  | cons a xs ih => simp [changes, recover, ih]

-- A row sees a known weighted offset s from previous rows. Choose a
-- west train k of at least one period. rowLaw supplies the balance.
theorem rowRestored (u v q s k e cycles : Nat)
    (hu : u < q) (hv : v < q) (align : s + k = q * cycles)
    (balance : v + q * e = u + (s + k)) : v = u := by
  rw [align] at balance
  have eq := congrArg (fun x => x % q) balance
  simpa only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hu, Nat.mod_eq_of_lt hv] using eq

theorem firstOverflow (q b j : Nat) (hb : b < q) :
    (b+j < q ↔ j < q-b) ∧ (b+(q-b) = q) ∧ (q-b > 0) ∧ q-b ≤ q := by
  omega

theorem undoOffset (q u s k : Nat) (hu : u < q) (align : (s+k) % q = 0) :
    ((u+s) % q + k) % q = u := by
  rw [Nat.mod_add_mod, Nat.add_assoc, Nat.add_comm u (s+k), ← Nat.mod_add_mod,
      align, Nat.zero_add, Nat.mod_eq_of_lt hu]

-- Abstract cost of the fixed OR tree. Each positive child drives its
-- parent twice; the two resulting arrivals at the output merge by OR.
inductive Tree where
  | pin (i : Nat)
  | join (l r : Tree)

def fire (f : Nat → Bool) : Tree → Nat
  | .pin i => (f i).toNat
  | .join l r => max (fire f l) (fire f r)

def work (f : Nat → Bool) : Tree → Nat
  | .pin _ => 0
  | .join l r => work f l + work f r + 2*fire f l + 2*fire f r + fire f (.join l r)

def lost (f g : Nat → Bool) : Tree → Prop
  | .pin i => (f i).toNat < (g i).toNat
  | .join l r => lost f g l ∨ lost f g r

theorem pruning (f g : Nat → Bool) (sub : ∀ i, (f i).toNat ≤ (g i).toNat) (t : Tree) :
    fire f t ≤ fire g t ∧ work f t ≤ work g t ∧
    (lost f g t → work f t + fire f t < work g t + fire g t) := by
  induction t with
  | pin i => simp [fire, work, lost, sub i]
  | join l r il ir =>
    have h : fire f (.join l r) ≤ fire g (.join l r) :=
      Nat.max_le.mpr ⟨Nat.le_trans il.1 (Nat.le_max_left _ _),
                      Nat.le_trans ir.1 (Nat.le_max_right _ _)⟩
    refine ⟨h, ?_, ?_⟩
    · simp only [work]
      omega
    · simp only [work, lost]
      rintro (hl | hr)
      · have := il.2.2 hl
        omega
      · have := ir.2.2 hr
        omega

theorem strictlyLess (f g : Nat → Bool) (sub : ∀ i, (f i).toNat ≤ (g i).toNat)
    (l r : Tree) (loss : lost f g (.join l r)) :
    work f (.join l r) < work g (.join l r) := by
  have il := pruning f g sub l
  have ir := pruning f g sub r
  have h := (pruning f g sub (.join l r)).1
  simp only [work]
  rcases loss with hl | hr
  · have := il.2.2 hl
    omega
  · have := ir.2.2 hr
    omega

end Applications
