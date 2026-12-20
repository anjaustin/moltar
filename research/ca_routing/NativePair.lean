/- Two cellular ticks in the measured pointwise + spatial arithmetic.
   The output reports second departures at the SOURCE. Fixed inter-frame
   wires carry each departure to a different bit of the destination.
   No input after initialization. Lean 4.23.0, Std only. -/
import Std

namespace NativePair

structure Rails where
  west : Bool
  south : Bool
  turn : Bool

abbrev Cell := Bool × Bool  -- occupancy, orientation
abbrev Site := Nat × Nat    -- coordinates increase east and north

def left {A : Type} (zero : A) (f : Site → A) : Site → A
  | (0,_) => zero
  | (x+1,y) => f (x,y)

def below {A : Type} (zero : A) (f : Site → A) : Site → A
  | (_,0) => zero
  | (x,y+1) => f (x,y)

def view (r : Rails) : Cell := (r.west || r.south, r.turn)
def east (c : Cell) := c.1 && c.2
def north (c : Cell) := c.1 && !c.2
def toggle (c : Cell) := c.2 ^^ c.1
def advance (f : Site → Cell) (i : Site) : Cell :=
  (left false (east ∘ f) i || below false (north ∘ f) i, toggle (f i))

def q (s : Int) : Int := min 127 (max 0 ((s + 8) / 16))
def bit (b : Bool) : Int := b.toNat
def pack (r : Rails) := 4 * bit r.west + 8 * bit r.south + 16 * bit r.turn

-- Linear combinations of the six pointwise channels. These combinations
-- are expanded directly into the spatial coefficients (no extra rounding).
structure Features where
  e : Int
  n : Int
  u : Int
  k : Int
  deriving DecidableEq

def mix (r : Rails) : Features :=
  let h := fun t : Int => q (16 * pack r - 2*t*32)
  ⟨h 4 - h 5, h 0 - h 1 - h 3 + h 4, h 0 - h 1 - h 4 + h 5, q (2*32)⟩

def features (c : Cell) : Features :=
  ⟨4 * bit (east c), 4 * bit (north c), 4 * bit (toggle c), 4⟩

theorem pointwise (r : Rails) : mix r = features (view r) := by
  obtain ⟨w,s,b⟩ := r
  cases w <;> cases s <;> cases b <;> decide +kernel

structure Outputs where
  p1 : Int
  b1 : Int
  e1 : Int
  n1 : Int
  stored : Int
  e0 : Int
  n0 : Int
  deriving DecidableEq

def spatial (f : Features) (a : Int) : Outputs :=
  ⟨q (2*a), q (4*f.u), q (a + 2*f.u - f.k), q (a - 2*f.u + f.k),
   q (2*a + 4*f.u), q (4*f.e), q (4*f.n)⟩

def expected (c d : Cell) : Outputs :=
  ⟨bit d.1, bit d.2, bit (east d), bit (north d), bit d.1 + bit d.2,
   bit (east c), bit (north c)⟩

theorem localLaw (c : Cell) (w s : Bool) :
    spatial (features c) (4*bit w + 4*bit s) = expected c (w || s, toggle c) := by
  obtain ⟨p,b⟩ := c
  cases p <;> cases b <;> cases w <;> cases s <;> decide +kernel

def frame (r : Site → Rails) (i : Site) : Outputs :=
  let w := left 0 (fun j => (mix (r j)).e) i
  let s := below 0 (fun j => (mix (r j)).n) i
  spatial (mix (r i)) (w+s)

theorem intermediate (r : Site → Rails) (i : Site) :
    frame r i = expected (view (r i)) (advance (view ∘ r) i) := by
  have w : left 0 (fun j => (mix (r j)).e) i =
      4 * bit (left false (east ∘ view ∘ r) i) := by
    obtain ⟨_ | x,y⟩ := i
    · rfl
    · simp [left,pointwise,features]
  have s : below 0 (fun j => (mix (r j)).n) i =
      4 * bit (below false (north ∘ view ∘ r) i) := by
    obtain ⟨x,_ | y⟩ := i
    · rfl
    · simp [below,pointwise,features]
  unfold frame
  rw [w,s,pointwise,localLaw]
  rfl

-- All three connections read one bit; even coincident arrivals stay
-- separate in the next packed input. The first layer merges them.
def wire (out : Site → Outputs) (i : Site) : Rails :=
  ⟨left false (fun j => (out j).e1 == 1) i,
   below false (fun j => (out j).n1 == 1) i, (out i).stored % 2 == 1⟩

theorem lowBit (c : Cell) : ((bit c.1 + bit c.2) % 2 == 1) = toggle c := by
  obtain ⟨p,b⟩ := c
  cases p <;> cases b <;> decide +kernel

theorem twoTicks (r : Site → Rails) :
    view ∘ wire (frame r) = advance (advance (view ∘ r)) := by
  have copy (b : Bool) : (bit b == 1) = b := by cases b <;> rfl
  funext i
  simp only [Function.comp_apply,view,wire,intermediate,expected,copy,lowBit]
  rfl

def execute (r : Site → Rails) : Nat → Site → Rails
  | 0 => r
  | n+1 => wire (frame (execute r n))

def ticks (f : Site → Cell) : Nat → Site → Cell
  | 0 => f
  | n+1 => advance (ticks f n)

theorem chain (r : Site → Rails) (n : Nat) :
    view ∘ execute r n = ticks (view ∘ r) (2*n) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [execute,twoTicks,ih,Nat.mul_succ,ticks,ticks]

-- At every horizon the southwest rectangle below a site is closed to
-- incoming influences from outside. This includes residual traffic.
def Inside (corner i : Site) := i.1 ≤ corner.1 ∧ i.2 ≤ corner.2

theorem isolation {f g : Site → Cell} {corner : Site}
    (same : ∀ i, Inside corner i → f i = g i) (t : Nat) :
    ∀ i, Inside corner i → ticks f t i = ticks g t i := by
  induction t with
  | zero => exact same
  | succ t ih =>
    intro i h
    have w : left false (east ∘ ticks f t) i = left false (east ∘ ticks g t) i := by
      obtain ⟨_ | x,y⟩ := i
      · rfl
      · simp only [left,Function.comp_apply]
        rw [ih (x,y) ⟨Nat.le_of_succ_le h.1,h.2⟩]
    have s : below false (north ∘ ticks f t) i = below false (north ∘ ticks g t) i := by
      obtain ⟨x,_ | y⟩ := i
      · rfl
      · simp only [below,Function.comp_apply]
        rw [ih (x,y) ⟨h.1,Nat.le_of_succ_le h.2⟩]
    simp only [ticks,advance,w,s,ih i h]

-- Place 11x11 trials in opposite x and y order. Every other trial is
-- wholly outside the rectangle in the preceding theorem, for every k.
theorem diagonal (k j u v : Nat) (hk : k < 8) (hj : j < 8) (other : k ≠ j) :
    ¬ Inside (11*k+10,11*(7-k)+10) (11*j+u,11*(7-j)+v) := by
  simp only [Inside]
  omega

end NativePair
