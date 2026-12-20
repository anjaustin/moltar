# What the description must preserve

## Interface and observations

1. Input at one tick is a set of sites. A site has at most one external activation per tick. An internal arrival coincident with an external injection there makes a trial illegal.
2. Internal arrivals from two predecessors at the same time are legal. Both together produce one occupied site. The simulator can log the double arrival separately.
3. A detector samples occupancy after injection, before the update. Reading an edge instead distinguishes the two possible directions of departure.
4. Each occupied site changes once, using its old bit to choose the next destination. An idle site stays in place.
5. Every internal hop costs one tick and increases `x+y` by one. The open edges terminate paths.

## Claims to check

6. **Sign of change** (3–4): the transition of one switch should recover all three observations: presence, east departure and north departure. Recovering the number of causes is a separate test (2).
7. **History** (1, 4–6): consecutive configurations might suffice for propagation. A field at rest and a moving field could look identical at one instant.
8. **Order** (2, 5): local order and equality should suffice for routing. A detector fixed to an absolute tick can still distinguish two spacings. Account for it explicitly.
9. **Retention** (2–4): equal launch counts can give different numbers of distinct visits. Demand a common later input that reveals the difference after all activity ends.
10. **Scope** (6–9): separate a proof for the abstract update from finite comparisons with the implementation. The representation used by a simulator need not be the only way to specify its behavior.
