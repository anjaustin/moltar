# Replication readings and scoring

After the implementation freeze and before running it on these cases,
I transcribed the 100 new reports in [second.txt](second.txt). I read
the goal contexts and checked short forms, other kicks and questionable
attempts against the passages. [locate.py](locate.py) binds each signed
number to its UTF-8 byte offset in [replication.txt](replication.txt).
As in [the first audit](EVENTS.md), these are my judgments from the
evidence; they have the same AI author as the program. They are kept
separate from DROP’s independent labels. The event files adapt
[Dua et al., 2019](https://aclanthology.org/N19-1246/) under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

I count the lists in 1 and 29, the scores in 28 and 58 described
as yarders, and the winning “FG” in 82. I exclude touchdown passes
in 26, 38 and 46 and the kickoff return in 62. A negative distance
means the passage mentions a kick which did not score in this game:
one wide attempt in 40, two misses in 71, a previous-season miss in
75 and a wide attempt in 84. The successful attempt in 88 counts.

Across the new pairs all 100 edits move the requested extreme to a
different kick. Give the reader only the edited report at ingestion
and the unchanged question at query time. Require the exact decimal
answer and event citations in both directions. Count losses on correct
numeric model replies, unsupported answers, full inventories, operations
and all seven repeated questions as distinct measurements. Compare the
100 unchanged requests separately with their external annotations.
On the wider test, a deferred answer never earns credit.

The first collection's complete raw traces supply the baselines for the
unchanged regression. Run the revised reader in a new process and new
database for the fresh cases. Retain all first-trial sources and records.
Use a new snapshot format version for the new extraction semantics.
