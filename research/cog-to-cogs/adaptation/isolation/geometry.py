"""Descriptive check: refit the projections with each profile pair left out."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subspace import basis, d, gram, p, t


def held_out(gradients, target, other, family):
    """Aggregate projected energies before dividing, including both sides of each pair."""
    rows = gradients[family]
    energy = t.zeros(2, dtype=t.float64)
    for i in range(0, len(rows), 2):
        train = dict(gradients)
        train[family] = t.cat([rows[:i], rows[i+2:]])
        exclude = t.cat([t.linalg.eigh(gram(train[k])).eigenvectors[:, -8:]
                         for k in (other, "copy")], dim=1)
        f = gram(train[target])
        for j, q in enumerate([basis(f), basis(f, exclude)]):
            energy[j] += (rows[i:i+2] @ q).square().sum()
    return (energy / rows.square().sum()).tolist()


def report(folder):
    t.set_num_threads(4)
    record = p.read(folder / "maps.jsonl")
    assert record["source"] == d.digest_file(d.HERE / "subspace.py")
    g = {k: t.tensor(v, dtype=t.float64) for k, v in record["gradients"].items()}
    print("Target, measured family, direct / protected (% of squared gradient)")
    for target, other in zip(d.SKILLS, reversed(d.SKILLS)):
        for family in (target, other, "copy"):
            direct, protected = held_out(g, target, other, family)
            print(f"{target} {family} {100*direct:.3f} / {100*protected:.3f}")
    print("Cosine of mean gradients")
    for a, b in (("bind", "sum"), ("bind", "copy"), ("sum", "copy")):
        x, y = g[a].mean(0), g[b].mean(0)
        print(f"{a} {b} {x @ y / (x.norm() * y.norm()):.4f}")


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else d.HERE / "records")
