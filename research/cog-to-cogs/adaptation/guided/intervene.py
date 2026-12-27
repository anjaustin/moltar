"""Apply plus and minus a profile-derived edit on a distinct set of inputs."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import batch, cases, ids_for, p, save, t
from trial import open_run
from probe import unit


@t.no_grad()
def measure(bank, tok, rows, cores):
    bank.set(cores.reshape(4, 12, 4, 4))
    values = []
    for start in range(0, len(rows), 8):
        part = rows[start:start+8]
        ids, mask = batch(tok, part, 4)
        target = ids_for(tok, part).repeat(4)
        scores = p.logits(bank.model, ids, mask)
        first = scores.log_softmax(1).gather(1, target[:, None]).flatten()
        ids, mask = p.append(ids, mask, target)
        end = p.logits(bank.model, ids, mask).log_softmax(1)[:, p.tasks.EOS]
        values.append((first + end).reshape(4, -1))
    return t.cat(values, dim=1)


def run(lab):
    start = perf_counter()
    tok, screen, bank, maps = open_run(lab)
    folder = lab / "records"
    probes = p.read(folder / "probes.jsonl")
    profile = p.read(folder / "profile.jsonl")
    assert probes["profile"] == p.file_hash(folder / "profile.jsonl")
    mean = t.tensor(probes["g"]).double().mean(0)
    directions, keys = {}, {}
    for name, q in sorted(maps.items()):
        keys[name] = key = profile["maps"][name]["projection"]
        q = q.double()
        direction = .05 * q @ unit(q.T @ mean)
        assert abs(float(direction.norm()) - .05) < 1e-6
        directions[key] = direction.float()
    rows = cases.panel("train", screen["selected"])
    ref = measure(bank, tok, rows, t.zeros(4, 192))
    assert all(t.equal(ref[0], x) for x in ref)
    unique = list(directions)
    shifts = {}
    for j in range(0, len(unique), 2):
        group = unique[j:j+2]
        edits = [sign * directions[k] for k in group for sign in (1, -1)]
        values = measure(bank, tok, rows, t.stack((edits * 2)[:4])) - ref
        for i, k in enumerate(group):
            shifts[k] = {"plus": values[2*i].tolist(), "minus": values[2*i+1].tolist()}
    bank.finish(screen["base"])
    # Predictions are read only after interventions; no use in forming directions.
    gradients = t.tensor(probes["diagnostic"]).double()
    for k in unique:
        shifts[k]["linear"] = (gradients @ directions[k].double()).tolist()
    save(folder / "intervention.jsonl", dict(probes=p.file_hash(folder / "probes.jsonl"),
         source=p.file_hash(Path(__file__)), plan=p.file_hash(cases.HERE / "INTERVENTION.md"),
         norm=.05, reference=ref[0].tolist(), keys=keys, shifts=shifts, seconds=perf_counter()-start))
    print("Bidirectional edits measured on", len(rows), "rows,", len(unique), "distinct projections")
    for arm in cases.ARMS:
        samples = [shifts[keys[f"{arm}.{seed}"]] for seed in cases.SEEDS]
        print(arm, {d: round(float(t.tensor([x[d] for x in samples]).mean()), 6)
                    for d in ("linear", "plus", "minus")})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
