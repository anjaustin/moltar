"""Train the frozen executable from blank on exact prefixes, and seal replies before scoring."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import pack
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from learn_direct import ABSENT, build, digest, files, load, save, sealed
from reproduce_direct import corrected
from score_direct import SHORT, block, normalize, replies, vector

TOTAL = 108647
ORDERS = ("answer", "spans", "back")
COUNTS = (*range(129), *(2**i for i in range(8, 17)), TOTAL)
RESET = (*range(17), *(2**i for i in range(5, 17)), TOTAL)
PARENT = "6ed6cb13dcb1584c65b69eeb3ab80fdfb85f124f01ec9a940cadf697adb0be89"


def lock(b, prior, run):
    path = HERE.parent/"aligned-results.json"
    assert digest(path) == PARENT
    data = load(path)
    assert corrected(b, prior, run) == data["frozen"]["trained"]
    assert sealed(b, prior, run) == data["commitments"]
    return dict(parent=PARENT, plan=digest(HERE/"PLAN.md"), source=digest(HERE/"prefix.py"),
                scorer=digest(HERE.parent/"score_direct.py"), reader=digest(run/"train/reader"),
                prompts=digest(run/"free/questions.tape"))


def index(path, offsets):
    """Index byte slices; never decode, retokenize or splice an answer."""
    raw = memoryview(path.read_bytes()).cast("I")
    assert raw[0] == TOTAL

    def end(i):
        while raw[i]:
            i += raw[i]
        return i+1

    stories, i = [], 1
    while i < len(raw):
        start, i = i, end(i)
        boundaries = [i]
        while raw[i]:
            assert raw[i] == 1
            i = end(end(i+1)+offsets)
            boundaries.append(i)
        stories.append((start, boundaries))
        i += 1
    assert i == len(raw) and len(stories) == 7199
    assert sum(len(v)-1 for _, v in stories) == TOTAL
    return raw, stories


def first_pointer(run):
    with (run/"train/answer.credit").open("rb") as f:
        for t in range(TOTAL):
            block(f, "<II")
            steps = vector(f)
            block(f, "<5I")
            if steps:
                return t
    raise ValueError("no pointer lesson")


def cut(source, order, k, path, skip):
    raw, stories = source
    remaining = k
    with path.open("xb") as f:
        f.write(pack("<I", k))
        for start, bounds in (reversed(stories) if order == "back" else stories):
            if not remaining:
                break
            n = len(bounds)-1
            if skip >= n:
                skip -= n
                continue
            take = min(n-skip, remaining)
            f.write(raw[start:bounds[0]])
            f.write(raw[bounds[skip]:bounds[skip+take]])
            f.write(pack("<I", 0))
            skip = 0
            remaining -= take
    assert not remaining and not skip


def initial():
    return [(order, k, k in RESET) for order in ORDERS for k in COUNTS]+[("single", 1, True)]


def batch(b, prior, run, dest, jobs):
    inputs = lock(b, prior, run)
    dest.mkdir(parents=True)
    train, free = run/"train", run/"free"
    pointer = first_pointer(run)
    save(dest/"frozen.json", dict(inputs=inputs, jobs=jobs, single_turn=pointer+1))
    sources = {a: index(train/(a+".tape"), offset) for a, offset in (("answer", 0), ("full", 3))}
    models = dest/"records"
    models.mkdir()

    def invoke(*args):
        subprocess.run([train/"reader", *args], check=True, stdout=subprocess.DEVNULL)

    def run_job(job):
        order, k, reset = job
        name = "full" if order == "spans" else "answer"
        d = models/f"{order}-{k}"
        d.mkdir()
        cut(sources[name], order, k, d/"input.tape", pointer if order == "single" else 0)
        invoke("train", d/"input.tape", d/"fit", name, "-")
        invoke("free", free/"questions.tape", d/"normal", name, d/"fit.model")
        if reset:
            invoke("free", free/"questions.tape", d/"reset", "reset", d/"fit.model")
        if k == TOTAL and order != "back":
            assert digest(d/"input.tape") == digest(train/(name+".tape"))
            for suffix in (".bin", ".credit", ".model"):
                assert digest(d/("fit"+suffix)) == digest(train/(name+suffix))
            assert digest(d/"normal.bin") == digest(free/(name+".bin"))
            if order == "spans":
                assert digest(d/"reset.bin") == digest(free/"reset.bin")

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run_job, sorted(jobs, key=lambda job: -job[1])))
    assert inputs == lock(b, prior, run)
    save(dest/"sealed.json", dict(frozen=digest(dest/"frozen.json"), files=files(models)))
    print("Sealed", len(jobs), "prefixes,", sum(1+reset for _, _, reset in jobs),
          "complete validation passes", digest(dest/"sealed.json"))


def labels(b):
    train = build.dataset(b, "train")
    known = {r["story"] for r in train}
    seen = {form for r in train for a in r["answers"]["input_text"]
            for form in (normalize(a), normalize(" ".join(build.tokens(a))))}
    rows, modal = [], Counter()
    for row in build.dataset(b, "validation"):
        fresh = row["story"] not in known
        turns = []
        for q, a in zip(row["questions"], row["answers"]["input_text"], strict=True):
            gold = normalize(a)
            modal[gold] += 1
            turns.append((tuple(build.tokens(q)), gold, fresh and gold not in SHORT and gold not in seen))
        rows.append(turns)
    assert modal.most_common(1) == [("yes", 874)] and sum(modal.values()) == 7983
    assert sum(f for row in rows for _, _, f in row) == 3775
    return rows


def pair(found):
    # Distinct answers and distinct questions imply at least one pair differing in both.
    return len({q for q, _ in found}) > 1 and len({g for _, g in found}) > 1


def score(path, rows):
    stream = replies(path)
    c = Counter()
    for row in rows:
        found, fresh, outputs = [], [], set()
        hits = 0
        for q, gold, unseen in row:
            _, recall, cycle, _, words = next(stream)
            ended = cycle == ABSENT
            y = normalize(" ".join(words))
            hit = ended and y == gold
            hits += hit
            c["turns"] += 1
            c["recalled"] += recall
            c["cycle"] += not ended
            c["content"] += hit and gold not in SHORT
            c["new"] += hit and unseen
            if ended:
                outputs.add(y)
            if hit and gold not in SHORT:
                found.append((q, gold))
                if unseen:
                    fresh.append((q, gold))
        c["exact"] += hits
        c["complete"] += hits == len(row)
        c["varied"] += len(outputs) > 1
        c["pair"] += pair(found)
        c["new_pair"] += pair(fresh)
    assert next(stream, None) is None and c["turns"] == 7983
    return c


def check_batch(b, prior, run, dest):
    frozen = load(dest/"frozen.json")
    assert frozen["inputs"] == lock(b, prior, run)
    assert load(dest/"sealed.json") == dict(frozen=digest(dest/"frozen.json"), files=files(dest/"records"))
    return frozen


def evaluate(b, prior, run, dest):
    jobs = check_batch(b, prior, run, dest)["jobs"]
    rows, results = labels(b), {}
    for order, k, reset in jobs:
        d = dest/"records"/f"{order}-{k}"
        data = dict(normal=score(d/"normal.bin", rows))
        if reset:
            data["reset"] = score(d/"reset.bin", rows)
        results.setdefault(order, {})[k] = data
    assert check_batch(b, prior, run, dest)["jobs"] == jobs
    save(dest/"scores.json", dict(sealed=digest(dest/"sealed.json"), scores=results))
    for order, records in results.items():
        print(order, "first above constant", next((k for k in sorted(records)
              if records[k]["normal"]["exact"] > 874), None), "first pair, new pair",
              [next((k for k in sorted(records) if records[k].get("reset", {}).get(key)), None)
               for key in ("pair", "new_pair")])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (6, 7):
        sys.exit("python -IB prefix.py record|score BUILD_ROOT PRIOR RUN BATCH [ADDITIONAL_JOBS]")
    paths = tuple(map(Path, sys.argv[2:6]))
    if sys.argv[1] == "record":
        batch(*paths, initial() if len(sys.argv) == 6 else load(Path(sys.argv[6])))
    elif sys.argv[1] == "score":
        evaluate(*paths)
    else:
        raise ValueError(sys.argv[1])
