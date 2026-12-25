"""Tie all independent checks to the same immutable observation and response files."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import (COQA, HERE, RULES, SEEDS, WIKI, build, digest, load,
                        recorded, save)
from record import responses
from metrics import normalize, sequence
from audit import topic
from diagnose import diagnose
from replay import checkpoint, rebuild


def ordered(b, out):
    data = build.check(b, out)
    path = out/"coqa"
    words, letters, gates = checkpoint(path)
    a = rebuild(letters, topic.rows(path/"types.bin"), path/"spelling.bin", gates[2:])
    r = rebuild(words, topic.rows(path/"train.bin"), path/"routes.bin", gates[:2], True)
    assert r["events"] == data["ordered"]["events"] and a["events"] == data["ordered"]["spelling_events"]
    assert build.check(b, out) == data
    save(out/"ordered-replay.json", dict(training=digest(out/"training.json"), words=r, letters=a,
                                          source=digest(build.SETS.parent/"probability/replay.py")))


def recount(b, out, data):
    # Work backwards from each conversation boundary and compare normalized
    # strings directly, independently of the scorer's run grouping and F1.
    rows = build.dataset(b, "validation")
    lengths = [len(row["questions"]) for row in rows]
    answers = [normalize(a) for row in rows for a in row["answers"]["input_text"]]
    starts = [0]
    for n in lengths:
        starts.append(starts[-1]+n)
    assert starts[-1] == len(answers) == load(out/"responses.json")["turns"]
    total = 0
    for seed in SEEDS:
        for arm in COQA:
            score = data["coqa"]["seeds"][str(seed)]["scores"][arm]
            predictions = responses(out/"free"/f"coqa-{seed}"/(arm+".bin"))
            hits = [normalize(" ".join(sequence(s))) == y
                    for s, y in zip(predictions, answers, strict=True)]
            complete, longest, later = 0, 0, 0
            for start, end in zip(starts, starts[1:]):
                complete += False not in hits[start:end]
                later += sum(hits[start+1:end])
                n = 0
                for i in reversed(range(start, end)):
                    n = n+1 if hits[i] else 0
                    longest = max(longest, n)
            assert (sum(hits), complete, longest, later, len(hits)) == (
                score["exact"], score["complete"], score["longest"], score["later_exact"], score["end"])
            total += len(hits)
    return total


def verify(b, out, results, dest):
    lock = recorded(b, out)
    data = load(results)
    assert data["observations"] == lock and data["responses"] == digest(out/"responses.json")
    assert data["frozen"] == digest(out/"frozen.json")
    assert data["training"] == load(out/"training.json") and data["audit"] == load(out/"audit.json")
    assert data["inputs"] == load(out/"frozen.json")
    credit = load(out/"credit.json")
    assert credit["training"] == digest(out/"training.json") and credit["reader"] == digest(HERE/"credit.py")
    bank = load(out/"ordered-replay.json")
    assert bank["training"] == credit["training"]
    assert bank["source"] == digest(build.SETS.parent/"probability/replay.py")
    circuit, matched = (load(out/"logic"/name) for name in ("circuits.json", "matched.json"))
    assert matched["observations"] == lock and matched["circuits"] == digest(out/"logic/circuits.json")
    assert circuit["source"] == digest(HERE/"wire.py") and circuit["frozen"] == data["frozen"]
    assert sum(matched["files"].values()) == 2*(len(COQA)+len(WIKI)*len(RULES))
    checks = {}
    for name in ("coqa", "wiki"):
        check = load(out/("check-"+name+".json"))
        assert check["task"] == name and check["observations"] == lock
        assert check["reader"] == digest(HERE/"recheck.py")
        checks[name] = check["stats"]
    primary = data["coqa"]["seeds"]["1"]["scores"]["reverse"]
    assert primary["turns"] == checks["coqa"]["free_responses"]
    assert primary["units"]+primary["end"] == checks["coqa"]["free_decisions"]
    assert checks["coqa"]["observations"] == data["conditional"]["coqa"]["full"]["units"]
    assert checks["coqa"]["first_changed"] == data["conditional"]["coqa"]["full"]["first_changed"]
    assert checks["wiki"]["free_decisions"] == sum(
        v["units"]+v["end"] for v in (data["wiki"]["seeds"]["1"][a]["reverse"] for a in WIKI))
    totals = Counter()
    for seed in SEEDS:
        for kind in WIKI:
            for arm in RULES:
                arm_scores = data["wiki"]["seeds"][str(seed)][kind][arm]
                assert arm_scores["end"] == 1893
                totals["wiki_end"] += arm_scores["end"]
                totals["wiki_body_exact"] += arm_scores["body_exact"]
        for arm in COQA:
            totals["coqa_complete"] += data["coqa"]["seeds"][str(seed)]["scores"][arm]["complete"]
    totals["coqa_end"] = recount(b, out, data)
    post = diagnose(b, out)
    for k, item in post["seeds"].items():
        assert item["counts"]["markers"] == data["coqa"]["seeds"][str(k)]["scores"]["reverse"]["role_marker"]
    assert len(post["openings"]["changed"]) == checks["coqa"]["first_changed"]
    assert lock == recorded(b, out)
    save(dest, dict(results=digest(results), observations=lock, training_roles=credit["roles"], bank=bank,
                    primary_replay=checks, diagnostics=post,
                    controls=load(out/"responses.json")["matched_controls"]+1,
                    totals=totals, message=circuit["message"], literal=circuit["literal"],
                    matched=matched["files"], broad=circuit["matched"],
                    sources=build.sources([HERE/f for f in ("credit.py", "recheck.py", "wire.py", "diagnose.py",
                                                            "verify_run.py")])))
    print("Verified", totals, digest(dest))


if __name__ == "__main__":
    if __debug__ and len(sys.argv) == 4 and sys.argv[1] == "ordered":
        ordered(*map(Path, sys.argv[2:]))
        sys.exit(0)
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB verify_run.py BUILD_ROOT RUN RESULTS NEW_RECEIPT")
    verify(*map(Path, sys.argv[1:]))
