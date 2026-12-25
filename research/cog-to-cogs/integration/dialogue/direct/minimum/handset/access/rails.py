"""One-bit host replay of the two-view phone reader with separate history controls."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_views import HERE, Evidence, delta, evidence, outcomes, seal, summarize
from crosscheck import once
from prefix import build, digest, files, labels, load, save, score
from attention import checkpoint
from align import compile_source

MODES = ("split", "questions", "private", "current", "reset", "fixed")
PARENT = "f3bea48602a2b33c584e2150eb5f7450de7a80e2efb26862b3364be8bccc6783"


def inputs(b, out):
    assert digest(HERE/"views.json") == PARENT
    parent = load(HERE/"views.json")
    assert digest(HERE/"score_views.py") == parent["scorer"]
    assert seal(b, out) == (parent["inputs"], parent["receipt"])
    return dict(parent=PARENT, source=digest(Path(__file__)), plan=digest(HERE/"RAILS.md"),
                models=[r["turn"] for r in parent["cases"]], modes=list(MODES))


def generate(b):
    # Use the existing postings directly, without making a second Memory or Question.
    base = b/"direct-02/cells"
    f = (base/"features.h").read_text()
    f = once(f, "Word first, second, old = absent;", """Word first, second, old = absent, fresh = absent;
    Units current;
    bool split = true;""")
    f = once(f, "mem.m.prompt(text, mode, old);", """current.resize(mem.lines.size());
        mem.m.vote(text, current);
        Word peak = 0;
        for (Word i = 0; i < current.size(); ++i)
            if (above(current[i], peak)) { fresh = i; peak = current[i]; }
        if (arm == "private" || arm == "current") fill(mem.m.questions.begin(), mem.m.questions.end(), 0);
        if (arm == "current") fill(mem.m.replies.begin(), mem.m.replies.end(), 0);
        mem.m.prompt(text, mode, old);""")
    for field, x, y, a, z in ((2, "pos", "width(mem.turn)", "pos", "0"),
                               (14, "gap", "hits", "0", "hits"),
                               (16, "gap", "qs", "0", "width(current[i])"),
                               (18, "gap", "lexical", "0", "same32(i, fresh)")):
        k = f"pin({field}, {x}, {y})"
        f = once(f, k, f"split ? pin({field}, {a}, {z}) : {k}")
    src = (base/"aligned.cpp").read_text()
    src = once(src, "r.commit(log, lex);", """r.commit(log, lex);
                if (arm == "fixed") {
                    q.split = false;
                    r = forecast(q, "answer");
                }""")
    src = once(src, "if (argc != 6)", 'if (argc != 6 || string(argv[1]) != "free")')
    return {"votes.h": (base/"votes.h").read_text(), "features.h": f, "rails.cpp": src}


def record(b, out, dest):
    meta = inputs(b, out)
    dest.mkdir(mode=0o700)
    (dest/"logs").mkdir()
    for k, v in generate(b).items():
        (dest/k).write_text(v)
    compile_source(b, b/"dialogue-02", dest/"rails.cpp", dest/"cells")
    save(dest/"frozen.json", dict(inputs=meta, build=files(dest)))

    def run(job):
        t, mode = job
        prefix = dest/"logs"/f"t{t}-{mode}"
        cmd = [dest/"cells", "free", out/"stage/questions.tape", prefix, mode, out/"logs"/f"t{t}-compact.model"]
        message = subprocess.check_output(cmd, text=True).strip()
        assert message == f"{prefix}: 7983 committed"

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, [(t, m) for t in meta["models"] for m in MODES]))
    save(dest/"recorded.json", dict(frozen=digest(dest/"frozen.json"), logs=files(dest/"logs")))
    print("Sealed", len(meta["models"])*len(MODES), "passes:", digest(dest/"recorded.json"))


def verify(b, out, dest):
    meta = inputs(b, out)
    frozen, record = load(dest/"frozen.json"), load(dest/"recorded.json")
    assert frozen["inputs"] == meta and record["frozen"] == digest(dest/"frozen.json")
    assert all(digest(dest/k) == v for k, v in frozen["build"].items())
    assert all((dest/k).read_text() == v for k, v in generate(b).items())
    logs = record["logs"]
    assert logs == files(dest/"logs")
    assert set(logs) == {f"t{t}-{m}.bin" for t in meta["models"] for m in MODES}
    for t in meta["models"]:
        name = f"t{t}-split.bin"
        assert logs[name] == digest(out/"logs"/name)
        w = checkpoint(out/"logs"/f"t{t}-compact.model")[-1]
        assert all(k not in (3, 12, 17, 23) and (k not in (14, 15, 16, 18) or x == 0) for k, x, _ in w)
        if not any(k in (10, 18) for k, _, _ in w):
            assert logs[name] == logs[f"t{t}-questions.bin"] == logs[f"t{t}-fixed.bin"]
            assert logs[f"t{t}-private.bin"] == logs[f"t{t}-current.bin"]
    first = b/"access-phone-01/logs"
    assert logs["t2-reset.bin"] == digest(first/"reset-0.bin")
    assert logs["t2-current.bin"] == digest(first/"p2-15-current.bin")
    return dict(**meta, recorded=digest(dest/"recorded.json"), build=frozen["build"])


def assess(b, out, dest):
    receipt = verify(b, out, dest)
    groups = labels(b)
    passages = [(Evidence(r["story"]).lines, list(evidence(r))) for r in build.dataset(b, "validation")]
    cases = []
    for prior in load(HERE/"views.json")["cases"]:
        t = prior["turn"]
        entries, turns = {}, {}
        for m in MODES:
            path = dest/"logs"/f"t{t}-{m}.bin"
            turns[m] = outcomes(path, groups, passages)
            raw = score(path, groups)
            raw["evidence"] = sum(v[1] for v in turns[m])
            raw["later"] = sum(v[0] and not v[6] for v in turns[m])
            assert raw["exact"] == sum(v[0] for v in turns[m])
            entries[m] = dict(totals=raw)
        assert entries["split"]["totals"] == prior["results"]["split"]["totals"]
        baseline = outcomes(out/"logs"/f"t{t}-original.bin", groups, passages)
        entries["original"] = dict(totals=prior["results"]["original"]["totals"])
        turns["original"] = baseline
        entries["split"]["against"] = {k: delta(turns["split"], v) for k, v in turns.items() if k != "split"}
        entries["fixed"]["against"] = {"original": delta(turns["fixed"], baseline)}
        for m in ("questions", "private"):
            entries[m]["against"] = {"current": delta(turns[m], turns["current"])}
        if t == 2:
            recorded = load(HERE/"margins.json")["fixed"]["split"]["changes"]
            assert all(entries["fixed"]["against"]["original"][k] == n for k, n in recorded.items())
        cases.append(dict(turn=t, sign=prior["sign"], results=entries))
    stats = {k: {m: summarize(cases[1:], k, m) for m in entry["against"]}
             for k, entry in cases[0]["results"].items() if "against" in entry}
    assert receipt == verify(b, out, dest)
    return dict(receipt=receipt, cases=cases, aggregate=stats, passes=len(cases)*len(MODES),
                turns=sum(c["results"][m]["totals"]["turns"] for c in cases for m in MODES))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (5, 6):
        sys.exit("python -IB rails.py record|score BUILD_ROOT VIEWS REPLAY [NEW_JSON]")
    root, folder, dest = [Path(p).resolve() for p in sys.argv[2:5]]
    if sys.argv[1] == "record" and len(sys.argv) == 5:
        record(root, folder, dest)
    elif sys.argv[1] == "score" and len(sys.argv) == 6:
        data = assess(root, folder, dest)
        save(Path(sys.argv[5]), data)
        print("Primary:", {k: v["totals"]["exact"] for k, v in data["cases"][0]["results"].items()})
        print("Next 25:", data["aggregate"]["split"])
    else:
        sys.exit("invalid replay arguments")
