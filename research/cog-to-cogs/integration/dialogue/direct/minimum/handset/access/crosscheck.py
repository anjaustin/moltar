"""Verify phone training, checkpoint sums and every reply with literal address lookups."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import pack
import subprocess as sp
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_access import HERE, sealed
from run_access import MASKS, trials
from prefix import ABSENT, build, digest, files, load, save
from align import aligned, compile_source
from attention import Evidence, weak_target
from recount import model


def once(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


def literal_reader(b, dest):
    # Query the unmerged model. Only these specific lookups see an empty
    # prior or turn zero; the memory, actual turn and prior remain intact.
    features = (HERE.parents[2]/"features.h").read_text()
    features = once(features, "namespace direct {", "namespace direct {\nunsigned read_mask = 0;")
    for field, x, y, bit in [(2, "pos", "width(mem.turn)", 1), (14, "gap", "hits", 2),
                              (16, "gap", "qs", 4), (18, "gap", "lexical", 8)]:
        a, z = (x, f"(read_mask & {bit}) ? 0 : {y}") if field == 2 else (f"(read_mask & {bit}) ? 0 : {x}", y)
        features = once(features, f"pin({field}, {x}, {y})", f"pin({field}, {a}, {z})")
    features = once(features, "distance_key(mem.turn, i)", "distance_key((read_mask & 16) ? 0 : mem.turn, i)")
    features = once(features, "mem.m.prompt(text, mode, old);", """if (arm == "private" || arm == "current")
            mem.m.questions.assign(mem.lines.size(), 0);
        if (arm == "current") mem.m.replies.assign(mem.lines.size(), 0);
        mem.m.prompt(text, mode, old);""")
    (dest/"features.h").write_text(features)
    src = once(aligned(), "if (argc != 6)", "if (argc != 7)")
    src = once(src, "direct::Learner model;", "direct::read_mask = std::stoul(argv[6]);\n    direct::Learner model;")
    src = once(src, "r.commit(log, lex);", """r.commit(log, lex);
                if (arm == "fixed") {
                    auto mask = read_mask;
                    read_mask = 0;
                    r = forecast(q, "answer");
                    read_mask = mask;
                }""")
    (dest/"literal.cpp").write_text(src)
    compile_source(b, b/"dialogue-02", dest/"literal.cpp", dest/"lookup")


def from_text(b, dest):
    # Select lessons again, this time without the training credit file.
    counts = Counter()
    t = 0
    for i, row in enumerate(build.dataset(b, "train"), 1):
        if len(counts) == 5 and min(counts.values()) == 5:
            break
        source = row["source"]
        mem = Evidence(row["story"])
        used = False
        for j, (q, answer) in enumerate(zip(row["questions"], row["answers"]["input_text"], strict=True), 1):
            t += 1
            y = build.tokens(answer)
            if used or len(y) != 1 or counts[source] == 5:
                continue
            at = weak_target(mem.lines, y)
            if at == ABSENT:
                continue
            used = True
            counts[source] += 1
            with (dest/f"t{t}.tape").open("xb") as f:
                build.write(f, [1])
                build.send(f, build.tokens(row["story"]))
                build.write(f, [1])
                build.send(f, build.tokens(q))
                build.send(f, y)
                build.write(f, [0])
            yield dict(turn=t, story=i, question=j, source=source, sentence=at+1, position=mem.lines[at].index(y[0])+1)


def combine(empty, raw, mask, compact=True):
    # Reconstruct serialized bytes using signed Python integers and field tables.
    header, banks, _ = model(raw)
    kept = {0: {1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 23, 24},
            2: {4, 5, 6, 7, 8, 9, 10, 11, 26, 27, 28, 30, 31, 32}}
    fields = {2: (1, 1), 14: (2, 6), 16: (4, 11), 18: (8, 10), 24: (16, 1)}
    data = bytearray(empty if compact else header)
    for i, bank in enumerate(banks):
        votes = Counter()
        for addr, value in bank:
            tag, rest = divmod(addr, 2**56)
            x, y = divmod(rest, 2**28)
            if compact and tag not in kept[i]:
                continue
            if not value and (compact or i == 0):
                continue
            if i == 0 and tag in fields and mask & fields[tag][0]:
                key = x-1 if tag == 24 else x if tag == 2 else y
                addr = fields[tag][1]*2**56 + key*2**28
            votes[addr] += value
        data.extend(pack("<Q", len(votes)))
        for k, value in sorted(votes.items()):
            data.extend(pack("<Qq", k, value))
    return data


def crosscheck(b, out, dest):
    meta, before = sealed(b, out)
    logs = out/"logs"
    dest.mkdir()
    literal_reader(b, dest)
    assert list(from_text(b, dest)) == meta["lessons"]
    empty = model(b/"minimum-phone-01/logs/blank.model")[0]
    checked = set()
    for row in meta["lessons"]:
        t = row["turn"]
        tape = dest/f"t{t}.tape"
        assert digest(tape) == meta["staged"][tape.name]
        sp.run([b/"direct-02/train/reader", "train", tape, dest/f"t{t}", "answer", "-"],
               check=True, stdout=sp.DEVNULL)
        for ext in ("bin", "model", "credit"):
            name = f"t{t}.{ext}"
            assert digest(dest/name) == digest(logs/name)
            checked.add(name)
        for mask in (MASKS if t == 2 else (0, 15)):
            name = f"p{t}-{mask}.model"
            data = combine(empty, dest/f"t{t}.model", mask)
            assert (logs/name).read_bytes() == data
            (dest/name).write_bytes(data)
            checked.add(name)
    assert (logs/"raw-15.model").read_bytes() == combine(empty, dest/"t2.model", 15, False)
    checked.add("raw-15.model")

    def replay(job):
        name, fitted, mode = job
        if name.startswith("raw-"):
            original, mask = "t2", name.split("-")[1]
        else:
            lesson, mask = fitted.split("-")
            original = lesson+"-0"
        sp.run([dest/"lookup", "free", out/"stage/questions.tape", dest/name, mode,
                dest/(original+".model"), mask], check=True, stdout=sp.DEVNULL)
        assert digest(dest/(name+".bin")) == digest(logs/(name+".bin"))
        return name+".bin"

    with ThreadPoolExecutor(4) as pool:
        checked.update(pool.map(replay, trials(meta["lessons"])))
    assert digest(dest/"p2-0-answer.bin") == digest(logs/"fixed-base.bin")
    checked.add("fixed-base.bin")
    assert checked == set(files(logs))
    assert sealed(b, out) == (meta, before)
    return dict(parent=before, source=digest(Path(__file__)), lessons=len(meta["lessons"]),
                files=len(checked), passes=len(list(trials(meta["lessons"]))),
                lookup={s: digest(dest/s) for s in ("literal.cpp", "features.h")})


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB crosscheck.py BUILD_ROOT CAPTURE NEW_REPLAY NEW_JSON")
    b, folder, dest, report = [Path(p).resolve() for p in sys.argv[1:]]
    result = crosscheck(b, folder, dest)
    save(report, result)
    print("Checked", result["files"], "outputs with", result["passes"], "literal readouts", digest(report))
