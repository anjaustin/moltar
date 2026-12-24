"""Reconcile locked recordings, then export results and the raw evidence."""
from collections import Counter
from pathlib import Path
import json
import re
import struct
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import BASE, HERE, digest, lock, save, start
from reader import connect, corpus, vocab


SOURCES = {
    "training": ("reader.py", "verify_training.py"),
    "capture": ("capture.py",),
    "decisions": ("reader.py", "decisions.py"),
    "generation": ("reader.py", "decisions.py", "generation.py"),
    "replay": ("replay.py",),
    "support": ("reader.py", "decisions.py", "support.py"),
}


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open("rb") as f:
        for raw in f:
            yield json.loads(raw)


def receipts(root, frozen):
    reports, pins = {}, {}
    for run, names in SOURCES.items():
        loc = root/run
        expected = {n:frozen["sources"][n] for n in ("pins.py", "PLAN.md", *names)}
        assert load(loc/"lock.json") == dict(frozen, sources=expected)
        pins[run] = digest(loc/"lock.json")
        reports[run] = load(loc/"summary.json")
        for name, h in reports[run].get("recordings", {}).items():
            assert digest(loc/name) == h
    return reports, pins


def explain(reports, db, words):
    trace = reports["support"]["first_override"]
    train = corpus("train")
    examples = []
    for edge in trace["first_path"]:
        row, pos = edge["first_two"][0]
        units = train[row-1].decode().split(" ")
        cue = units.index(edge["cue"])
        assert cue < pos and units[pos-1:pos+1] == [edge["key"], edge["target"]]
        examples.append(dict(row=row, cue_position=cue, cue_context=" ".join(units[max(0,cue-3):cue+4]),
                             evidence=" ".join(units[pos-3:pos+3])))
    loop = reports["generation"]["modes"]["order"]["cycles"][0]["addresses"]
    counts = {}
    for w in [trace["key"], *(x["unit"] for x in loop)]:
        key = words.index(w.encode())
        best, raw = db.execute("select best,counts from rows where id=?", (key,)).fetchone()
        values = dict(struct.iter_unpack("<II", raw))
        counts[w] = dict(winner=words[best].decode(), count=values[best],
                         total=sum(values.values()), alternatives=len(values))
        if w == trace["key"]:
            assert counts[w]["winner"] == trace["correct"]
            counts[w]["overriding_prediction_count"] = values[words.index(trace["predicted"].encode())]
    return dict(training_evidence=examples, frequencies=counts)


def check(root, reports):
    raw, calc = reports["capture"], reports["decisions"]
    gen, replay = reports["generation"], reports["replay"]
    original = load(BASE/"full/validation.json")
    assert raw["forced"] == calc["original"] == original["next_unit"]
    assert raw["statuses"] == gen["modes"]["order"]["status"]
    assert raw["eligible"] == gen["examples"]["prompts"]
    assert reports["training"]["verified"] == load(BASE/"full/trained.json")["stats"]
    assert reports["training"]["verified"]["direct_links"] == reports["support"]["links"]["total"]
    assert calc["examples"]["loss"]["row"] == reports["support"]["first_override"]["row"]
    for name, run in (("forced.jsonl", "decisions"), ("free.jsonl", "generation")):
        assert (root/"capture"/name).read_bytes() == (root/run/name).read_bytes()
    assert sum(replay["losses"].values()) == calc["paired"]["order"]["losses"]
    assert replay["groups"]["letters"] == calc["text"]["alphabetic"]
    with connect() as db:
        words = vocab(db)
        evidence = explain(reports, db, words)
    ids = {w:i for i,w in enumerate(words)}
    val = corpus("validation")
    t = Counter()
    prompts = []
    forced = lines(root/"capture/forced.jsonl")
    alternatives = lines(root/"decisions/alternatives.jsonl")
    switches = lines(root/"replay/replay.jsonl")
    for i, (text, (j, saved), (k, variants), (l, gates)) in enumerate(
            zip(val, forced, alternatives, switches, strict=True), 1):
        assert i == j == k == l
        positions = text.split(b" ") if text else []
        for w, pred, alts, implemented in zip((*positions, None), saved, variants, gates, strict=True):
            assert ids.get(w, -1) == alts[0] and pred == alts[5]
            assert alts[:6] == implemented
            t["predictions"] += 1
            t["arm_predictions"] += len(implemented)-1
            t["correct"] += pred >= 0 and pred == alts[0]
        matches = list(re.finditer(rb"\S+", text))
        if len(matches) > 8:
            prefix = text[:matches[7].end()]
            prompts.append((i, prefix, saved[len(prefix.split(b" "))]))
    assert t["predictions"] == raw["forced"]["all"]["total"] == replay["totals"]["transitions"]
    assert t["correct"] == raw["forced"]["all"]["correct"] == replay["totals"]["correct"]

    endings, loops, overlaps = Counter(), Counter(), Counter()
    longest = {}
    first_end = None
    all_eight = set()
    free = lines(root/"capture/free.jsonl")
    traces = lines(root/"generation/routes.jsonl")
    for j, ((i, prefix, first), reply, trace) in enumerate(zip(prompts, free, traces, strict=True)):
        assert i == reply["row"] == trace["row"] and prefix.decode() == reply["prompt"]
        if j < len(original["examples"]):
            assert reply == original["examples"][j]
        z = trace["order"]
        ys = z["emitted"]
        assert len(ys) == reply["emitted_units"] and reply["status"] == z["status"]
        assert reply["generated"] == "".join(" "+words[x].decode() for x in ys)
        assert first == (ys[0] if ys else {"conflict":-2, "missing":-1, "end":0}[z["status"]])
        t["free_responses"] += 1
        t["emitted_units"] += len(ys)
        t["exact"] += z["status"] == "end" and prefix+reply["generated"].encode() == val[i-1]
        for u in range(len(ys)-7):
            all_eight.add(tuple(ys[u:u+8]))
        length, where = trace["training_match"]
        if length > longest.get("length", 0):
            begin, tr, offset = where
            longest = dict(length=length, validation_row=i, training_row=tr, training_offset=offset,
                           output_offset=begin, text=b" ".join(words[x] for x in ys[begin:begin+length]).decode())
        if length and length == len(ys):
            overlaps[length] += 1
        if z["status"] == "end":
            if first_end is None:
                first_end = reply
            s = reply["generated"]
            endings.update(ended=1, no_alphanumeric=int(not any(c.isalnum() for c in s)),
                           just_newline=int(s == " \n"), has_letter=int(any(c.isalpha() for c in s)),
                           shorter=int(len(s.encode().split()) < len(val[i-1].split())-8))
        if z["status"] == "cycle":
            cycle = ys[z["entry"]:]
            if len(cycle) == 5 and all(x[1] == x[4] for x in z["trace"][z["entry"]:]):
                loops["five_frequency_steps"] += 1
                loops["no_trigger_on_lap"] += all(x[-1] == "frequency" for x in z["trace"][z["entry"]:])
                loops["entire_response_follows_frequency"] += all(x[1] == x[4] for x in z["trace"])
    assert t["free_responses"] == raw["eligible"] and t["exact"] == gen["modes"]["order"]["counts"]["exact"]
    assert t["emitted_units"] == gen["modes"]["order"]["counts"]["emitted"]
    assert endings["ended"] == raw["statuses"]["end"]
    assert loops["five_frequency_steps"] == gen["modes"]["order"]["cycles"][0]["count"]
    # Second overlap calculation: search all distinct emitted eight-unit
    # strings in training via tuple equality, without the generation trie.
    matched = set()
    for row in corpus("train"):
        sequence = [ids[w] for w in row.split(b" ")] if row else []
        for j in range(len(sequence)-7):
            piece = tuple(sequence[j:j+8])
            if piece in all_eight:
                matched.add(piece)
    assert bool(matched) == bool(gen["overlap"]["counts"]["match_8_or_more"])
    return dict(agreement=t, natural_endings=endings, first_end=first_end, dominant_loop=loops,
                evidence=evidence,
                complete_emission_matches_by_length=overlaps, longest_training_match=longest,
                unique_generated_eights=len(all_eight), matched_eights=len(matched))


def collect(root):
    out = root/"verified"
    sources = tuple(sorted({name for names in SOURCES.values() for name in names})) + ("collect.py", "README.md")
    frozen = start(out, sources)
    reports, pins = receipts(root, frozen)
    checked = check(root, reports)
    assert frozen == lock(sources)
    save(out/"results.json", dict(inputs=frozen, run_locks=pins, crosscheck=checked, measurements=reports))
    bundle = out/"wikitext2-redteam.zip"
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for n in sorted(frozen["sources"]):
            z.write(HERE/n, "redteam/"+n)
        for run, info in reports.items():
            for n in ("lock.json", "summary.json", "elapsed.json", *info.get("recordings", {})):
                z.write(root/run/n, run+"/"+n)
        z.write(out/"results.json", "redteam/results.json")
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        for name in z.namelist():
            directory, _, path = name.partition("/")
            src = root/name
            if directory == "redteam":
                src = out/path if path == "results.json" else HERE/path
            assert z.read(name) == src.read_bytes()
    with bundle.with_suffix(".zip.sha256").open("x") as f:
        print(digest(bundle)+"  "+bundle.name, file=f)
    print(checked)
    print("results", digest(out/"results.json"), "bundle", digest(bundle))


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
