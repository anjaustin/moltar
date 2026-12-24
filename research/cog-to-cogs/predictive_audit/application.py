"""Recheck the local c4202c2 engineering recordings without running inference."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bsuite_redteam"))
import engineering as prior

trial = prior.trial
BASE = trial.ROOT / "build/cog-to-cogs/state-redteam-c4202c2"
BUILD = "2820f17d7ea7a13b5c5009d40e44176658b9c289456323ab6b7ea381787f79f2"
FREEZE = "3a758a6b242fcfe5ae36224cc8a24c9464dfde6817f2c11c0e2e246328c55c66"
PAIRED = "06cc33520b2c27f9f139db28f683fb6040643c002b79abd2fc89872625177376"


def inventory(root, manifest, digest):
    assert root.is_dir() and not root.is_symlink()
    assert manifest.is_file() and not manifest.is_symlink() and trial.sha(manifest) == digest
    lines = []
    for path in sorted(root.rglob("*")):
        assert not path.is_symlink()
        if path.is_dir() or path == manifest:
            continue
        assert path.is_file()
        lines.append(f"{trial.sha(path)}  {path.relative_to(root).as_posix()}\n")
    assert "".join(lines).encode() == manifest.read_bytes()


def stable(row):
    """Keep every content field, including event boundaries, ranks, IDs and V3 bytes."""
    fields = dict(row)
    for key in ("complete_ns", "delta_ns", "first_text_ns", "headers_ns", "http_ns",
                "status_ns", "ticket_ns", "state"):
        fields.pop(key, None)
    if "trace" in fields:
        trace = fields["trace"].copy()
        for key in ("compare_ns", "first_ns", "native_ns", "read_ns", "retrieve_ns",
                    "rss_bytes", "write_ns"):
            del trace[key]
        fields["trace"] = trace
    return fields


def cleanup(folder, expected):
    visit = trial.load(folder / "cleanup.json")
    assert visit["absent"] and visit["before"]["identity"] == ["2000", "devonn", "34"]
    for key in ("identity", "names", "config", "links"):
        assert visit["before"][key] == visit["after"][key]
    for name, digest in expected.items():
        assert visit["removed"][name] == digest
    return len(visit["removed"])


def paired():
    folder = BASE / "paired"
    inventory(folder, BASE / "paired.sha256", PAIRED)
    assert trial.sha(folder / "freeze.json") == FREEZE
    params = trial.load(folder / "freeze.json")
    assert trial.sha(BASE / "native/check-paired.py") == params["script"]
    assert params["inputs"] == trial.index_files(folder)
    # Validate the earlier ledger including its case-specific draft judgments
    # and token decodes, then require identical new content for each call.
    reference = prior.check()
    original = trial.load(prior.ROOT / "freeze.json")
    for field in ("models", "src", "comparison", "inputs", "helper", "arms"):
        assert params[field] == original[field]
    visit = folder / "phone/visit"
    assert trial.load(visit / "setup.json")["freeze"] == FREEZE
    staged = {**params["android"], **params["inputs"]}
    assert len(staged) == 116 and cleanup(visit, staged) == 357
    results = {}
    for system in ("host", "phone"):
        times = {k: [] for k in ("shadow", "stream", "json")}
        runs = 0
        for case in params["comparison"]:
            i = case["i"]
            arms = params["arms"][str(i)] + (["off"] if system == "host" else [])
            rows = {}
            for arm in arms:
                name = Path(system) / f"{i}-{arm}.json"
                row = rows[arm] = trial.load(folder / name)
                assert stable(row) == stable(trial.load(prior.ROOT / name)), name
                if arm in times:
                    times[arm].append(prior.timing(row))
                runs += 1
            prior.validate(case, rows, system == "phone")
            reply = rows["stream"]["reply"]
            assert (reply["response"], reply["verification"]["reason"]) == (
                case["expected"], case["reason"])
        assert runs == reference[system]["runs"]
        results[system] = dict(runs=runs, decisions=reference[system]["decisions"],
                               draft_grades=reference[system]["draft_grades"])
        for arm, records in times.items():
            assert len(records) == 16
            results[system][arm] = {k: median(r[k] for r in records) for k in records[0]}
    results["same"] = reference["same"]
    return results


def ranks(data):
    assert data["gguf_sha256"] == trial.MODELS[trial.ENC]
    return {key: [(r["question"], r["target"], r["top"], r["scores"]) for r in data[key]["results"]]
            for key in ("initial", "followup", "fresh")}


def clients():
    native = BASE / "native"
    assert trial.sha(native / "freeze.json") == BUILD
    frozen = trial.load(native / "freeze.json")
    assert len(frozen) == 68
    for file in ("check-paired.py", "e2e.py"):
        assert trial.sha(native / file) == frozen[file]
    for file, digest in trial.load(BASE / "paired/freeze.json")["android"].items():
        assert frozen[file if file in trial.MODELS else "android34/bin/" + file] == digest
    reference = prior.ROOT / "engineering"
    expected = ranks(trial.load(reference / "san-ranker.json"))
    for key, (count, first) in {"initial": (20, 17), "followup": (32, 30), "fresh": (8, 8)}.items():
        rows = expected[key]
        assert len(rows) == count and sum(top[0] in target for _, target, top, _ in rows) == first
        assert all(len(top) == len(scores) == 5 and set(target).intersection(top)
                   for _, target, top, scores in rows)
    baseline = trial.load(reference / "browser.json")
    del baseline["stress"]
    stress = {}
    for name in ("host", "sanhost"):
        browser = trial.load(native / f"{name}-browser.json")
        record = stress[name] = browser.pop("stress")
        assert browser == baseline
        assert record["requests"] == 528 and record["turns"] == 256
        assert record["conflicts"] + record["busy"] == 272
        assert record["reused"] > 0 and record["snapshots"] == 33 and record["restart"]
        assert ranks(trial.load(native / f"{name}-rank.json")) == expected
        text = (native / f"{name}-model.log").read_text()
        assert "PASS: CPU query and document embeddings match" in text
        chat, end = json.JSONDecoder().raw_decode(text, text.index("\n{\n")+1)
        assert chat == {k: v for k, v in browser.items() if k != "browser"}
        assert ranks(json.loads(text[end:])) == expected
    return stress


def check():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    clock = BASE / "mobile/clock"
    assert cleanup(clock, {"clock": "fdf6e2d7f376ee27c6b6b907dd5e1ce08a308e5778e0fa9d91922bb1a0434811"}) == 1
    jobs = trial.load(clock / "replay.json")
    assert jobs == trial.load(prior.ROOT / "engineering/android-replay.json")
    assert len(jobs) == 42 and sum(row[2] for row in jobs) == 1526448
    evidence = BASE / "evidence"
    assert trial.sha(evidence / "memory.json") == prior.MEMORY
    policies = trial.load(evidence / "policy-replay.json")
    assert policies["policy"] == {"filter": 274, "guarded": 274, "truncated_duplicates": 6}
    memory = trial.load(evidence / "memory.json")["rows"]
    for mode in ("no_rag", "off", "guarded"):
        assert policies["memory"][mode] == dict(
            recalled=sum(r[mode]["history"] == [r["history_id"]] for r in memory),
            target_mentions=sum(r["target"].casefold() in r[mode]["response"].casefold() for r in memory))
    assert policies["memory"]["same_bypass_replies"] == sum(
        r["off"]["response"] == r["guarded"]["response"] for r in memory)
    reader = BASE / "reader"
    assert (reader / "verified-orders.json").read_bytes() == (reader / "san-reader-orders.json").read_bytes()
    cases = trial.load(reader / "verified-orders.json")
    assert [(r["i"], r["forward"], r["reverse"]) for r in cases] == [
        (r["i"], r["forward"], r["reverse"])
        for r in trial.load(prior.ROOT / "engineering/standalone-116.json")]
    def answer(v):
        return v["reason"], v["text"]
    assert all(answer(r["documents"]) == answer(r["forward"]) for r in cases)
    changed = [r["i"] for r in cases if answer(r["history"]) != answer(r["forward"])]
    assert changed == [90, 91, 94, 95]
    assert all(cases[i]["history"]["reason"] == "conflict" for i in changed)
    bus = trial.load(reader / "release.log")
    assert bus == trial.load(reader / "san.log")
    return dict(paired=paired(), stress=clients(), historical_http=prior.responses(evidence),
                evidence=policies, assignment=bus,
                history_changes=changed, reader={name: prior.reader_times(reader / name)
                                                 for name in ("clock", "clock-raw")})


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True, indent=2))
