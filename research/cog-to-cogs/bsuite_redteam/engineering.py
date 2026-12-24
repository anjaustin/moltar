"""Check the separate application regression against its local recordings."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "verification"))
import run as trial
from pieces import prompt
from score import key, validate

ROOT = trial.ROOT / "build/cog-to-cogs/end-to-end-01a512b"
FREEZE = "fee90c965379228742e55c6c68d40cf75353716710d11ee9ecf89145aedd1b0a"
CALLS = "6dd9ee8dd91ed3f5d0bd7040bed17c9efbd6d18b14ddf8affe6ec54d94193f59"
FILES = "65952f614e7ffc089f7b835b76ef1a5eacfb7d1c82b0c79b0a48ddcff4c637d0"
REVIEWS = "34021660a9d11a3ca28abbff679a1a128aa918434688298e22ce76b8a918ae77"
# Computed from the older host archive in the current runners' case order.
HTTP = "a070502734bec6da3586905427a96731a88c1ac70fdbf016d658807e46af89cd"
MEMORY = "d781b72013ad5d398104fc7c00a023c470dcca60f3961ce69b1c1f0acb393754"


def responses(root):
    """Bind each decoded reply to its full input and expected answer. Exclude wall time."""
    files, endings = {}, Counter()
    for collection in ("evidence-redteam", "rank-comparisons"):
        modes = ["off", "shadow", "filter"]
        if collection == "evidence-redteam":
            modes.append("guarded")
        for path in (root / collection).glob("*.json"):
            assert path.is_file() and not path.is_symlink()
            rows = trial.load(path)
            for row in rows:
                for mode in modes:
                    entry = row[mode]
                    assert set(entry) == {"ns", "body"} and entry["ns"] > 0
                    row[mode] = entry["body"]
                    endings[row[mode]["finish_reason"]] += 1
            encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
            files[path.relative_to(root).as_posix()] = sha256(encoded).hexdigest()
    assert sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == HTTP
    assert endings == {"stop": 1196, "abstain": 216}
    return endings


def sessions(root):
    reports = [trial.load(root / name) for name in ("browser.json", "san-browser.json")]
    stress = [report.pop("stress") for report in reports]
    assert reports[0] == reports[1] and reports[0]["answer_hits"] == 16
    assert [a["tokens"] for a in reports[0]["long_answers"]] == [1683, 724]
    for row in stress:
        assert row["requests"] == 528 and row["turns"] == 256
        assert row["conflicts"] + row["busy"] == 272
        assert row["reused"] > 0 and row["snapshots"] == 33 and row["restart"]
    return dict(release=stress[0], sanitized=stress[1])


def reader_times(folder):
    """Recount raw intervals. The two documents contribute to both stages."""
    rows = []
    for i in (0, 1, 8, 9, 16, 17, 24, 25):
        for order in ("forward", "reverse"):
            lines = (folder / f"{i}-{order}.csv").read_text().splitlines()
            assert len(lines) == 1024
            for line in lines:
                row = tuple(map(int, line.split(",")))
                assert len(row) == 8 and min(row) >= 0
                rows.append(row)
    times = {}
    for name, columns in (("control", (0,)), ("question", (1,)), ("extract", (2, 4)),
                          ("assign", (3, 5)), ("departure", (6,)), ("decision", (7,))):
        values = [sum(row[c] for c in columns) for row in rows]
        times[name] = dict(median_ns=median(values), zero=values.count(0), n=len(rows))
    assert times == trial.load(folder / "summary.json")
    return times


def check_recordings(root):
    """Verify the original call ledger and the later inventory of all evidence."""
    assert root.is_dir() and not root.is_symlink()
    sums = root / "SHA256SUMS"
    assert not sums.is_symlink() and sums.is_file() and trial.sha(sums) == FILES
    calls, lines = sha256(), []
    for path in sorted(root.rglob("*")):
        assert not path.is_symlink()
        if path.is_dir() or path == sums:
            continue
        assert path.is_file()
        name = path.relative_to(root)
        line = f"{trial.sha(path)}  {name.as_posix()}\n".encode()
        lines.append(line)
        if name.parts[0] in ("host", "phone"):
            calls.update(line)
    assert b"".join(lines) == sums.read_bytes() and calls.hexdigest() == CALLS


def timing(row):
    trace = row["trace"]
    # POST includes parsing. The native clock includes writes, so add
    # these back when computing the part outside native computation.
    return dict(first=row["first_text_ns"], complete=row["complete_ns"],
                retrieve=trace["retrieve_ns"], read=trace["read_ns"],
                compare=trace["compare_ns"], native=trace["native_ns"],
                write=trace["write_ns"], status=row["status_ns"], ticket=row["ticket_ns"],
                residual=row["complete_ns"]-trace["native_ns"]+trace["write_ns"],
                rss_bytes=trace["rss_bytes"])


def check():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    check_recordings(ROOT)
    assert trial.sha(ROOT / "freeze.json") == FREEZE
    params = trial.load(ROOT / "freeze.json")
    assert trial.sha(ROOT / "engineering/check-paired.py") == params["script"]
    assert params["models"] == trial.MODELS and params["src"] == trial.source()
    assert params["inputs"] == trial.index_files(ROOT)
    cases = [c for c in json.loads(json.dumps(trial.panel())) if c["i"] in trial.SUBSET]
    assert len(cases) == 16 and cases == params["comparison"]
    path = trial.HERE / "answers.jsonl"
    assert trial.sha(path) == REVIEWS
    reviews = {(r["platform"], r["i"]): r for r in map(json.loads, path.read_bytes().splitlines())}
    table = trial.HERE / "pieces.tsv"
    assert trial.sha(table) == "8580c6101d6cce63698b44addb0c5410adf7cd1c85098fa8e97aa4bb4b5399ff"
    pieces = [line.split("\t") for line in table.read_text().splitlines()]
    tokens = {int(i): bytes.fromhex(data) for i, _, data in pieces}
    assert {int(i) for i, end, _ in pieces if int(end)} == {7}
    visit = ROOT / "phone/visit"
    setup, cleanup = (trial.load(visit / f"{name}.json") for name in ("setup", "cleanup"))
    assert setup["freeze"] == FREEZE and cleanup["absent"]
    assert cleanup["before"]["identity"] == ["2000", "devonn", "34"]
    for field in ("identity", "names", "config", "links"):
        assert cleanup["before"][field] == cleanup["after"][field]
    for name, digest in {**params["android"], **params["inputs"]}.items():
        assert cleanup["removed"][name] == digest

    def collect(system):
        records = []
        folder = ROOT / system
        for case in cases:
            i = case["i"]
            arms = params["arms"][str(i)]
            assert arms == trial.arms(i, True)
            if system == "host":
                arms = arms+["off"]
            rows = {arm: trial.load(folder / f"{i}-{arm}.json") for arm in arms}
            draft = validate(case, rows, system == "phone")
            for arm in ("shadow", "stream", "json"):
                trace = rows[arm]["trace"]
                assert trace["prompt"][0] == 1
                expected = prompt(case, rows[arm]["reply"])
                assert b"".join(tokens[n] for n in trace["prompt"][1:]) == expected
                assert b"".join(tokens[n] for n in trace["ids"][:-1]) == draft.encode()
            stream = rows["stream"]
            reply = stream["reply"]
            assert (reply["response"], reply["verification"]["reason"]) == (
                case["expected"], case["reason"])
            old = reviews[system, i]
            assert draft == old["draft"] and key(i, draft) == old["key"]
            assert stream["trace"]["ids"] == old["selections"]
            assert reply["response"] == old["delivered"] and reply["verification"] == old["check"]
            assert reply["history_ids"] == old["history"] and reply["passage_ids"] == old["passages"]
            assert sha256(bytes.fromhex(stream["snapshot"])).hexdigest() == old["snapshot"]
            records.append(rows)
        assert len(list(folder.glob("*.json"))) == sum(map(len, records))
        return records

    hosts, phones = collect("host"), collect("phone")
    evidence = ROOT / "engineering"
    assert trial.sha(evidence / "memory-comparison-retry.json") == MEMORY
    summary = dict(historical_http=responses(evidence), stress=sessions(evidence),
                   reader={name: reader_times(evidence / name)
                           for name in ("reader-clock", "reader-clock-raw")})
    for system, group in (("host", hosts), ("phone", phones)):
        decisions = Counter(row["stream"]["reply"]["verification"]["decision"] for row in group)
        grades = Counter(reviews[system, c["i"]]["grade"] for c in cases)
        summary[system] = dict(decisions=decisions, draft_grades=grades, runs=sum(map(len, group)))
        for arm in ("shadow", "stream", "json"):
            times = [timing(row[arm]) for row in group]
            summary[system][arm] = {k: median(t[k] for t in times) for k in times[0]}
    summary["same"] = {k: sum(a["stream"]["trace"][k] == b["stream"]["trace"][k]
                              for a, b in zip(hosts, phones)) for k in ("prompt", "ids", "draft")}
    for field in ("reply", "snapshot"):
        summary["same"][field] = sum(a["stream"][field] == b["stream"][field]
                                     for a, b in zip(hosts, phones))
    assert summary["same"] == dict(prompt=16, ids=15, draft=15, reply=16, snapshot=16)
    return summary


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
