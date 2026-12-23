"""Offline checks of the coverage experiment. Does not import the collector."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2]/"build/cog-to-cogs/coverage"
sys.path.insert(0, str(HERE.parent/"verification"))
from audit import read, turn
from pieces import prompt

FROZEN = "b5086448aedd76d3ed502b197c52143d08ffd91d183db159cda3ef5861fc40a3"
REVIEW = "4993799e7d6fe83cc5edb14d68c2bcb3204fb61acb0c89f38cd238f251569beb"
LEDGERS = {
    "cases.jsonl": "5d5297ac52cca9488d9b7b42439560881a627c7da0bfabf42cb7110357a1cc3a",
    "answers.jsonl": "205a7dd22fb8742bb6a258f342990f1d4d54a1ccf001c4fa7aef5549c13a5268",
    "pieces.tsv": "74f46ce19bb02f24437bba3210e0d94c03122270209e97d43ac6a680f6a83d12",
}


def h(data):
    return sha256(data).hexdigest()


def ledgers(root=HERE):
    for name, digest in LEDGERS.items():
        assert h((root/name).read_bytes()) == digest, name
    return [list(map(json.loads, (root/name).read_bytes().splitlines()))
            for name in ("cases.jsonl", "answers.jsonl")]


def inventory(c):
    """Read quantities back from the original English; enumerate possible set regions."""
    unit, site, group = re.fullmatch(
        r"How many (\w+) does the (\w+) have, and how many are (\w+)\?", c["question"]).groups()
    text = " ".join(c["docs"])
    numbers = list(map(int, re.findall(r"\d+", text)))
    if "both counts are obsolete" in text:
        assert f"Correction for the {site}:" in text and text.endswith(f"that are {group}.")
        assert f"{group} {unit} and " in text and f"light {unit}." in text
        _, _, total, part = numbers
        assert 0 <= part <= total
    else:
        assert f"The {group} and light groups cover all {unit} at the {site}." in text

        def value(pattern):
            match = re.search(pattern, text)
            return int(match[1]) if match else None

        total = value(rf"The {site} has (\d+) {unit} in total")
        part = value(rf"(\d+) {group} {unit}")
        light = value(rf"(\d+) light {unit}")
        overlap = value(r"Exactly (\d+) belong to both groups")
        assert light is not None and (total is not None or part is not None)
        # Partition the light items between common and light-only. The
        # number outside light must be in the requested group.
        possible = set()
        for common in range(light+1):
            if overlap is not None and common != overlap:
                continue
            for outside in range(max(numbers)+1):
                if total is not None and light+outside != total:
                    continue
                if part is not None and common+outside != part:
                    continue
                possible.add((light+outside, common+outside))
        if possible:
            (total, part), = possible
        else:
            assert part is not None and total is not None and total > light+part
            total = None
    first = (f"The reports conflict about the total number of {unit}." if total is None else
             f"The {site} has {total} {unit} in total.")
    assert c["reason"] == ("conflict" if total is None else "supported")
    assert c["expected"] == first+f" The {site} has {part} {group} {unit}."


def receipts():
    plan = read(RAW/"freeze.json")
    indexes = read(RAW/"indexes.json")
    assert indexes["freeze"] == FROZEN == h((RAW/"freeze.json").read_bytes())
    assert h((RAW/"indexes.json").read_bytes()) == "04eb7ed221d421b699b14e4f8f66cf01aa5538b133347ab61e95183c3410c297"
    assert indexes["files"] == {str(p.relative_to(RAW)): h(p.read_bytes())
                                for p in (RAW/"inputs").rglob("*") if p.is_file()}
    visit, = (RAW/"phone").glob("visit-*")
    setup, cleanup = read(visit/"setup.json"), read(visit/"cleanup.json")
    assert setup["freeze"] == FROZEN and cleanup["absent"] and not (visit/"owner.json").exists()
    assert cleanup["before"]["identity"] == ["2000", "devonn", "34"]
    for key in ("config", "identity", "names", "links"):
        assert cleanup["before"][key] == cleanup["after"][key]
    staged = dict(indexes["files"])
    for name, digest in plan["build"].items():
        if name.startswith("android/bin/") or name.endswith(".gguf"):
            staged[Path(name).name] = digest
    assert setup["staged"] == staged
    assert all(cleanup["removed"][name] == digest for name, digest in staged.items())
    temperatures = []
    for path in (RAW/"phone").glob("*.json"):
        x = read(path)
        state = x["state"]
        assert state["Thermal Status"] == "0" and state["BatteryLevelLow"] == "false"
        assert cleanup["removed"][path.stem+".v3"] == h(bytes.fromhex(x["snapshot"]))
        temperatures.append(int(state["temperature"]))
    assert len(temperatures) == 164 and len(staged) == 1593 and len(cleanup["removed"]) == 2086
    print(len(staged), "staged,", len(cleanup["removed"]), "removed; battery temperature, tenths of °C:",
          min(temperatures), max(temperatures))


def subset():
    for system in ("host", "phone"):
        base = RAW/system
        ids = sorted(int(x.name.split("-")[0]) for x in base.glob("*-json.json"))
        assert ids == [0, 3, 18, 25, 38, 41, 44, 45, 91, 100, 101, 102]
        data = {}
        for arm in ("shadow", "stream", "json"):
            data[arm] = rows = [read(base/f"{i}-{arm}.json") for i in ids]
            assert all(0 < x["first_text_ns"] <= x["complete_ns"] for x in rows)
            print(system, arm, "subset ns", {k: median(x[k] for x in rows)
                                             for k in ("first_text_ns", "complete_ns", "ticket_ns")},
                  {k: median(x["trace"][k] for x in rows) for k in ("native_ns", "retrieve_ns")},
                  "residual", median(x["complete_ns"]-x["trace"]["native_ns"]+x["trace"]["write_ns"]
                                     for x in rows))
        print("paired strict minus shadow ns", {key: median(a[key]-b[key] for a, b in
              zip(data["stream"], data["shadow"])) for key in ("first_text_ns", "complete_ns")})
        print("strict later", {key: sum(a[key] > b[key] for a, b in zip(data["stream"], data["shadow"]))
                               for key in ("first_text_ns", "complete_ns")})


def check_text(binary=None, model=None):
    plan = read(RAW/"freeze.json")
    assert h((RAW/"freeze.json").read_bytes()) == FROZEN
    keys = set()
    records = []
    for system in ("phone", "host"):
        for path in (RAW/system).glob("*.json"):
            row = read(path)
            if "trace" not in row:
                continue
            c = plan["panel"][row["i"]]
            t = row["trace"]
            assert row["reused"] and row["status_ns"] > 0 and row["ticket_ns"] > 0
            assert 0 < row["headers_ns"] <= row["http_ns"] <= row["complete_ns"]
            assert t["reply_bytes"] == 66176 and t["rss_bytes"] > 0
            if row["arm"] == "json":
                assert not row["events"] and not t["first_ns"] and not t["write_ns"]
                assert row["first_text_ns"] == row["complete_ns"]
            else:
                assert row["headers_ns"] <= row["delta_ns"][0] <= row["first_text_ns"] <= row["http_ns"]
                assert 0 < t["first_ns"] <= t["native_ns"] and row["delta_ns"] == sorted(row["delta_ns"])
            records.append((t, prompt(c, row["reply"])))
            keys.update(t["prompt"]+t["ids"])
    assert len(records) == 280
    table = HERE/"pieces.tsv"
    if binary:
        assert h(Path(model).read_bytes()) == plan["build"]["LFM2-350M-Q4_0.gguf"]
        p = sp.run([binary, model], input=" ".join(map(str, sorted(keys))).encode(),
                   capture_output=True, check=True)
        with table.open("xb") as f:
            f.write(p.stdout.replace(b" ", b"\t"))
    words = {}
    for line in table.read_text().splitlines():
        token, end, text = line.split("\t")
        assert int(end) == (int(token) == 7)
        words[int(token)] = bytes.fromhex(text)
    assert words.keys() == keys
    for t, expected in records:
        assert t["prompt"][0] == 1 and t["ids"].count(7) == 1 and t["ids"][-1] == 7
        assert b"".join(words[i] for i in t["prompt"][1:]) == expected
        assert b"".join(words[i] for i in t["ids"][:-1]).hex() == t["draft"]
    print(len(words), "pieces checked in", len(records), "exact prompts and drafts")
    for c in plan["panel"]:
        i = c["i"]
        host, phone = (read(RAW/system/f"{i}-stream.json")["trace"] for system in ("host", "phone"))
        assert host["prompt"] == phone["prompt"]
        if host["ids"] != phone["ids"]:
            j = next(j for j, (a, b) in enumerate(zip(host["ids"], phone["ids"])) if a != b)
            print("first different sample", i, j+1, words[host["ids"][j]], words[phone["ids"][j]])


def compact():
    assert h((RAW/"freeze.json").read_bytes()) == FROZEN
    assert h((RAW/"review.lock").read_bytes()) == REVIEW
    cases = read(RAW/"freeze.json")["panel"]
    assert {str(f.relative_to(RAW)): h(f.read_bytes()) for f in RAW.rglob("*.json")} == read(RAW/"review.lock")["hashes"]
    grades = read(RAW/"reviews.json")
    assert len(grades) == 119
    used = set()
    for c in cases:
        i = c["i"]
        folder = RAW/"inputs"/str(i)
        if c["history"]:
            assert turn((folder/"seed").read_bytes()) == c["history"]
        for j, doc in enumerate(c["docs"]):
            assert (folder/f"index/chunk_{j}.txt").read_text() == doc
        rank = read(RAW/f"rank-{i}.json")
        assert rank["old"] == rank["new"][:5]
        record = dict(i=i, rank=rank["new"])
        for system in ("host", "phone"):
            base = RAW/system
            s = read(base/f"{i}-stream.json")
            result = s["reply"]
            t = s["trace"]
            answer = result["response"]
            assert s["events"] == [{"type": "delta", "text": answer}, {"type": "done", "result": result}]
            assert result["stored"] and result["finish_reason"] == "stop"
            assert turn(bytes.fromhex(s["snapshot"])) == c["history"]+[[c["question"], answer]]
            assert len(s["delta_ns"]) == 1 and 0 < s["headers_ns"] <= s["delta_ns"][0] <= s["first_text_ns"]
            assert s["first_text_ns"] <= s["http_ns"] <= s["complete_ns"]
            draft = bytes.fromhex(t["draft"]).decode()
            key = h(f"{i}\0{draft}".encode())
            used.add(key)
            review = grades[key]
            assert review["draft"] == draft and review["i"] == i and review["target"] == c["target"]
            if system == "host":
                old = read(base/f"{i}-old.json")
                assert old["reply"]["response"] == draft and "verification" not in old["reply"]
                assert turn(bytes.fromhex(old["snapshot"])) == c["history"]+[[c["question"], draft]]
                assert dict(old["reply"], response=answer, verification=result["verification"]) == result
            json_time = None
            if (base/f"{i}-json.json").exists():
                for arm in ("json", "release", "cli", "shadow"):
                    other = read(base/f"{i}-{arm}.json")
                    if arm == "shadow":
                        assert other["reply"]["response"] == draft
                        assert turn(bytes.fromhex(other["snapshot"]))[-1] == [c["question"], draft]
                    else:
                        assert other["snapshot"] == s["snapshot"]
                        if arm == "cli":
                            assert other["stdout"] == answer+"\n" and other["verification"] == result["verification"]
                        else:
                            assert other["reply"] == result
                    if arm == "json":
                        json_time = other["complete_ns"]
                    if "trace" in other:
                        assert all(t[k] == other["trace"][k] for k in ("ids", "prompt", "draft"))
            record[system] = dict(draft=draft, grade=review["grade"], key=key, reply=result,
                                  first=s["first_text_ns"], complete=s["complete_ns"], json=json_time,
                                  native=t["native_ns"], writes=t["write_ns"], retrieve=t["retrieve_ns"],
                                  read=t["read_ns"], compare=t["compare_ns"], rss=t["rss_bytes"],
                                  ids=t["ids"], snapshot=h(bytes.fromhex(s["snapshot"])))
        yield record
    assert used == grades.keys()


def check(cases, rows):
    assert len(cases) == len(rows) == 116
    for i, (c, row) in enumerate(zip(cases, rows)):
        assert row["i"] == c["i"] == i
        if i < 100:
            assert c["question"] == cases[i ^ 1]["question"] and c["expected"] != cases[i ^ 1]["expected"]
            if 40 <= i < 80:
                inventory(c)
            else:
                user = c["history"][16 if i < 32 and i % 2 else i//2 if i < 32 else 0][0]
                if i < 32:
                    name = c["question"].split()[3]
                    assert user.removeprefix("Update: ") == f"{name} is staying in the {c['expected']} cabin."
                else:
                    assert user == c["expected"]
                assert c["reason"] == "supported"
        ranking = row["rank"]
        assert len(ranking) == min(12, len(c["docs"]))
        assert ranking == sorted(ranking, key=lambda p: (-p[1], p[0]))
        ids = [j for j, _ in ranking]
        assert len(set(ids)) == len(ids) and set(ids) <= set(range(len(c["docs"])))
        assert row["host"]["snapshot"] == row["phone"]["snapshot"]
        assert row["host"]["reply"] == row["phone"]["reply"]
        if row["host"]["draft"] == row["phone"]["draft"]:
            assert row["host"]["grade"] == row["phone"]["grade"]
        for system in ("host", "phone"):
            x = row[system]
            assert x["key"] == h(f"{i}\0{x['draft']}".encode()) and x["grade"] in ("C", "U", "O")
            assert x["ids"][-1] == 7 and 7 not in x["ids"][:-1]
            assert 0 < x["first"] <= x["complete"] and 0 < x["native"] <= x["complete"]
            assert x["rss"] > 0 and all(x[k] >= 0 for k in ("writes", "retrieve", "read", "compare"))
            assert 0 < x["writes"]+x["retrieve"]+x["read"]+x["compare"] <= x["native"]
            a = x["reply"]
            assert a["response"] == c["expected"] and a["passage_ids"] == ids[:5]
            assert a["passages"] == len(ids[:5]) and len(a["history_ids"]) == a["history_turns"]
            assert a["stored"] and a["finish_reason"] == "stop" and a["turn"] == len(c["history"])+1
            v = a["verification"]
            assert v["mode"] == "strict" and v["reason"] == c["reason"]
            if i < 100:
                want = [16 if i % 2 else i//2] if i < 32 else [0] if c["history"] else []
                assert v["history_ids"] == a["history_ids"] == want
                assert v["passage_ids"] == ([] if want else ids[:5])
                if c["reason"] == "conflict":
                    assert v["decision"] == "qualify"
                elif x["draft"] == a["response"]:
                    assert v["decision"] == "keep" and x["grade"] == "C"
                else:
                    assert v["decision"] == "replace"
            else:
                assert v["decision"] == "defer" and not v["passage_ids"] and not v["history_ids"]
    print("ranked entries: top five", sum(len(r["rank"][:5]) for r in rows),
          "inspected", sum(len(r["rank"]) for r in rows))
    for platform in ("host", "phone"):
        data = [r[platform] for r in rows]
        assert sum(x["json"] is not None for x in data) == 12
        print(platform, "checked 100 answers, 50 pairs, 16 refusals")
        print("natural pairs", sum(x["grade"] == y["grade"] == "C"
                                   for x, y in zip(data[:100:2], data[1:100:2])))
        print("decisions", Counter((x["grade"], x["reply"]["verification"]["decision"]) for x in data[:100]))
        print("outside", Counter(x["grade"] for x in data[100:]))
        print("families", {family: dict(Counter(x["grade"] for x, c in zip(data, cases)
                                               if c["family"] == family))
                           for family in sorted({c["family"] for c in cases})})
        for a, b in ((0, 32), (32, 40), (40, 80), (80, 100), (100, 116)):
            group = data[a:b]
            print(a, b, Counter(x["grade"] for x in group), "median draft length",
                  median(len(x["ids"])-1 for x in group), "median completion ns",
                  median(x["complete"] for x in group))
        print("strict medians ns and bytes", {k: median(x[k] for x in data[:100])
              for k in ("first", "complete", "native", "retrieve", "read", "compare", "writes", "rss")})
        print("maximum server RSS", max(x["rss"] for x in data[:100]))
        print("residual", median(x["complete"]-x["native"]+x["writes"] for x in data[:100]),
              "subset JSON", median(x["json"] for x in data if x["json"] is not None))
    print("cross-device matches", {k: sum(row["host"][k] == row["phone"][k] for row in rows)
                                   for k in ("draft", "ids", "snapshot", "reply")})


if __name__ == "__main__":
    assert __debug__
    if len(sys.argv) == 4 and sys.argv[1] == "pieces":
        check_text(*sys.argv[2:])
        sys.exit(0)
    assert sys.argv[1:] in ([], ["raw"], ["write"])
    if sys.argv[1:] == ["write"]:
        rows = list(compact())
        for name, data in (("cases", read(RAW/"freeze.json")["panel"]), ("answers", rows)):
            with (HERE/(name+".jsonl")).open("x") as f:
                for x in data:
                    print(json.dumps(x, separators=(",", ":")), file=f)
    cases, rows = ledgers()
    if sys.argv[1:] == ["raw"]:
        assert rows == list(compact()) and cases == read(RAW/"freeze.json")["panel"]
        receipts()
        check_text()
        subset()
    check(cases, rows)
