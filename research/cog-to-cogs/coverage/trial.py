"""Fresh collection for the larger checked snapshot. Do not edit trial 1."""
from collections import Counter
from pathlib import Path
import json
import shutil
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"verification"))
sys.path.insert(0, str(HERE))
from audit import turn
from cases import panel
import run as r
import phone
import score

CONTROL = r.ROOT/"build/cog-to-cogs/verification-cabins/freeze.json"
DETAIL = (0, 3, 18, 25, 38, 41, 44, 45, 91, 100, 101, 102)
original_source, original_options = r.source, r.options


def cases():
    assert r.sha(CONTROL) == "9f4bb5562678ce14d7c40ed9203fa474c4b0367ab4ee542ea32c64f8dfdc36ce"
    c = r.load(CONTROL)
    return panel(turn(bytes.fromhex(c["history"])), c["initial"])


def sources():
    data = original_source()
    for p in (HERE/"trial.py", HERE/"cases.py", HERE/"PROTOCOL.md", HERE.parent/"verification/audit.py",
              r.ROOT/"research/memory/test_chat.py", CONTROL):
        data[str(p.relative_to(r.ROOT))] = r.sha(p)
    return data


def arms(i, android):
    paths = ["stream"]
    if i in DETAIL:
        paths = ["shadow", "stream", "json"]
        paths = paths[i % 3:] + paths[:i % 3] + ["release", "cli"]
    if not android:
        paths.append("old")
    return paths


def options(case, arm, prefix):
    args = original_options(case, arm, prefix)
    if case["i"] < 32:
        args[:4] = ["-t", "3", "-c", "2048"]
    return args


def ranking(lab, index, query, width):
    text = lab/"rank-query"
    text.write_text(query)
    cmd = [lab/"bin/moltar_rag_native", "query", text, index, "native", lab/r.ENC, str(width), "--snapshot"]
    lines = sp.run(cmd, capture_output=True, check=True, env=r.environment(lab)).stdout.decode().splitlines()
    total = int(lines[0].removeprefix("MOLTAR1|"))
    assert len(lines) == 1+2*min(total, width)
    result = []
    for i in range(min(total, width)):
        rank, value, doc, n = map(int, lines[1+2*i].split("|"))
        assert rank == i+1 and 0 <= doc < total and n == len(lines[2+2*i].encode())
        assert lines[2+2*i] == (index/f"chunk_{doc}.txt").read_text().rstrip()
        result.append([doc, value])
    assert len(set(d for d, _ in result)) == len(result)
    assert result == sorted(result, key=lambda p: (-p[1], p[0]))
    return result


def prepare(lab, out):
    items = r.check(lab, out)
    env = r.environment(lab)
    first = r.load(out/"freeze.json")["build"]
    assert first["bin/moltar_rag_native"] != first["prior-ranker"]
    indexes = {}
    for c in items:
        i = c["i"]
        root = out/"inputs"/str(i)
        root.mkdir(parents=True)
        idx = root/"index"
        key = tuple(c["docs"])
        if key in indexes:
            shutil.copytree(indexes[key], idx)
        else:
            for j, doc in enumerate(key):
                text = lab/"source"
                text.write_text(doc)
                sp.run([lab/"bin/moltar_rag_native", "ingest", text, idx, "native", lab/r.ENC],
                       capture_output=True, check=True, env=env)
                assert (idx/f"chunk_{j}.txt").read_text().strip() == doc
            indexes[key] = idx
        assert int((idx/"manifest.txt").read_text()) == len(key)
        if c["history"]:
            if i < 32 and not i % 2:
                (root/"seed").write_bytes(bytes.fromhex(r.load(CONTROL)["history"]))
            else:
                sp.run([lab/"bin/fact-tool", "seed", root/"seed", *sum(c["history"], [])], check=True)
                (root/"seed.lock").unlink(missing_ok=True)
            assert turn((root/"seed").read_bytes()) == c["history"]
    r.save(out/"indexes.json", dict(utc=r.now(), freeze=r.sha(out/"freeze.json"), files=r.index_files(out)))
    print("Prepared", len(items), "cases,", len(indexes), "distinct document lists")


def ranks(lab, out):
    items = r.check(lab, out)
    for c in items:
        i = c["i"]
        path = out/f"rank-{i}.json"
        if path.exists():
            continue
        idx = out/"inputs"/str(i)/"index"
        old = ranking(lab.parent, idx, c["question"], 5)
        new = ranking(lab, idx, c["question"], 12)
        r.save(path, dict(old=old, new=new))
    assert r.index_files(out) == r.load(out/"indexes.json")["files"]


def records(out):
    meta = r.load(out/"freeze.json")
    assert meta["source"] == sources() and meta["panel"] == cases()
    assert all(meta["build"][k] == v for k, v in r.MODELS.items())
    indexes = r.load(out/"indexes.json")
    assert indexes["freeze"] == r.sha(out/"freeze.json") and indexes["files"] == r.index_files(out)
    for v in (out/"phone").glob("visit-*"):
        setup, cleanup = r.load(v/"setup.json"), r.load(v/"cleanup.json")
        assert setup["freeze"] == indexes["freeze"] and cleanup["absent"]
        assert all(cleanup["before"][k] == cleanup["after"][k] for k in ("config", "names", "identity", "links"))
        for k, h in setup["staged"].items():
            expected = indexes["files"].get(k) or meta["build"][k if k in r.MODELS else "android/bin/"+k]
            assert cleanup["removed"][k] == expected == h
    assert (out/"phone/visit-0/cleanup.json").is_file()
    for c in meta["panel"]:
        i = c["i"]
        rank = r.load(out/f"rank-{i}.json")
        assert rank["old"] == rank["new"][:5]
        for system in ("host", "phone"):
            mobile = system == "phone"
            paths = {a: r.load(out/system/f"{i}-{a}.json") for a in arms(i, mobile)}
            s = paths["stream"]
            t, final = s["trace"], s["reply"]
            draft = bytes.fromhex(t["draft"]).decode()
            assert final["passage_ids"] == [j for j, _ in rank["old"]]
            assert t["ids"][-1] == 7 and 7 not in t["ids"][:-1]
            assert len(t["prompt"]) == final["prompt_tokens"]
            assert len(t["prompt"])+len(t["ids"])-1 <= (2048 if i < 32 else 3072)
            assert 0 < t["first_ns"] <= t["native_ns"] <= s["complete_ns"]
            assert 0 < s["first_text_ns"] <= s["complete_ns"]
            assert s["events"] == [dict(type="delta", text=final["response"]), dict(type="done", result=final)]
            assert final["stored"] and final["finish_reason"] == "stop"
            v = final["verification"]
            assert v["mode"] == "strict" and v["decision"] == score.decision(v["reason"], draft == final["response"])
            assert v["passage_ids"] == [j for j in final["passage_ids"] if j in v["passage_ids"]]
            assert v["history_ids"] == [j for j in final["history_ids"] if j in v["history_ids"]]
            if i < 32:
                assert final["history_ids"] == [16 if i % 2 else i//2]
            if i in DETAIL:
                assert score.validate(c, paths, mobile) == draft
            for arm, rec in paths.items():
                assert rec["arm"] == arm and rec["i"] == i
                if mobile:
                    assert rec["state"]["Thermal Status"] == "0" and rec["state"]["BatteryLevelLow"] == "false"
                if arm == "cli":
                    continue
                ans = rec["reply"]
                assert ans["stored"] and ans["finish_reason"] == "stop" and rec["ticket_ns"] > 0
                assert all(ans[k] == final[k] for k in ("turn", "passage_ids", "history_ids", "prompt_tokens"))
                if arm == "old":
                    assert "verification" not in ans
                score.snapshot(rec, c, ans["response"])
            yield c, system, paths, draft, None


def evaluate(data, grades):
    host, phone_rows = data[::2], data[1::2]
    for block in (host, phone_rows):
        good, grades_seen, stats = [], [], []
        for c, platform, paths, draft, _ in block:
            i = c["i"]
            a = paths["stream"]["reply"]
            grade = grades[score.key(i, draft)]["grade"]
            v = a["verification"]
            evidence = (not v["history_ids"] and not v["passage_ids"] if i >= 100 else
                        v["history_ids"] == a["history_ids"] and not v["passage_ids"] if c["history"] else
                        v["passage_ids"] == a["passage_ids"] and not v["history_ids"])
            good.append(a["response"] == c["expected"] and v["reason"] == c["reason"] and evidence)
            if not good[-1]:
                print("MISS", i, a, c["expected"])
            grades_seen.append(grade)
            stats.append((grade, v["decision"]))
        print(platform, "expected", sum(good[:100]), "pairs", sum(a and b for a, b in zip(good[:100:2], good[1:100:2])),
              "draft pairs", sum(a == b == "C" for a, b in zip(grades_seen[:100:2], grades_seen[1:100:2])),
              "rejections", sum(good[100:]))
        print("panel", Counter(stats[:100]), "outside", Counter(stats[100:]))
        print("original cabin questions", Counter(stats[:32:2]), "updates", Counter(stats[1:32:2]))
        print("strict ms", score.milliseconds([x[2] for x in block[:100]], "stream"))
        print("subset JSON ms", score.milliseconds([block[i][2] for i in DETAIL], "json"))
    print("old host vs draft", sum(x[2]["old"]["reply"]["response"] == x[3] for x in host))
    earlier = r.load(CONTROL)["initial"]["rows"]
    print("prior cabin responses matched", sum(x[3] == c["off"]["response"] for x, c in zip(host[:32:2], earlier)))
    for key in ("prompt", "ids", "draft"):
        print("matched", key, sum(x[2]["stream"]["trace"][key] == y[2]["stream"]["trace"][key]
                                  for x, y in zip(host, phone_rows)))
    print("strict snapshots", sum(x[2]["stream"]["snapshot"] == y[2]["stream"]["snapshot"]
                                  for x, y in zip(host, phone_rows)))


def report(action, out):
    data = list(records(out))
    review = score.review(data)
    if action == "review":
        for k, v in review.items():
            if not v["grade"]:
                print(v["i"], k[:12], repr(v["draft"]), "|", v["target"])
        return
    grades = r.load(out/"reviews.json")
    assert grades.keys() == review.keys()
    for k, x in grades.items():
        assert x["grade"] in ("C", "U", "O") and x == dict(review[k], grade=x["grade"])
        assert not review[k]["grade"] or x["grade"] == "C"
    hashes = {str(f.relative_to(out)): r.sha(f) for f in out.rglob("*.json")}
    if action == "seal":
        r.save(out/"review.lock", dict(utc=r.now(), hashes=hashes))
        print("Sealed", r.sha(out/"review.lock"))
    else:
        assert action == "score" and hashes == r.load(out/"review.lock")["hashes"]
        evaluate(data, grades)


def main():
    action, output, *args = sys.argv[1:]
    out = Path(output).resolve()
    if not args:
        return report(action, out)
    lab = Path(args[0]).resolve()
    identity = r.identity
    r.identity = lambda x: dict(identity(x), **{"prior-ranker": r.sha(x.parent/"bin/moltar_rag_native")})
    r.arms, r.panel, r.source, r.options = arms, cases, sources, options
    if action == "phone":
        phone.collect(lab, out, args[1])
    else:
        {"freeze": r.freeze, "prepare": prepare, "host": r.host, "ranks": ranks}[action](lab, out)


if __name__ == "__main__":
    assert __debug__
    main()
