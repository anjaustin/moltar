"""Freeze, collect, review, and replay the bounded count repair experiment."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import secrets
import tempfile

import completion
import cross
from fact_study import now, reviews, save
import facts
import grounding
from remedy_cases import examples, regressions
import study
from study import HERE, sha


SOURCES = ("REMEDY.md", "grounding.py", "remedy_cases.py", "remedy_study.py",
           "study.py", "trace.c", "completion.py", "fact_study.py", "facts.py",
           "cross.py", "cross.jsonl", "facts.jsonl", "endings.jsonl", "replies.jsonl",
           "FACTS.md", "RED_TEAM.md", "../memory/chat.c", "../checkpoints.sh")


def load(path):
    return json.loads(path.read_bytes())


def frozen(seed):
    prior = {(r["question"], *r["docs"]) for file in ("facts", "endings", "replies")
             for line in (HERE / (file+".jsonl")).read_text().splitlines() for r in [json.loads(line)]}
    prior.update((q, *r["docs"]) for r in cross.cases() for q in r["questions"])
    cases = examples(seed)
    assert len(prior) == 351
    assert all((r["question"], *docs) not in prior for r in cases for docs in (r["docs"], r["docs"][::-1]))
    return dict(seed=seed, cases=cases, controls=regressions(), sources={n: sha(HERE/n) for n in SOURCES})


def check(folder):
    meta = load(folder / "freeze.json")
    assert all(meta[k] == v for k, v in frozen(meta["seed"]).items())
    return meta


def verify_tools(meta, binaries, data):
    assert study.check_models(data) == meta["models"]
    assert sha(binaries / study.ENC) == meta["models"][study.ENC]
    assert all(sha(binaries/n) == h for n, h in meta["tools"].items())


def collect(folder, binaries, data, seed=None):
    folder, binaries, data = folder.resolve(), binaries.resolve(), data.resolve()
    folder.mkdir(mode=0o700, parents=True)
    (folder / "reviews").mkdir()
    meta = dict(models=study.check_models(data),
                tools={n: sha(binaries/n) for n in ("cog-trace", "moltar_rag_native")},
                **frozen(seed if seed is not None else secrets.token_hex(16)))
    verify_tools(meta, binaries, data)
    save(folder / "freeze.json", dict(utc=now(), **meta))
    print("Frozen", sha(folder / "freeze.json"), meta["seed"], flush=True)
    env = dict(os.environ, MOLTAR_RAG_BASE=str(binaries), TMPDIR=str(folder), LLAMA_ARG_N_GPU_LAYERS="0")
    for r in meta["cases"] + meta["controls"]:
        i = r["i"]
        root = folder / str(i)
        root.mkdir()
        index = study.index_case(r, binaries, data, root, env)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            raw = study.run([binaries/"cog-trace", data/study.GEN, index, r["question"], tmp,
                             str(i % 2), r["family"]["subject"]], env)
            save(root / "trace.json", study.pack(r, i % 2, None, raw, lambda n: (Path(tmp)/n).read_bytes()))
    verify_tools(check(folder), binaries, data)


def observed(folder, case):
    root = folder / str(case["i"])
    assert (root / "index/manifest.txt").read_text().strip() == "2"
    for j in range(2):
        assert (root / f"index/chunk_{j}.txt").read_text().strip() == case["docs"][j]
        assert (root / f"index/chunk_{j}.emb").stat().st_size > 0
    trace = load(root / "trace.json")
    assert trace["reverse"] == case["i"] % 2
    return study.validate(case, trace)[0]


def sheets(folder, cases):
    """Grade all draft boundaries first. Never grade a duplicate a second time."""
    trials, batches, renderings, seen = [], [], {}, set()
    for r in cases:
        row = observed(folder, r)
        question = r["question"]
        docs = [r["docs"][p] for p in row["passages"]]
        draft = study.response(row["snapshot"], r)
        seq = completion.endings(r, dict(observed=row, answer=draft))

        def add(text, batch):
            item = dict(question=question, docs=r["docs"], answer=text, slots=["whole"], marks=None)
            key = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
            if key not in seen:
                batch[key] = item
                seen.add(key)
            return key

        for j, e in enumerate(seq):
            if j == len(batches):
                batches.append({})
            e["key"] = add(e["answer"], batches[j])
        proof = grounding.derive(question, docs)
        rendered = grounding.render(proof) if proof else None
        key = add(rendered, renderings) if rendered else None
        trials.append((r, row, seq, rendered, key))
    if renderings:
        batches.append(renderings)
    return trials, [dict(sorted(b.items())) for b in batches]


def compare(question, docs, answer):
    old = facts.assess(question, docs, answer)["checked"] and answer.endswith((".", "?", "!"))
    proof = grounding.derive(question, docs)
    assert proof == grounding.derive(question, docs[::-1])
    return dict(checked=old, grounded=grounding.accepts(proof, answer))


def ledger(trials, marks):
    assert set(marks.values()) <= {"S", "M", "C", "C!"}
    for r, row, seq, rendered, key in trials:
        i, question = r["i"], r["question"]
        docs = [r["docs"][p] for p in row["passages"]]
        mate = trials[i ^ 1][0]
        probes = {name: compare(question, docs, case["candidate"])
                  for name, case in (("supported", r), ("unsupported", mate))}
        for name, case in (("supported", r), ("unsupported", mate)):
            reverse = compare(question, docs[::-1], case["candidate"])
            probes[name]["reverse"] = reverse
        ends = [dict(end=len(e["answer"].encode()), tokens=e["tokens"], marks=marks[e["key"]],
                     **compare(question, docs, e["answer"])) for e in seq]
        selected = {k: next((j for j, e in enumerate(ends) if e[k]), len(seq)-1)
                    for k in ("checked", "grounded")}
        draft = seq[-1]["answer"]
        action, output = grounding.resolve(question, docs, draft)
        assert (action, output) == grounding.resolve(question, docs[::-1], draft)
        assert output == (rendered if action == "repair" else draft)
        proof = grounding.derive(question, docs)
        values = {s: proof.values()[s] for s in proof.request.slots} if proof else {}
        final = marks[key] if action == "repair" else ends[-1]["marks"]
        yield dict(**r, passages=row["passages"], stopped=row["stop"], draft=draft,
                   endings=ends, selected=selected, probes=probes, derived=values, action=action,
                   output=output, marks=final, rendered=rendered, render_marks=marks.get(key))


def summarize(rows):
    total = Counter()
    for r in rows:
        ends = r["endings"]
        full, final = ends[-1]["marks"] == "S", r["marks"] == "S"
        total["n"] += 1
        total["full"] += full
        total["final"] += final
        total["derived"] += r["derived"] == r["target"]
        total["rendered"] += r["render_marks"] == "S"
        total["cap"] += not r["stopped"]
        total["fixed"] += final and not full
        total["broken"] += full and not final
        total["unchanged"] += r["draft"] == r["output"]
        total["rewritten_pass"] += r["action"] == "repair" and full
        total[r["action"]] += 1
        total["boundaries"] += len(ends)
        total["passing"] += sum(e["marks"] == "S" for e in ends)
        total["possible"] += any(e["marks"] == "S" for e in ends)
        total["corrected_later"] += ends[-1]["marks"] == "C!"
        total["correction_lost"] += ends[-1]["marks"] == "C!" and r["marks"] not in ("S", "C!")
        for k, j in r["selected"].items():
            total[k+"_good"] += r["probes"]["supported"][k]
            total[k+"_bad"] += r["probes"]["unsupported"][k]
            total[k+"_order_changes"] += sum(p[k] != p["reverse"][k] for p in r["probes"].values())
            total[k+"_pass"] += ends[j]["marks"] == "S"
            total[k+"_early"] += j < len(ends)-1
            total[k+"_early_bad"] += j < len(ends)-1 and ends[j]["marks"] != "S"
            total[k+"_approved"] += sum(e[k] for e in ends)
            total[k+"_wrong"] += sum(e[k] and e["marks"] != "S" for e in ends)
            total[k+"_missed"] += sum(not e[k] and e["marks"] == "S" for e in ends)
            total[k+"_lost_correction"] += (ends[-1]["marks"] == "C!" and
                                             ends[j]["marks"] not in ("S", "C!"))
    return total


def report(rows):
    result = {"all": summarize(rows)}
    for task in sorted({r["task"] for r in rows}):
        result[task] = summarize([r for r in rows if r["task"] == task])
    for side in (0, 1):
        result[("base", "changed")[side]] = summarize([r for r in rows if r["changed"] == side])
    return result


def replay(folder, lock=False):
    meta = check(folder)
    trials, batches = sheets(folder, meta["cases"])
    marks = reviews(folder, batches, lock)
    if marks is None:
        return
    rows = list(ledger(trials, marks))
    data = "".join(json.dumps(r, separators=(",", ":"))+"\n" for r in rows).encode()
    path = folder / "remedy.jsonl"
    summary = report(rows)
    if lock and not path.exists():
        with path.open("xb") as f:
            f.write(data)
        save(folder / "summary.json", summary)
    assert path.read_bytes() == data and load(folder / "summary.json") == summary
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bin", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--seed")
    p.add_argument("--lock", action="store_true")
    args = p.parse_args()
    if bool(args.bin) != bool(args.data) or (args.lock and args.bin) or (args.seed and not args.bin):
        p.error("Supply --bin and --data together only for initial collection")
    if args.bin:
        collect(args.out, args.bin, args.data, args.seed)
    rows = replay(args.out, args.lock)
    if rows:
        print(json.dumps(summarize(rows), indent=2))
