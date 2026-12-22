"""Post hoc: do the two false early approvals recur on standalone HTTP requests?

Select both errors from the locked ledger. Use ordinary retrieval on the
actual single question and the unmodified 96-token P0.5 server. Record
differences from fixed-rank, 48-token component trials without discarding them.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import completion
import cross
import cross_live
import cross_report
import facts
import live
import study


def replay(case, record):
    row = study.validate(case, record)[0]
    answer = study.response(row["snapshot"], case)
    seq = completion.endings(case, dict(observed=row, answer=answer))
    docs = [case["docs"][i] for i in row["passages"]]
    ends = []
    for e in seq:
        text = e["answer"]
        result = facts.assess(case["question"], docs, text)
        ends.append(dict(end=len(text.encode()), tokens=e["tokens"],
                         checked=result["checked"] and text.endswith((".", "?", "!"))))
    select = {p: ends.index(completion.chosen(ends, p)) for p in ("full", "checked")}
    return row, dict(**case, greedy=dict(answer=answer, endings=ends, selected=select))


def block(args):
    study_root = args.study.resolve()
    meta, trials, rows = cross_live.inputs(study_root)
    errors = cross_report.approved(rows, "checked")["errors"]
    targets = [(e["i"], cross.NAMES.index(e["question"])) for e in errors if e["early"] and e["chosen"]]
    assert targets == [(26, 2), (36, 3)]
    setup = dict(source={n: study.sha(study.HERE/n) for n in ("cross_follow.py", "cross_report.py")},
                 ledger=study.sha(study_root/"cross.jsonl"), targets=list(map(list,targets)), budget=96)
    if args.bin:
        assert study.check_models(args.data) == meta["models"]
        assert all(study.sha(args.bin/n) == h for n,h in meta["tools"].items())
        assert study.sha(args.bin/study.ENC) == meta["models"][study.ENC]
        args.out.mkdir(parents=True, mode=0o700)
        cross.save(args.out/"setup.json", dict(utc=cross.now(), trace=study.sha(args.bin/"cog-trace"), **setup))
    record = json.loads((args.out/"setup.json").read_text())
    assert all(record[k] == v for k,v in setup.items())
    results = []
    for k,(i,q) in enumerate(targets):
        r = rows[i]
        question = r["questions"][q]
        index = study_root / str(i) / "index"
        case = dict(question=question, docs=r["docs"], family=dict(subject=r["name"]), task="standalone")
        path = args.out / f"{i}-trace.json"
        if args.bin:
            with tempfile.TemporaryDirectory(dir=args.out.resolve()) as tmp:
                env = dict(os.environ, MOLTAR_RAG_BASE=str(args.bin.resolve()), TMPDIR=tmp,
                           LLAMA_ARG_N_GPU_LAYERS="0")
                raw = study.run([args.bin/"cog-trace", args.data/study.GEN, index,
                                 question, tmp, str(k), r["name"]], env)
                cross.save(path, study.pack(case,k,None,raw,lambda n:(Path(tmp)/n).read_bytes()))
        observed, expected = replay(case, json.loads(path.read_text()))
        original = trials[i,q]["observed"]
        same = observed["prompt"] == original["prompt"]
        if same:
            assert observed["ids"][:len(original["ids"])] == original["ids"]
            assert observed["top"][:len(original["top"])] == original["top"]
        result = dict(i=i, question=question, original=r["passages"], order=observed["passages"],
                      same_prompt=same, same_first_48=observed["ids"][:48] == original["ids"])
        for j in range(4):
            stream, policy = bool((j ^ k) & 2), ("full","checked")[(j ^ k) & 1]
            path = args.out / f"{i}-{j}.json"
            key = dict(i=i, arm="greedy", stream=stream, policy=policy)
            if args.bin:
                with tempfile.TemporaryDirectory(dir=args.out.resolve()) as tmp:
                    item = live.request(args,index,question,"greedy",stream,policy,Path(tmp))
                cross.save(path,dict(**key,**item))
            item = json.loads(path.read_text())
            assert all(item[n] == v for n,v in key.items())
            live.validate(item, expected, observed)
            fields = dict(response=item["reply"]["response"], accepted=item["accepted"],
                          finish=item["reply"]["finish_reason"], selected=len(item["ids"]))
            assert result.setdefault(policy, fields) == fields
        results.append(result)
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if bool(args.bin) != bool(args.data):
        parser.error("Supply --bin and --data together for collection, or neither for replay")
    print(json.dumps(block(args), indent=2))
