"""Collect and audit the natural-completion study. See NATURAL.md."""
import argparse
from collections import Counter
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time
import zipfile

from fact_study import now, reviews, save
import grounding
import remedy_live
from remedy_study import load
import study
from study import HERE, ENC, GEN, sha
import wording


ARCHIVE = "5f900d529866394e4d2ccf9730935e4cd939a21faacd79ffa3b9adaf960c209f"
TOOLS = ("cog-natural", "moltar-agent", "moltar-server", "moltar_rag_native")
SOURCES = ("NATURAL.md", "natural.py", "natural.c", "natural_pairs.jsonl", "remedy.jsonl",
           "grounding.py", "wording.py", "remedy_live.py", "remedy_worker.py", "study.py",
           "fact_study.py", "remedy_study.py", "transport.py", "../checkpoints.sh",
           "../memory/bench_http.py", "../memory/moltar-agent.c", "../memory/moltar-server.c",
           "../memory/chat.c", "../memory/chat.h", "../memory/group_count.h",
           "../memory/http_stream.h", "../memory/session.c", "../memory/session.h",
           "../memory/prompt_builder.h", "../memory/Makefile", "../memory/rag_worker.c",
           "../memory/rag_client.h", "../colbert/native_encoder.h", "../colbert/moltar_rag.c")
FIELDS = ("ids", "prompt", "prompt_hex", "passages", "stop", "draft_hex", "ends")


def pairs():
    rows = []
    prior = {(r["question"], *sorted(r["docs"])) for name in ("remedy", "replies", "endings", "facts")
             for line in (HERE/(name+".jsonl")).read_bytes().splitlines() for r in [json.loads(line)]}
    for line in (HERE/"cross.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        prior.update((q, *sorted(r["docs"])) for q in r["questions"])
    for j, line in enumerate((HERE/"natural_pairs.jsonl").read_bytes().splitlines()):
        group, q, fixed, a, b, x, y = json.loads(line)
        assert len({fixed, a, b}) == 3 and (x == y) == (group == "irrelevant")
        for doc, target in ((a, x), (b, y)):
            docs = [fixed, doc] if j % 2 == 0 else [doc, fixed]
            assert (q, *sorted(docs)) not in prior
            rows.append(dict(i=len(rows), group=group, question=q, docs=docs, target=target))
    assert len({r["question"] for r in rows}) == 50
    assert Counter(r["group"] for r in rows) == dict.fromkeys(
        ("counts", "irrelevant", "change", "compose", "uncertainty"), 20)
    return rows


def long_cases():
    labels = "\n".join(f"Locker {i:03d}: closed" for i in range(1, 121))
    questions = [
        "Write a detailed 2,000 word essay about the geography and environment of Antarctica. Include at least 20 paragraphs.",
        "Describe the process of photosynthesis in great detail, including the structure and functions of the photosystems. Give an exhaustive answer.",
        "Copy the following register verbatim. Include all lines in order, without commentary or formatting:\n"+labels]
    return [dict(i=i, question=q, docs=[], target=labels if i == 2 else None) for i, q in enumerate(questions)]


def historical(archive):
    assert sha(archive) == ARCHIVE
    prefix = "moltar-remedy/build/cog-to-cogs/remedy/study/"
    with zipfile.ZipFile(archive) as src:
        meta = json.loads(src.read(prefix+"freeze.json"))
        assert src.read(prefix+"remedy.jsonl") == (HERE/"remedy.jsonl").read_bytes()
        cases = meta["cases"] + meta["controls"]
        expected = []
        for c in cases:
            trace = json.loads(src.read(prefix+str(c["i"])+"/trace.json"))
            raw = study.validate(c, trace)[0]
            expected.append({k: raw[k] for k in ("ids", "stop", "snapshot", "prompt", "prompt_hex", "passages")})
    assert len(expected) == 104
    return dict(archive=ARCHIVE, cases=cases, expected=expected)


def schedule(group, i):
    # A separate pass for the logit scan, never included in latency summaries.
    yield "inspect", bool(i % 2), False
    if group == "mixed":
        yield "stock", not i % 2, False
        for j in range(4):
            cell = (i ^ j) & 3
            yield str(cell), bool(cell & 2), bool(cell & 1)
    else:
        yield "plain", not i % 2, False
        if group == "long":
            yield "other", bool(i % 2), False


def source_hashes():
    return {f: sha(HERE/f) for f in SOURCES + ("replies.jsonl", "endings.jsonl", "facts.jsonl", "cross.jsonl")}


def fingerprints(binaries, data):
    models = study.check_models(data)
    assert sha(binaries/ENC) == models[ENC]
    return dict(models=models, tools={n: sha(binaries/n) for n in TOOLS})


def freeze(out, archive, binaries, data):
    out.mkdir(mode=0o700, parents=True)
    (out/"reviews").mkdir()
    old = historical(archive)
    save(out/"previous.json", old)
    cases = dict(mixed=pairs(), old=old["cases"], long=long_cases())
    order = {g: [list(schedule(g, c["i"])) for c in rows] for g, rows in cases.items()}
    runtime = subprocess.check_output(["git", "-C", HERE.parent/"llama.cpp", "rev-parse", "HEAD"],
                                      text=True).strip()
    assert runtime == "2cce9fddb7064da34bf69a8539cebd8032713011"
    save(out/"freeze.json", dict(utc=now(), cases=cases, order=order, sources=source_hashes(),
                                previous=sha(out/"previous.json"), runtime=runtime, host=platform.platform(),
                                python=sys.version, **fingerprints(binaries, data)))
    print("Frozen", sha(out/"freeze.json"), flush=True)


def connect(port, question, stream, chunks, fault=False):
    lines = []

    class Capture(http.client.HTTPResponse):
        def readline(self, *args, **kwargs):
            line = super().readline(*args, **kwargs)
            lines.append(line)
            return line

    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=180)) as conn:
        conn.response_class = Capture
        measure = remedy_live.measure
        before = measure(conn, None, keep=True)["reply"]
        assert before["memory"] and before["turns"] == 0 and before["rag_chunks"] == chunks
        try:
            row = measure(conn, None, question, stream=stream, keep=True, ticket=True)
        except RuntimeError as exc:
            if not fault:
                raise
            status, body = exc.args[0]
            row = dict(http_error=status, body=json.loads(body))
        after = measure(conn, None, keep=True)
        assert fault or after["reused"]
        row.update(status_ns=after["complete_ns"], turns=after["reply"]["turns"],
                   events=[json.loads(line) for line in lines])
        return row


def request(binary, opts, env, c, path, name, stream, review, fault=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    stats = {}
    with tempfile.TemporaryDirectory(dir=path) as tmp, remedy_live.worker(review, stats, fault) as fd:
        session = Path(tmp)/"turn.v3"
        cmd = [binary, *opts, "--session", session, "-p", str(port)]
        env = dict(env, TMPDIR=tmp)
        if fd is not None:
            env["COG_REVIEW_FD"] = str(fd)
        if name == "inspect":
            env["COG_INSPECT"] = "1"
        with tempfile.TemporaryFile(dir=tmp) as log:
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.PIPE, env=env,
                                  pass_fds=() if fd is None else (fd,)) as server:
                try:
                    for line in server.stderr:
                        if b"Moltar listening on http://127.0.0.1:" in line:
                            break
                    else:
                        raise RuntimeError("Server did not start")
                    row = connect(port, c["question"], stream, len(c["docs"]), fault is not None)
                finally:
                    server.terminate()
                    err = server.communicate(timeout=30)[1]
            assert server.returncode == 0 and b"runtime error:" not in err, err[-1200:]
            log.seek(0)
            if name != "stock":
                row.update(json.load(log))
        return dict(i=c["i"], stream=stream, review=review, worker=stats, **row,
                    snapshot=session.read_bytes().hex() if session.exists() else "")


def settings(binaries, root):
    env = dict(os.environ, MOLTAR_RAG_BASE=str(binaries), TMPDIR=str(root), LLAMA_ARG_N_GPU_LAYERS="0",
               UBSAN_OPTIONS="halt_on_error=1")
    for k in ("MOLTAR_TOKEN", "COG_INSPECT", "COG_REVIEW_FD"):
        env.pop(k, None)
    return env


def collect(out, binaries, data):
    meta = load(out/"freeze.json")
    assert meta["sources"] == source_hashes()
    tools = fingerprints(binaries, data)
    assert all(meta[k] == v for k, v in tools.items())
    for group, cases in meta["cases"].items():
        for c in cases:
            i = c["i"]
            root = out/group/str(i)
            root.mkdir(parents=True, exist_ok=True)
            env = settings(binaries, root)
            opts = [data/GEN, "-t", "2", "-c", "3072"]
            if c["docs"]:
                if not (root/"index").exists():
                    study.index_case(c, binaries, data, root, env)
                opts += ["--rag", "--rag-index", root/"index"]
            else:
                opts.append("--no-rag")
            if not (root/"cli.json").exists():
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    session = Path(tmp)/"turn.v3"
                    stdout = study.run([binaries/"moltar-agent", *opts, "--session", session,
                                        "--prompt", c["question"]], env)
                    save(root/"cli.json", dict(stdout=stdout.decode(), snapshot=session.read_bytes().hex()))
            for name, stream, review in meta["order"][group][i]:
                file = root/(name+".json")
                if not file.exists():
                    binary = binaries/("moltar-server" if name == "stock" else "cog-natural")
                    save(file, request(binary, opts, env, c, root, name, stream, review))
            audit_case(root, group, c)
        print("Collected", group, len(cases), flush=True)
    assert fingerprints(binaries, data) == tools and source_hashes() == meta["sources"]
    save(out/"direct.json", direct(meta["cases"]["mixed"], out))


def raw_case(c, r):
    assert r["stop"] == 1 and 1 < len(r["ids"]) and len(r["ends"]) == len(r["ids"])-1
    assert len(r["prompt"]) + len(r["ends"]) <= 3072
    assert sorted(r["passages"]) == list(range(len(c["docs"])))
    docs = "".join(c["docs"][j]+"\n" for j in r["passages"])
    expected = "\nContext:\n"+docs+"\nQuestion: " if docs else "<|im_start|>user\n"
    assert expected + c["question"] in study.text(r)
    draft = study.response(r["snapshot"], c)
    assert draft.encode() == bytes.fromhex(r["draft_hex"])
    assert r["ends"] == sorted(r["ends"]) and r["ends"][0] >= 0 and r["ends"][-1] == len(draft.encode())
    return draft


def audit_case(root, group, c):
    if c["docs"]:
        assert (root/"index/manifest.txt").read_text() == "2\n"
        for j, doc in enumerate(c["docs"]):
            assert (root/f"index/chunk_{j}.txt").read_text().strip() == doc
            assert (root/f"index/chunk_{j}.emb").stat().st_size
    raw = load(root/"inspect.json")
    draft = raw_case(c, raw)
    assert load(root/"cli.json") == dict(stdout=draft+"\n", snapshot=raw["snapshot"])
    rows = []
    for name, stream, review in schedule(group, c["i"]):
        row = load(root/(name+".json"))
        assert (row["i"], row["stream"], row["review"]) == (c["i"], stream, review)
        assert row["turns"] == 1 and row["reused"]
        if name != "stock":
            assert all(raw[k] == row[k] for k in FIELDS)
            assert row["inspect"] == (name == "inspect")
            if c["docs"]:
                remedy_live.validate(row, c, raw)
            else:
                assert row["status"] == 0 and row["decision"] == "-" and not row["worker"]
                assert 0 <= row["writes_ns"] < row["native_ns"] <= row["complete_ns"]
            if name != "inspect":
                rows.append(row)
        if not review:
            assert row["reply"] == dict(turn=1, stored=True, finish_reason="stop",
                                        response=draft, passage_ids=raw["passages"],
                                        passages=len(c["docs"]), prompt_tokens=len(raw["prompt"]),
                                        history_turns=0, history_ids=[])
            assert row["snapshot"] == raw["snapshot"]
        if stream:
            assert row["events"][-1] == dict(type="done", result=row["reply"])
            deltas = row["events"][:-1]
            assert len(deltas) == len(row["delta_ns"]) > 0
            assert all(e["type"] == "delta" and e["text"] for e in deltas)
            assert "".join(e["text"] for e in deltas) == row["reply"]["response"]
            assert 0 < row["headers_ns"] <= row["first_text_ns"] <= row["complete_ns"]
        else:
            assert not row["events"] and row["first_text_ns"] == row["complete_ns"]
    return raw, rows


def solve(q, docs):
    proof = grounding.derive(q, docs)
    if not proof:
        return None
    answer = grounding.render(proof)
    assert grounding.accepts(proof, answer)
    return answer


def direct(cases, out):
    inputs = [(c["question"], [c["docs"][i] for i in load(out/"mixed"/str(c["i"])/"0.json")["passages"]])
              for c in cases]
    answers = [solve(*x) for x in inputs]
    rows = []
    for rep in range(10):
        for i in range(len(inputs))[::-1 if rep % 2 else 1]:
            start = time.perf_counter_ns()
            answer = solve(*inputs[i])
            elapsed = time.perf_counter_ns()-start
            assert answer == answers[i]
            rows.append(dict(i=i, ns=elapsed, defer=answer is None))
    return rows


def policies(c, raw):
    q = c["question"]
    docs = [c["docs"][j] for j in raw["passages"]]
    draft = study.response(raw["snapshot"], c)
    action, final = grounding.resolve(q, docs, draft)
    renderer = solve(q, docs)
    extra = wording.review(q, docs)
    extended = wording.review(q, docs, draft)
    assert (action, final) == grounding.resolve(q, docs[::-1], draft)
    assert (action == "defer") == (renderer is None)
    assert extra == wording.review(q, docs[::-1]) and extended == wording.review(q, docs[::-1], draft)
    return dict(action=action, extended_action=extended["action"], answers=dict(
        model=draft, solver=renderer, combined=final, verified=None if action == "defer" else final,
        wider_solver=extra["answer"], wider_verified=extended["answer"],
        wider_combined=extended["answer"] if extended["answer"] is not None else draft))


def sheet_key(c, answer):
    entry = dict(question=c["question"], docs=c["docs"], answer=answer, slots=["whole"], marks=None)
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest(), entry


def scores(ledger):
    def count(rows, arm):
        grades = [r["grades"][arm] for r in rows]
        return dict(pass_count=grades.count("S"), wrong=grades.count("C")+grades.count("C!"),
                    missing=grades.count("M"), withheld=grades.count(None),
                    pairs=sum(a == b == "S" for a, b in zip(grades[::2], grades[1::2])),
                    gained=sum(g == "S" and r["grades"]["model"] != "S" for g, r in zip(grades, rows)),
                    lost=sum(g != "S" and r["grades"]["model"] == "S" for g, r in zip(grades, rows)))

    result = {}
    for group in ["all", *sorted({r["group"] for r in ledger})]:
        rows = [r for r in ledger if group == "all" or r["group"] == group]
        result[group] = {arm: count(rows, arm) for arm in rows[0]["grades"]}
        for key, arm in (("action", "combined"), ("extended_action", "wider_combined")):
            result[group][key] = dict(actions=Counter(r[key] for r in rows),
                                      fallback=Counter(r["grades"][arm] for r in rows if r[key] == "defer"),
                                      bad_approvals=sum(r[key] == "keep" and r["grades"][arm] != "S" for r in rows))
    return result


def replay(out, lock=False):
    meta = load(out/"freeze.json")
    assert meta["sources"] == source_hashes() and meta["previous"] == sha(out/"previous.json")
    previous = load(out/"previous.json")
    assert previous["archive"] == ARCHIVE
    assert meta["cases"] == dict(old=previous["cases"], mixed=pairs(), long=long_cases())
    prior = [json.loads(s) for s in (HERE/"remedy.jsonl").read_bytes().splitlines()]
    sheet, ledger, timing, lengths, old = {}, [], [], [], []
    for group, cases in meta["cases"].items():
        for c in cases:
            i = c["i"]
            assert meta["order"][group][i] == [list(k) for k in schedule(group, i)]
            raw, rows = audit_case(out/group/str(i), group, c)
            draft = study.response(raw["snapshot"], c)
            if group == "old":
                expected = previous["expected"][i]
                assert all(raw[k] == v for k, v in expected.items()), i
                if i < 100:
                    policy = policies(c, raw)
                    assert draft == prior[i]["draft"] and policy["answers"]["combined"] == prior[i]["output"]
                    old.append(len(raw["ends"]))
            elif group == "long":
                lengths.append(dict(tokens=len(raw["ends"]), bytes=len(draft.encode()), stop=raw["ids"][-1],
                                    copy=draft.strip() == c["target"] if c["target"] else None,
                                    timing=[{k: r[k] for k in ("stream", "first_text_ns", "complete_ns",
                                                               "native_ns", "writes_ns")} for r in rows]))
            else:
                policy = policies(c, raw)
                for answer in policy["answers"].values():
                    if answer is not None:
                        key, entry = sheet_key(c, answer)
                        sheet[key] = entry
                ledger.append(dict(**c, tokens=len(raw["ends"]), passages=raw["passages"],
                                   stop_id=raw["ids"][-1], **policy))
                timing.extend(rows)
    marks = reviews(out, [dict(sorted(sheet.items()))], lock)
    if marks is None:
        return
    assert set(marks.values()) <= {"S", "M", "C", "C!"}
    for r in ledger:
        r["grades"] = {k: marks[sheet_key(r, v)[0]] if v is not None else None
                       for k, v in r["answers"].items()}
    direct_rows = load(out/"direct.json")
    assert [x["i"] for x in direct_rows] == [i for j in range(10) for i in range(100)[::-1 if j % 2 else 1]]
    assert all(x["ns"] > 0 and x["defer"] == (ledger[x["i"]]["action"] == "defer") for x in direct_rows)
    result = dict(old=dict(cases=len(old), min=min(old), median=median(old), max=max(old)),
                  long=lengths, grades=scores(ledger), time=remedy_live.summarize(timing),
                  direct_ns={key: median(x["ns"] for x in direct_rows if x["defer"] == deferred)
                             for key, deferred in (("render", False), ("defer", True))})
    data = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"))+"\n" for r in ledger).encode()
    if lock:
        with (out/"natural.jsonl").open("xb") as f:
            f.write(data)
        save(out/"results.json", result)
    assert (out/"natural.jsonl").read_bytes() == data and load(out/"results.json") == result
    print(json.dumps(dict(old=result["old"], long=lengths, grades=result["grades"]["all"],
                          time=result["time"], direct_ns=result["direct_ns"]), indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "collect", "replay", "lock"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode in ("freeze", "collect"):
        if not args.bin or not args.data or (args.mode == "freeze" and not args.archive):
            parser.error("Supply --bin and --data for inference and --archive for the freeze")
        if args.mode == "freeze":
            freeze(out, args.archive, args.bin.resolve(), args.data.resolve())
        else:
            collect(out, args.bin.resolve(), args.data.resolve())
            replay(out)
    else:
        replay(out, args.mode == "lock")
