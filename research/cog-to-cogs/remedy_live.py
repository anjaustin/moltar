"""Measure or replay both HTTP routes for full generation and final repair."""
import argparse
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
from statistics import median
import struct
import subprocess
import sys
import tempfile
import time

import grounding
import remedy_study as study
from study import HERE, GEN, response, sha
from transport import measure


SOURCES = ("remedy_live.py", "remedy.c", "remedy.mk", "remedy_worker.py", "grounding.py",
           "transport.py", "../memory/bench_http.py", "../memory/http_stream.h",
           "../memory/moltar-server.c", "../memory/session.c", "../memory/chat.c")


def schedule():
    for i in range(104):
        for position in range(4):
            cell = (i ^ position) & 3
            yield dict(i=i, stream=bool(cell & 2), review=bool(cell & 1))


@contextlib.contextmanager
def worker(active, stats, fault=None):
    if not active:
        yield None
        return
    local, remote = socket.socketpair()
    with local, remote:
        cmd = [sys.executable, "-B", HERE/"remedy_worker.py", str(remote.fileno())]
        if fault is not None:
            cmd = [sys.executable, "-B", "-c",
                   "import socket,sys\nfrom remedy_worker import read_fields\n"
                   "with socket.socket(fileno=int(sys.argv[1])) as s, s.makefile('rb') as f:\n"
                   " print('ready',flush=True)\n read_fields(f)\n s.sendall(bytes.fromhex(sys.argv[2]))\n"
                   "print('{}')", str(remote.fileno()), fault.hex()]
        start = time.perf_counter_ns()
        with subprocess.Popen(cmd, cwd=HERE, pass_fds=(remote.fileno(),), stdout=subprocess.PIPE) as proc:
            remote.close()
            try:
                assert proc.stdout.readline() == b"ready\n"
                stats["ready_ns"] = time.perf_counter_ns()-start
                yield local.fileno()
            finally:
                local.close()
                data = proc.communicate(timeout=15)[0]
            assert proc.returncode == 0
            stats.update(json.loads(data))


def request(binary, binaries, data, index, question, stream, review, directory, fault=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    session = directory/"turn.v3"
    cmd = [binary, data/GEN, "--session", session, "--rag", "--rag-index", index,
           "-p", str(port), "-n", "96", "-t", "2", "-c", "3072"]
    env = dict(os.environ, MOLTAR_RAG_BASE=str(binaries.resolve()), LLAMA_ARG_N_GPU_LAYERS="0",
               TMPDIR=str(directory), UBSAN_OPTIONS="halt_on_error=1")
    for name in ("MOLTAR_TOKEN", "COG_REVIEW_FD"):
        env.pop(name, None)
    stats, lines = {}, []

    class Capture(http.client.HTTPResponse):
        def readline(self, *args, **kwargs):
            line = super().readline(*args, **kwargs)
            lines.append(line)
            return line

    with worker(review, stats, fault) as fd:
        if fd is not None:
            env["COG_REVIEW_FD"] = str(fd)
        with subprocess.Popen(cmd, env=env, pass_fds=() if fd is None else (fd,),
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as server:
            try:
                for line in server.stderr:
                    if b"Moltar listening on http://127.0.0.1:" in line:
                        break
                else:
                    raise RuntimeError("Server did not start")
                with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=90)) as conn:
                    conn.response_class = Capture
                    before = measure(conn, None, keep=True)["reply"]
                    assert before["memory"] and before["turns"] == 0 and before["rag_chunks"] == 2
                    try:
                        row = measure(conn, None, question, stream=stream, keep=True, ticket=True)
                    except RuntimeError as exc:
                        if fault is None:
                            raise
                        status, body = exc.args[0]
                        row = dict(http_error=status, body=json.loads(body))
                    after = measure(conn, None, keep=True)
                    row.update(status_ns=after["complete_ns"], turns=after["reply"]["turns"])
                    if fault is None:
                        assert after["reused"]
            finally:
                server.terminate()
                err = server.communicate(timeout=30)[1]
    assert server.returncode == 0 and b"runtime error:" not in err, err[-1500:]
    messages = re.findall(rb"^REMEDY (.+)$", err, re.M)
    assert len(messages) == 1
    row.update(json.loads(messages[0]))
    row.update(snapshot=session.read_bytes().hex() if session.exists() else "",
               worker=stats, events=[json.loads(line) for line in lines])
    return row


def validate(row, case, raw, failed=False):
    question = case["question"]
    docs = [case["docs"][i] for i in raw["passages"]]
    draft = response(raw["snapshot"], case)
    assert bytes.fromhex(row["draft_hex"]) == draft.encode()
    assert all(row[k] == raw[k] for k in ("ids", "prompt", "stop"))
    if failed:
        assert row["http_error"] == row["status"] == 500 and not row["turns"]
        assert row["body"] == dict(error="inference or turn storage failed", stored=False)
        assert not row["events"] and not row["snapshot"] and not row["writes_ns"]
        assert row["decision"] == "-" and row["native_first_ns"] == 0
        return
    assert row["turns"] == 1 and row["status"] == 0 and row["reused"]
    if row["review"]:
        action, answer = grounding.resolve(question, docs, draft)
        w = row["worker"]
        assert row["decision"] == {"repair": "R", "keep": "K", "defer": "D"}[action]
        assert w["action"] == action and w["ready_ns"] > 0 and 0 < w["resolve_ns"] <= row["decision_ns"]
        assert w["inputs"] == [hashlib.sha256(s.encode()).hexdigest() for s in (question, *docs, draft)]
        assert w["output"] == hashlib.sha256(answer.encode()).hexdigest()
    else:
        assert not row["worker"] and row["decision"] == "-" and row["decision_ns"] == 0
        answer = draft
    assert row["reply"] == dict(turn=1, stored=True, history_turns=0, history_ids=[],
                                finish_reason="stop" if raw["stop"] else "length", passages=2,
                                passage_ids=raw["passages"], prompt_tokens=len(raw["prompt"]), response=answer)
    old = bytes.fromhex(raw["snapshot"])
    assert bytes.fromhex(row["snapshot"]) == (old[:164] + struct.pack("<I", len(answer.encode())) +
                                              old[168:172+len(question.encode())] + answer.encode())
    assert response(row["snapshot"], case) == answer
    assert min(row["ticket_ns"], row["status_ns"]) > 0
    assert 0 < row["headers_ns"] <= row["first_text_ns"] <= row["complete_ns"]
    assert row["headers_ns"] <= row["http_ns"] <= row["complete_ns"]
    assert 0 <= row["writes_ns"] + row["decision_ns"] <= row["native_ns"] <= row["complete_ns"]
    if row["stream"]:
        assert row["writes_ns"] > 0 and 0 < row["native_first_ns"] <= row["first_text_ns"]
        assert row["events"][-1] == dict(type="done", result=row["reply"])
        deltas, times = row["events"][:-1], row["delta_ns"]
        assert deltas and all(e["type"] == "delta" and e["text"] for e in deltas)
        assert "".join(e["text"] for e in deltas) == answer
        assert len(times) == len(deltas) and times == sorted(times)
        assert row["headers_ns"] <= times[0] <= row["first_text_ns"] and times[-1] <= row["http_ns"]
        if row["review"]:
            assert len(deltas) == 1 and row["native_first_ns"] > row["decision_ns"]
    else:
        assert not row["events"] and not row["delta_ns"]
        assert row["writes_ns"] == row["native_first_ns"] == 0
        assert row["first_text_ns"] == row["complete_ns"]


def block(folder, out, binaries=None, data=None):
    meta = study.check(folder)
    ledger = study.replay(folder)
    assert ledger and len(ledger) == 100
    cases = meta["cases"] + meta["controls"]
    inputs = [study.observed(folder, c) for c in cases]
    fixed = dict(order=list(schedule()), freeze=sha(folder/"freeze.json"),
                 ledger=sha(folder/"remedy.jsonl"), sources={n: sha(HERE/n) for n in SOURCES})
    if binaries:
        out.mkdir(mode=0o700, parents=True)
        study.verify_tools(meta, binaries, data)
        binary = binaries/"cog-remedy"
        study.save(out/"setup.json", dict(**fixed, utc=study.now(), binary=sha(binary), python=sys.version))
    setup = study.load(out/"setup.json")
    assert all(setup[k] == v for k, v in fixed.items())
    rows, routes = [], {}
    for j, key in enumerate(schedule()):
        i = key["i"]
        case, path = cases[i], out/f"{j}.json"
        if binaries:
            with tempfile.TemporaryDirectory(dir=out.resolve()) as tmp:
                item = request(binary, binaries, data, folder/str(i)/"index", case["question"],
                               key["stream"], key["review"], Path(tmp))
            study.save(path, dict(**key, **item))
        row = study.load(path)
        assert all(row[k] == v for k, v in key.items())
        validate(row, case, inputs[i])
        if key["review"] and i < 100:
            assert row["reply"]["response"] == ledger[i]["output"]
        check = [row[k] for k in ("snapshot", "reply", "ids", "decision", "prompt", "draft_hex")]
        assert routes.setdefault((i, key["review"]), check) == check
        rows.append(row)
    if binaries:
        study.verify_tools(meta, binaries, data)
        assert sha(binary) == setup["binary"]
    return rows


def summarize(rows):
    results = {}
    for stream in (False, True):
        part = [dict(r, outside_ns=r["complete_ns"]-r["native_ns"],
                     with_start_ns=r["complete_ns"]+r["worker"].get("ready_ns", 0))
                for r in rows if r["i"] < 100 and r["stream"] == stream]
        a, b = [{r["i"]: r for r in part if r["review"] == flag} for flag in (False, True)]
        assert len(a) == 100 and a.keys() == b.keys()
        timing = dict(start_ns=median(r["worker"]["ready_ns"] for r in b.values()))
        for k in ("first_text_ns", "complete_ns", "native_ns", "outside_ns", "decision_ns",
                  "writes_ns", "with_start_ns"):
            differences = [b[i][k]-a[i][k] for i in a]
            timing[k] = dict(full=median(u[k] for u in a.values()), review=median(u[k] for u in b.values()),
                             paired=median(differences), slower=sum(v > 0 for v in differences))
        results["stream" if stream else "json"] = timing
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
    results = summarize(block(args.study, args.out, args.bin, args.data))
    if args.bin:
        study.save(args.out/"results.json", results)
    assert study.load(args.out/"results.json") == results
    print(json.dumps(results, indent=2))
