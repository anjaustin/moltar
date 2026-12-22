"""Run or verify the 24-case first-turn loopback test in FACTS.md."""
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

import fact_study as study
from study import GEN, ENC, HERE, check_models, response, sha
from transport import measure


def schedule():
    """Within each case pair the policies; balance all eight positions."""
    ids = [i for i in range(56) if i % 14 in (0, 1, 2, 3, 9, 11)]
    for j, i in enumerate(ids):
        for k in range(8):
            v = k ^ (j % 8)
            yield i, ("greedy", "verb")[v >> 2], bool(v & 2), ("full", "checked")[v & 1]


@contextlib.contextmanager
def verifier(active, stats):
    if not active:
        yield None
        return
    with contextlib.ExitStack() as stack:
        parent, child = socket.socketpair()
        stack.enter_context(parent)
        stack.enter_context(child)
        start = time.perf_counter_ns()
        with subprocess.Popen([sys.executable, "-B", HERE / "live_check.py", str(child.fileno())],
                              pass_fds=(child.fileno(),), stdout=subprocess.PIPE) as proc:
            child.close()
            try:
                assert proc.stdout.readline() == b"ready\n"
                stats["ready_ns"] = time.perf_counter_ns() - start
                yield parent.fileno()
            finally:
                parent.close()
                data = proc.communicate(timeout=15)[0]
            assert proc.returncode == 0
            stats.update(json.loads(data))


def request(args, index, question, arm, stream, policy, directory):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    session = directory / "turn.v3"
    cmd = [args.bin / "cog-live", args.data / GEN, "--session", session, "--rag",
           "--rag-index", index, "-p", str(port), "-n", "96"]
    env = dict(os.environ, MOLTAR_RAG_BASE=str(args.bin.resolve()), TMPDIR=str(directory),
               LLAMA_ARG_N_GPU_LAYERS="0", COG_VERB=str(int(arm == "verb")))
    for name in ("MOLTAR_TOKEN", "COG_FD"):
        env.pop(name, None)
    stats = {}
    lines = []

    class Capture(http.client.HTTPResponse):
        def readline(self, *a, **kw):
            line = super().readline(*a, **kw)
            lines.append(line)
            return line

    with verifier(policy == "checked", stats) as fd:
        if fd is not None:
            env["COG_FD"] = str(fd)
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
                    row = measure(conn, None, question, stream=stream, keep=True, ticket=True)
                    after = measure(conn, None, keep=True)
                    assert after["reused"] and after["reply"]["turns"] == 1
                    row["status_ns"] = after["complete_ns"]
            finally:
                server.terminate()
                err = server.communicate(timeout=30)[1]
    assert server.returncode == 0, err[-1600:]
    messages = re.findall(rb"^LIVE (.+)$", err, re.M)
    assert len(messages) == 1
    row.update(json.loads(messages[0]))
    row.update(snapshot=session.read_bytes().hex(), verifier=stats,
               events=[json.loads(line) for line in lines])
    return row


def validate(row, case, observed):
    arm, policy, stream = (row[k] for k in ("arm", "policy", "stream"))
    reply = case[arm]
    idx = reply["selected"][policy]
    end = reply["endings"][idx]
    answer = reply["answer"].encode()[:end["end"]]
    accepted = policy == "checked" and end["checked"]
    assert row["accepted"] == accepted
    assert row["prompt"] == observed["prompt"] and row["changed_at"] == observed["changed_at"]
    ids = observed["ids"][:end["tokens"]] if accepted else observed["ids"]
    assert row["ids"] == ids
    assert row["reply"] == dict(turn=1, stored=True, passages=2, history_turns=0, history_ids=[],
                                passage_ids=observed["passages"], prompt_tokens=len(row["prompt"]),
                                finish_reason="stop" if accepted or observed["stop"] else "length",
                                response=answer.decode())
    # V3 topology and retrieval vector depend on the user text. Only the
    # response length and payload should change when the policy shortens it.
    old = bytes.fromhex(observed["snapshot"])
    header = old[:164] + struct.pack("<I", len(answer)) + old[168:172+len(case["question"].encode())]
    assert bytes.fromhex(row["snapshot"]) == header + answer
    assert response(row["snapshot"], case) == answer.decode()
    assert row["reused"] and min(row["ticket_ns"], row["status_ns"], row["rss_bytes"]) > 0
    assert 0 < row["headers_ns"] <= row["first_text_ns"] <= row["complete_ns"]
    assert 0 < row["native_ns"] <= row["complete_ns"] and row["http_ns"] <= row["complete_ns"]
    assert 0 <= row["writes_ns"] + row["decision_ns"] <= row["native_ns"]
    if stream:
        assert row["writes_ns"] and 0 < row["native_first_ns"] <= row["first_text_ns"]
        assert row["events"][-1] == dict(type="done", result=row["reply"])
        deltas = row["events"][:-1]
        assert all(e["type"] == "delta" and e["text"] for e in deltas)
        assert "".join(e["text"] for e in deltas) == answer.decode()
        times = row["delta_ns"]
        assert len(times) == len(deltas) and times == sorted(times)
        assert row["headers_ns"] <= times[0] <= row["first_text_ns"] and times[-1] <= row["http_ns"]
        assert 0 <= row["held_bytes"] <= 3
    else:
        assert not row["events"] and not row["delta_ns"]
        assert row["writes_ns"] == row["held_bytes"] == row["native_first_ns"] == 0
        assert row["first_text_ns"] == row["complete_ns"]
    if policy == "full":
        assert not row["verifier"] and row["decision_ns"] == 0
        return
    stats = row["verifier"]
    assert min(stats["ready_ns"], stats["rss_bytes"], stats["cpu_ns"]) > 0
    decisions = stats["records"]
    fields = [case["question"]] + [case["docs"][p] for p in observed["passages"]]
    eligible = [e for e in reply["endings"][:idx+1] if answer[:e["end"]].endswith((b".", b"?", b"!"))]
    assert len(eligible) == len(decisions) and bool(decisions) == bool(row["decision_ns"])
    for candidate, check in zip(eligible, decisions):
        parts = [s.encode() for s in fields] + [answer[:candidate["end"]]]
        assert check["digests"] == [hashlib.sha256(part).hexdigest() for part in parts]
        assert check["accept"] == candidate["checked"] and check["assess_ns"] > 0
    assert sum(d["assess_ns"] for d in decisions) <= row["decision_ns"]


def inputs(root):
    study.check_freeze(root)
    trials, sequences, sheets = study.candidates(root / "runs")
    marks = study.reviews(root, sheets)
    assert marks
    ledger = list(study.ledger(trials, sequences, marks))
    assert ledger == [json.loads(s) for s in (root / "facts.jsonl").read_text().splitlines()]
    return ledger, trials


def block(args):
    ledger, trials = inputs(args.study)
    original = json.loads((args.study / "runs/metadata.json").read_text())
    meta = dict(ledger=sha(args.study / "facts.jsonl"), order=list(map(list, schedule())),
                sources={name: sha(HERE / name) for name in ("live.c", "live.py", "live_check.py",
                                                           "facts.py", "../memory/bench_http.py")})
    if args.bin:
        args.out.mkdir(mode=0o700, parents=True)
        assert check_models(args.data) == original["models"]
        assert sha(args.bin / ENC) == original["models"][ENC]
        assert sha(args.bin / "moltar_rag_native") == original["binaries"]["moltar_rag_native"]
        study.save(args.out / "setup.json", dict(utc=study.now(), binary=sha(args.bin / "cog-live"),
                                                 python=sys.version, **meta))
    setup = json.loads((args.out / "setup.json").read_text())
    assert all(setup[k] == v for k, v in meta.items())
    rows = []
    for j, (i, arm, stream, policy) in enumerate(schedule()):
        path = args.out / f"{j}.json"
        case = ledger[i]
        key = dict(i=i, arm=arm, stream=stream, policy=policy)
        if args.bin:
            index = args.study / f"runs/{i}/index"
            with tempfile.TemporaryDirectory(dir=args.out.resolve()) as tmp:
                row = request(args, index, case["question"], arm, stream, policy, Path(tmp))
            study.save(path, dict(**key, **row))
        row = json.loads(path.read_text())
        assert all(row[k] == v for k, v in key.items())
        validate(row, case, trials[i, int(arm == "verb")]["observed"])
        rows.append(row)
    if args.bin:
        assert sha(args.bin / "cog-live") == setup["binary"]
        assert check_models(args.data) == original["models"]
    return rows


def summary(rows):
    result = {}
    metrics = ("first_text_ns", "complete_ns", "native_ns", "outside_ns", "writes_ns",
               "decision_ns", "rss_bytes", "ticket_ns")
    for arm in ("greedy", "verb"):
        for stream in (False, True):
            name = arm + ("_stream" if stream else "_json")
            part = [dict(r, outside_ns=r["complete_ns"]-r["native_ns"])
                    for r in rows if r["arm"] == arm and r["stream"] == stream]
            a, b = [{r["i"]: r for r in part if r["policy"] == p} for p in ("full", "checked")]
            assert len(a) == 24 and a.keys() == b.keys()
            result[name] = dict(shortened=sum(a[i]["snapshot"] != b[i]["snapshot"] for i in a),
                                accepted=sum(r["accepted"] for r in b.values()),
                                held_max=max(r["held_bytes"] for r in part))
            for k in metrics:
                differences = [b[i][k]-a[i][k] for i in a]
                result[name][k] = dict(full=median(r[k] for r in a.values()),
                                       checked=median(r[k] for r in b.values()),
                                       paired=median(differences), lower=sum(d < 0 for d in differences))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if bool(args.bin) != bool(args.data):
        parser.error("Supply --bin and --data together to collect, or neither to recheck")
    print(json.dumps(summary(block(args)), indent=2))
