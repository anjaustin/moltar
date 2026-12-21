"""Run the hand-written challenge and prior audit through the production HTTP API."""
import argparse
import contextlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess as sp
import sys
import tempfile
import threading
import time

from challenge import challenges, audit
from transfer import trials as transfer_trials

COLBERT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COLBERT))
from test_retrieval import FRESH

GEN = "LFM2-350M-Q4_0.gguf"
COL = "LFM2-ColBERT-350M-Q4_0.gguf"
MODES = ("off", "shadow", "filter")


def prepare(root, rows, ingest):
    # Build each text once with the real encoder, then assemble read-only
    # fixture indices. Chunk numbers are local to a single test case.
    pool = root/"pool"
    documents = list(dict.fromkeys(s for r in rows for s in r["docs"]))
    for i, text in enumerate(documents):
        ingest(pool, text, i)
    if int((pool/"manifest.txt").read_text()) != len(documents):
        raise ValueError("Expected one chunk per document")
    for i, r in enumerate(rows):
        folder = root/"indices"/str(i)
        folder.mkdir(parents=True)
        for j, text in enumerate(r["docs"]):
            src = pool/f"chunk_{documents.index(text)}"
            assert src.with_suffix(".txt").read_text() == text
            for ext in ("emb", "txt"):
                shutil.copyfile(src.with_suffix("."+ext), folder/f"chunk_{j}.{ext}")
        (folder/"manifest.txt").write_text(str(len(r["docs"]))+"\n")


def ask(port, message):
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=120)) as conn:
        start = time.monotonic_ns()
        conn.request("POST", "/api/chat", json.dumps(dict(message=message)),
                     {"Content-Type": "application/json"})
        res = conn.getresponse()
        body = json.loads(res.read())
        elapsed = time.monotonic_ns()-start
        if res.status != 200 or body["stored"] or body["history_ids"]:
            raise RuntimeError((res.status, body))
        return dict(body=body, ns=elapsed)


@contextlib.contextmanager
def host_server(args, index, env, mode):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [args.server, args.data/GEN, "-p", str(port), "--no-memory", "--rag",
           "--rag-index", index, "-n", "64"]
    if mode != "off":
        cmd += ["--evidence", mode]
    with sp.Popen(cmd, env=env, stdout=sp.DEVNULL, stderr=sp.PIPE) as p:
        reader = None
        try:
            for line in p.stderr:
                if b"Moltar listening on " in line:
                    break
            else:
                raise RuntimeError("Failed to launch server")
            reader = threading.Thread(target=p.stderr.read, daemon=True)
            reader.start()
            yield port
        finally:
            p.terminate()
            if p.wait(timeout=60) != 0:
                raise RuntimeError("Failed to shut down server")
            if reader:
                reader.join()


def run(rows, server, select, out):
    for mode in MODES:
        with server(mode) as port:
            for i, r in enumerate(rows):
                select(i)
                r[mode] = ask(port, r["question"])
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n")
    verify(rows)
    print(json.dumps({"candidates": retrieval(rows), **summarize(rows)}, indent=2))


def verify(rows):
    decisions = set()
    for r in rows:
        baseline, shadow, filtered = (r[k]["body"] for k in MODES)
        assert baseline == {k: v for k, v in shadow.items() if k != "evidence"}, r
        candidates = shadow["evidence"]["candidates"]
        assert candidates == filtered["evidence"]["candidates"], r
        decision = filtered["evidence"]["decision"]
        decisions.add(decision)
        if candidates:
            assert [i for i, _ in candidates] == baseline["passage_ids"]
            assert shadow["evidence"]["decision"] == "observe"
        else:
            assert decision == shadow["evidence"]["decision"] == "bypass"
        if decision in ("defer", "bypass"):
            assert baseline == {k: v for k, v in filtered.items() if k != "evidence"}
        elif decision == "abstain":
            assert filtered["response"] == "UNKNOWN" and filtered["finish_reason"] == "abstain"
            assert not filtered["prompt_tokens"] and not filtered["passage_ids"]
        else:
            assert decision == "select"
            assert filtered["passage_ids"] == [max(candidates, key=lambda pair: pair[1])[0]]
    assert {"select", "abstain"} <= decisions
    if any("expected" not in row for row in rows):
        assert "bypass" in decisions


def summarize(rows):
    # Strict instruction compliance, not semantic adjudication. Keep all
    # free-text responses, including refusals in other words, for review.
    result = {}
    trials = [r for r in rows if "expected" in r]
    for mode in MODES:
        correct = {}
        for r in trials:
            target = "UNKNOWN" if r["expected"] is None else str(r["expected"])
            correct[r["item"], r["edit"]] = r[mode]["body"]["response"].strip() == target

        def paired(*edits):
            return sum(all(correct[i, e] for e in edits) for i in {r["item"] for r in trials})

        result[mode] = dict(
            exact=sum(correct.values()),
            supported=sum(correct[r["item"], r["edit"]] for r in trials if r["expected"] is not None),
            missing=sum(correct[r["item"], r["edit"]] for r in trials if r["expected"] is None),
            abstained=sum(r[mode]["body"]["finish_reason"] == "abstain" for r in trials),
            refused_supported=sum(r["expected"] is not None and
                                  r[mode]["body"]["response"].strip() == "UNKNOWN" for r in trials),
            median_ms=statistics.median(r[mode]["ns"] for r in trials)/1e6)
        if trials[0]["edit"] == "present":
            result[mode]["both"] = paired("present", "absent")
        else:
            result[mode].update(changed=paired("added", "changed"),
                                invariant=paired("changed", "before", "after"),
                                temporal=paired("current", "previous"))
    return result


def retrieval(rows):
    """Measure the candidate pool before prompting, separately from answer quality."""
    hits = []
    for r in rows:
        target = r.get("expected")
        if target is None:
            continue
        # Challenge values are unique within a fixture. Check this assumption
        # so a future unrelated occurrence cannot silently inflate recall.
        ids = [i for i, doc in enumerate(r["docs"]) if str(target) in doc]
        assert len(ids) == 1
        ranked = r["off"]["body"]["passage_ids"]
        hits.append((ids[0], ranked, r["filter"]["body"]["passage_ids"]))
    return dict(supported=len(hits), first=sum(i == pool[0] for i, pool, _ in hits),
                retrieved=sum(i in pool for i, pool, _ in hits),
                kept_by_filter=sum(i in kept for i, _, kept in hits))


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--server", type=Path, default=COLBERT.parent/"memory/moltar-server")
    p.add_argument("--rag", type=Path, default=COLBERT/"moltar_rag_native")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--transfer", action="store_true", help="Run the separate 12-pair transfer test")
    args = p.parse_args()
    rows = list(transfer_trials()) if args.transfer else [*challenges(), *audit(FRESH)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = dict(os.environ, TMPDIR=tmp, MOLTAR_RAG_BASE=tmp, LLAMA_ARG_N_GPU_LAYERS="0")
        env.pop("MOLTAR_TOKEN", None)
        (root/COL).symlink_to((args.data/COL).resolve())
        (root/"moltar_rag_native").symlink_to(args.rag.resolve())

        def ingest(pool, text, i):
            (root/"text").write_text(text)
            sp.run([args.rag, "ingest", root/"text", pool, "native", root/COL],
                   env=env, stdout=sp.DEVNULL, check=True, timeout=120)

        def select(i):
            (root/"active").unlink(missing_ok=True)
            (root/"active").symlink_to(root/"indices"/str(i))

        prepare(root, rows, ingest)
        run(rows, lambda mode: host_server(args, root/"active", env, mode), select, args.out)


if __name__ == "__main__":
    main()
