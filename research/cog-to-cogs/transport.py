"""Measure one first-turn HTTP request per fresh server, on loopback only."""
import argparse
import contextlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import tempfile

from study import ENC, GEN, HERE, check_models, fixtures, sha, validate

sys.path.insert(0, str(HERE.parents[1]))
from research.memory.bench_http import measure


def request(binary, model, index, case, env, folder, stream):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    session = folder / "turn.v3"
    cmd = [binary, model, "--session", session, "--rag", "--rag-index", index,
           "-p", str(port), "-n", "96"]
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env) as server:
        try:
            for line in server.stderr:
                if b"Moltar listening on http://127.0.0.1:" in line:
                    break
            else:
                raise RuntimeError("Server did not start")
            with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=90)) as conn:
                status = measure(conn, None, keep=True)["reply"]
                assert status["memory"] and not status["turns"] and status["rag_chunks"] == 2
                row = measure(conn, None, case["question"], stream=stream, keep=True, ticket=True)
                after = measure(conn, None, keep=True)
                assert after["reply"]["turns"] == 1 and after["reused"]
                row["status_ns"] = after["complete_ns"]
        finally:
            server.terminate()
            _, err = server.communicate(timeout=30)
    assert server.returncode == 0
    row["snapshot"] = session.read_bytes().hex()
    matches = re.findall(rb"^COG (\d+) (\d+) (\d+)$", err, re.M)
    assert len(matches) == int(binary.name == "cog-server")
    if matches:
        row["native_ns"], row["native_first_ns"], row["writes_ns"] = map(int, matches[0])
    return row


def check(row, arm, answer, stream, timed):
    assert row["snapshot"] == arm["snapshot"]
    assert row["reply"] == dict(turn=1, stored=True, finish_reason="stop", passages=2,
                                history_turns=0, prompt_tokens=len(arm["prompt"]),
                                passage_ids=arm["passages"], history_ids=[], response=answer)
    assert row["reused"] and row["ticket_ns"] > 0 and row["status_ns"] > 0
    assert 0 < row["headers_ns"] <= row["first_text_ns"] <= row["complete_ns"]
    assert bool(row["delta_ns"]) == stream
    if timed:
        assert 0 <= row["writes_ns"] < row["native_ns"] <= row["complete_ns"]
        if stream:
            assert 0 < row["native_first_ns"] <= row["first_text_ns"] and row["writes_ns"]
        else:
            assert row["native_first_ns"] == row["writes_ns"] == 0


def block(host, out, args=None):
    """Use archived answers for equality tests only, after each request."""
    if args:
        out.mkdir(mode=0o700, parents=True)
        env = dict(os.environ, MOLTAR_RAG_BASE=str(args.bin.resolve()), TMPDIR=str(out.resolve()))
        env.pop("MOLTAR_TOKEN", None)
        meta = dict(binaries={n: sha(args.bin / n) for n in ("moltar-server", "cog-server", "moltar_rag_native")},
                    models=check_models(args.data))
        original = json.loads((host / "metadata.json").read_text())
        assert meta["models"] == original["models"]
        assert sha(args.bin / ENC) == meta["models"][ENC]
        assert meta["binaries"]["moltar_rag_native"] == original["binaries"]["moltar_rag_native"]
        (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    rows = []
    for i, case in enumerate(fixtures()[:12]):
        assert case["family"]["subject"] == "Arch"
        folder = host / str(i)
        run = json.loads((folder / "0.json").read_text())
        arm = validate(case, run)[1]
        for timed in (False, True):
            binary = "cog-server" if timed else "moltar-server"
            for stream in (bool(i % 2), not i % 2):
                file = out / f"{i}-{binary}-{'stream' if stream else 'json'}.json"
                if args:
                    with tempfile.TemporaryDirectory(dir=out) as tmp:
                        row = request(args.bin / binary, args.data / GEN, folder / "index",
                                      case, env, Path(tmp), stream)
                    file.write_text(json.dumps(row) + "\n")
                else:
                    row = json.loads(file.read_text())
                check(row, arm, run["stdout"][:-1], stream, timed)
                rows.append(dict(i=i, timed=timed, stream=stream, **row))
    return rows


def summary(rows):
    results = {}
    for timed in (False, True):
        table = results["clock" if timed else "stock"] = {}
        block_rows = [r for r in rows if r["timed"] == timed]
        table["earlier"] = sum(next(r["first_text_ns"] for r in block_rows if r["i"] == i and r["stream"])
                               < next(r["first_text_ns"] for r in block_rows if r["i"] == i and not r["stream"])
                               for i in range(12))
        for stream in (False, True):
            group = [r for r in block_rows if r["stream"] == stream]
            assert len(group) == 12
            fields = ["first_text_ns", "complete_ns", "ticket_ns", "status_ns"]
            if timed:
                fields.extend(["native_ns", "writes_ns"])
            stats = {key: statistics.median(r[key] for r in group) for key in fields}
            if timed:
                stats["outside_chat_ns"] = statistics.median(r["complete_ns"] - r["native_ns"] for r in group)
                if stream:
                    stats["outside_first_ns"] = statistics.median(
                        r["first_text_ns"] - r["native_first_ns"] for r in group)
            table["stream" if stream else "json"] = stats
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if bool(args.bin) != bool(args.data):
        parser.error("Supply --bin and --data together to collect, or neither to recheck")
    print(json.dumps(summary(block(args.host, args.out, args if args.bin else None)), indent=2))
