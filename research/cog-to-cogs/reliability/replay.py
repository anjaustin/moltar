"""Replay ordinary replies with the pinned models in disposable sessions."""
import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import socket
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
MEMORY = HERE.parents[1] / "memory"
sys.path.insert(0, str(MEMORY))
from bench_http import measure
from test_chat import records

GEN = "LFM2-350M-Q4_0.gguf"
ENC = "LFM2-ColBERT-350M-Q4_0.gguf"
LOCKS = {
    GEN: "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796",
    ENC: "82e64c8fbd047a5ac7187be5f7d11bddc122c190a7bfcbd8bbfece42bc8fa5e7",
    "counts.jsonl": "d088a084a86c43604aed038e876caccafe618cafcbfb4c8c025044df66285416",
    "pairs.jsonl": "34663ebcb0a0c9d204be1cc0ccbeeb357f87b2babb65b3ecd52abce852364131",
}


def cases(panel):
    path = HERE / (panel + ".jsonl")
    data = path.read_bytes()
    assert sha256(data).hexdigest() == LOCKS[path.name]
    yield from map(json.loads, data.splitlines())
    if panel == "counts":
        for q, goal in [
            ("Was our parrot previously named Juniper?", "yes, Juniper was previous"),
            ("Is our parrot named Juniper?", "no, Rowan is current"),
            ("What was our parrot previously called?", "Juniper"),
            ("Was our parrot previously named Rowan?", "no, Juniper was previous"),
        ]:
            yield dict(q=q, goal=goal, history=["Our parrot is named Juniper.",
                                               "Update: Our parrot is named Rowan."])


@contextmanager
def models(data, ranker):
    with TemporaryDirectory() as d:
        base = Path(d)
        for name in (GEN, ENC):
            source = (data/name).resolve()
            digest = sha256()
            with source.open("rb") as f:
                for chunk in iter(lambda: f.read(1024*1024), b""):
                    digest.update(chunk)
            assert digest.hexdigest() == LOCKS[name]
            (base/name).symlink_to(source)
        (base/"moltar_rag_native").symlink_to(ranker.resolve(strict=True))
        env = dict(os.environ, LLAMA_ARG_N_GPU_LAYERS="0", MOLTAR_RAG_BASE=d, TMPDIR=d)
        env.pop("MOLTAR_TOKEN", None)
        yield base, env


def ingest(case, base, env, tmp):
    index = tmp/"index"
    for i, doc in enumerate(case["docs"]):
        source = tmp/f"{i}.txt"
        source.write_text(doc)
        sp.run([base/"moltar_rag_native", "ingest", source, index, "native", base/ENC],
               env=env, capture_output=True, check=True, timeout=90)
    return index


@contextmanager
def server(cmd, env, stdout=sp.DEVNULL):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with sp.Popen([*cmd, "-p", str(port)], env=env, stdout=stdout, stderr=sp.PIPE) as proc:
        try:
            for line in proc.stderr:
                if b"Moltar listening on " in line:
                    break
            else:
                raise RuntimeError("server failed to start")
            with closing(HTTPConnection("127.0.0.1", port, timeout=90)) as conn:
                yield conn
        finally:
            proc.terminate()
            proc.communicate(timeout=45)
        assert proc.returncode == 0


def replay(case, tools, base, env, tmp, notes):
    q = case["q"]
    opts = [base/GEN, "-t", "2", "-c", "3072", "--temp", "0"]
    if notes is not None:
        opts.append("--answer-notes" if notes else "--no-answer-notes")
    cli = [tools/"moltar-agent", *opts]
    if "history" in case:
        path = tmp/"seed"
        cli += ["--no-rag", "--session", path]
        seed = "\n".join([*case["history"], "quit", ""]).encode()
        sp.run(cli, env=env, input=seed, capture_output=True, check=True, timeout=120)
        before = records(path)
        assert [s for s, _ in before] == case["history"]
        proc = sp.run(cli, env=env, input=(q+"\nquit\n").encode(),
                      capture_output=True, check=True, timeout=90)
        text = proc.stdout.decode().split("Moltar: ", 1)[1].rsplit("\n\nYou: ", 1)[0]
        assert records(path) == before + [(q, text)]
        info = re.search(rb"(\d+) tokens, \d+ generated, stop\); passages=0; history=([\d,]*)", proc.stderr)
        assert info, proc.stderr[-500:]
        ids = [int(x) for x in info[2].split(b",") if x]
        assert ids and all(0 <= i < len(before) for i in ids)
        return dict(response=text, history_ids=ids, prompt_tokens=int(info[1]))

    index = ingest(case, base, env, tmp)
    cmd = [tools/"moltar-server", *opts, "--rag", "--no-memory", "--rag-index", index]
    with server(cmd, env) as conn:
        plain = measure(conn, None, q, keep=True)
        stream = measure(conn, None, q, stream=True, keep=True)
        reply = plain["reply"]
        assert reply == stream["reply"] and reply["finish_reason"] == "stop"
        assert not reply["stored"] and not reply["history_ids"] and "verification" not in reply
        assert sorted(reply["passage_ids"]) == list(range(len(case["docs"])))
        assert "ids" not in case or case["ids"] == reply["passage_ids"]
    return dict(response=reply["response"], passage_ids=reply["passage_ids"],
                prompt_tokens=reply["prompt_tokens"], json_ns=plain["complete_ns"],
                first_ns=stream["first_text_ns"], stream_ns=stream["complete_ns"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["counts", "pairs"])
    parser.add_argument("data", type=Path, help="directory with both GGUF files")
    parser.add_argument("--bin", type=Path, default=MEMORY)
    parser.add_argument("--answer-notes", action=argparse.BooleanOptionalAction,
                        help="all notes or none; omit for the counts-only default")
    parser.add_argument("--ranker", type=Path, default=MEMORY.parent/"colbert/moltar_rag_native")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    with models(args.data, args.ranker) as (base, env):
        for i, case in enumerate(cases(args.panel)):
            with TemporaryDirectory(dir=base) as tmp:
                result = replay(case, args.bin.resolve(), base, env, Path(tmp), args.answer_notes)
                print(json.dumps(dict(i=i, **result), separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
