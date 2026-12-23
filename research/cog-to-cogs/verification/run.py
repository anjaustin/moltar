"""Freeze, prepare indexes and collect the host side of engineering trial 1."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess as sp
import sys

from panel import panel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"research/memory"))
from bench_http import measure

GEN = "LFM2-350M-Q4_0.gguf"
ENC = "LFM2-ColBERT-350M-Q4_0.gguf"
MODELS = {GEN: "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796",
          ENC: "82e64c8fbd047a5ac7187be5f7d11bddc122c190a7bfcbd8bbfece42bc8fa5e7"}
HELPER = ROOT/"build/cog-to-cogs/natural/device.py"
HELPER_SHA = "5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1"
PROGRAMS = ["moltar-agent", "moltar-server", "moltar_rag_native", "verified-server", "fact-tool", "test_facts"]
LIBS = ["libggml.so", "libggml-cpu.so", "libggml-base.so", "libllama.so", "libc++_shared.so"]
SUBSET = {0, 1, 14, 21, 31, 35, 43, 50, 59, 65, 73, 83, 89, 95, 97, 112}


def arms(i, phone):
    paths = ["shadow", "stream", "json"]
    paths = paths[i % 3:] + paths[:i % 3]
    if not phone:
        paths += ["old", "off"]
    if i in SUBSET:
        paths += ["cli", "release"]
    return paths


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")


def load(path):
    return json.loads(path.read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat()


def source():
    files = [HERE/name for name in ("PROTOCOL.md", "run.py", "phone.py", "panel.py", "score.py",
                                    "tools.mk", "observer.c", "tool.c")]
    for directory in ("memory", "colbert", "lcvdb", "evidence"):
        files.extend(p for p in (ROOT/"research"/directory).iterdir()
                     if p.name == "Makefile" or p.suffix in {".c", ".h", ".S"})
    files += [ROOT/"research/toolchain.mk", ROOT/"research/memory/bench_http.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def identity(lab):
    paths = [lab/p for p in MODELS]
    paths += [lab/b/f for b in ("bin", "android/bin") for f in PROGRAMS]
    paths += [lab/"android/bin"/f for f in LIBS] + list((lab/"host/bin").glob("*.0.dylib"))
    paths += [lab/"original/bin/moltar-server", lab/"android-ndk-r27c/source.properties"]
    build = {str(p.relative_to(lab)): sha(p) for p in paths}
    assert all(build[n] == v for n, v in MODELS.items()) and sha(HELPER) == HELPER_SHA
    return build


def freeze(lab, out):
    def head(base):
        return sp.check_output(["git", "-C", base, "rev-parse", "HEAD"], text=True).strip()
    parent, llama = head(ROOT), head(ROOT/"research/llama.cpp")
    assert parent == "990d9723819106fffd63dc90da1aa972c6e0b17c"
    assert llama == "2cce9fddb7064da34bf69a8539cebd8032713011"
    out.mkdir(parents=True)
    save(out/"freeze.json", dict(utc=now(), parent=parent, llama=llama, helper=HELPER_SHA,
                                 panel=panel(), source=source(), build=identity(lab)))
    print("Frozen", sha(out/"freeze.json"))


def check(lab, out):
    meta = load(out/"freeze.json")
    assert meta["source"] == source() and meta["build"] == identity(lab)
    assert meta["panel"] == json.loads(json.dumps(panel()))
    return meta["panel"]


def environment(lab):
    return dict(os.environ, TMPDIR=str(lab), MOLTAR_RAG_BASE=str(lab/"bin"),
                LLAMA_ARG_N_GPU_LAYERS="0", MOLTAR_TOKEN=secrets.token_hex(24))


def index_files(out):
    return {str(p.relative_to(out)): sha(p) for p in (out/"inputs").rglob("*") if p.is_file()}


def prepare(lab, out):
    cases = check(lab, out)
    env = environment(lab)
    if not (lab/"bin"/ENC).exists():
        (lab/"bin"/ENC).symlink_to(lab/ENC)
    assert (lab/"bin"/ENC).samefile(lab/ENC)
    for c in cases:
        root = out/"inputs"/str(c["i"])
        root.mkdir(parents=True)
        index = root/"index"
        if c["history"]:
            sp.run([lab/"bin/fact-tool", "seed", root/"seed", *sum(c["history"], [])], check=True)
            (root/"seed.lock").unlink(missing_ok=True)
        for j, doc in enumerate(c["docs"]):
            text = lab/"passage.txt"
            text.write_text(doc)
            p = sp.run([lab/"bin/moltar_rag_native", "ingest", text, index, "native", lab/ENC],
                       env=env, capture_output=True, timeout=180)
            assert not p.returncode, p.stderr[-600:]
            assert (index/f"chunk_{j}.txt").read_text().strip() == doc
            assert int((index/"manifest.txt").read_text()) == j+1
        fields = ["d"+s for s in c["docs"]] + ["u"+s for s, _ in c["history"]]
        reason, action, mask, text = sp.check_output([lab/"bin/fact-tool", c["question"], "", *fields],
                                                    text=True).rstrip("\n").split("\t")
        save(out/f"reader-{c['i']}.json", dict(reason=reason, mask=int(mask), text=text, decision=action))
    save(out/"indexes.json", dict(utc=now(), freeze=sha(out/"freeze.json"), files=index_files(out)))
    print("Prepared", len(cases), "cases", sha(out/"indexes.json"))


def options(c, arm, path):
    args = ["-t", "2", "-c", "3072", "--session", path+".v3"]
    args += ["--rag", "--rag-index", f"inputs/{c['i']}/index"] if c["docs"] else ["--no-rag"]
    if arm not in ("off", "old"):
        args += ["--verify", "shadow" if arm == "shadow" else "strict"]
    return args


def request(c, arm, server, local, port, token):
    for line in server.stdout:
        if f"Moltar listening on http://127.0.0.1:{port}".encode() in line:
            break
    else:
        raise RuntimeError("Server failed to start")
    events = []

    class Capture(http.client.HTTPResponse):
        def readline(self, *a, **kw):
            line = super().readline(*a, **kw)
            events.append(line)
            return line

    with closing(http.client.HTTPConnection("127.0.0.1", local, timeout=240)) as conn:
        conn.response_class = Capture
        before = measure(conn, token, keep=True)["reply"]
        assert before["memory"] and before["turns"] == len(c["history"]) and before["rag_chunks"] == len(c["docs"])
        row = measure(conn, token, c["question"], stream=arm in ("shadow", "stream"), keep=True, ticket=True)
        after = measure(conn, token, keep=True)
        assert after["reused"] and after["reply"]["turns"] == len(c["history"])+1
    return dict(row, status_ns=after["complete_ns"], events=list(map(json.loads, events)))


def host(lab, out):
    cases = check(lab, out)
    assert index_files(out) == load(out/"indexes.json")["files"]
    env = environment(lab)
    assert (lab/"bin"/ENC).samefile(lab/ENC)
    folder = out/"host"
    folder.mkdir(exist_ok=True)
    for c in cases:
        for arm in arms(c["i"], False):
            name = f"{c['i']}-{arm}"
            target = folder/(name+".json")
            if target.exists():
                continue
            prefix = str(lab/name)
            session = Path(prefix+".v3")
            assert not session.exists()
            if c["history"]:
                shutil.copyfile(out/"inputs"/str(c["i"])/"seed", session)
            opts = [lab/GEN, *options(c, arm, prefix)]
            if arm == "cli":
                result = sp.run([lab/"bin/moltar-agent", *opts, "--prompt", c["question"]], env=env,
                                cwd=out, capture_output=True, check=True, timeout=240)
                row = dict(stdout=result.stdout.decode(), verification=json.loads(
                    result.stderr.split(b"[moltar] verification=")[1].splitlines()[0]))
            else:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                binary = lab/("original/bin" if arm == "old" else "bin")/(
                    "moltar-server" if arm in ("old", "off", "release") else "verified-server")
                with sp.Popen([binary, *opts, "-p", str(port)], env=env, cwd=out,
                              stdout=sp.PIPE, stderr=sp.STDOUT) as server:
                    try:
                        row = request(c, arm, server, port, port, env["MOLTAR_TOKEN"])
                    finally:
                        server.terminate()
                        trace = server.communicate(timeout=45)[0]
                assert not server.returncode, trace[-500:]
                if arm in ("shadow", "stream", "json"):
                    row["trace"] = json.loads(trace.splitlines()[-1])
            save(target, dict(row, snapshot=session.read_bytes().hex(), arm=arm, i=c["i"]))
    assert index_files(out) == load(out/"indexes.json")["files"]
    print("Host complete")


if __name__ == "__main__":
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("freeze", "prepare", "host"))
    parser.add_argument("lab", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    globals()[args.step](args.lab.resolve(), args.out.resolve())
