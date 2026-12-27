"""Run ordinary chat on a devonn test phone in a fresh, owned directory."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import secrets
import shlex
import shutil
from statistics import median
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay
sys.path.insert(0, str(HERE.parent/"verification"))
import phone

# Same eight changed counts and four name requests as the M4 diagnostic.
COMPARE = (2, 5, 11, 13, 17, 34, 40, 43, 44, 45, 46, 47)
# Also exercise both uninstrumented executables, including all three misses
# from the original experiment. IDs refer to the concatenated 48 + 20 rows.
RELEASE = (2, 5, 11, 34, 46, 59, 61, 63)
TESTS = ("test_prompt_builder", "test_session", "test_facts")


def prepare(lab, cases):
    with replay.models(lab, lab/"bin/moltar_rag_native") as (base, env):
        for i, case in enumerate(cases):
            folder = lab/"inputs"/str(i)
            folder.mkdir(parents=True)
            if "docs" in case:
                with TemporaryDirectory(dir=folder) as tmp:
                    index = replay.ingest(case, base, env, Path(tmp))
                    index.rename(folder/"index")
            else:
                seed = folder/"seed"
                data = "\n".join([*case["history"], "quit", ""]).encode()
                sp.run([lab/"bin/moltar-agent", base/replay.GEN, "--no-rag", "--session", seed],
                       env=env, input=data, capture_output=True, check=True, timeout=120)
                assert [s for s, _ in replay.records(seed)] == case["history"]
                (folder/"seed.lock").unlink(missing_ok=True)


def host(lab, cases):
    """Use identical seed bytes and indices for the token and session comparison."""
    with replay.models(lab, lab/"bin/moltar_rag_native") as (base, env):
        for i, case in enumerate(cases):
            source = lab/"inputs"/str(i)
            with TemporaryDirectory(dir=base) as tmp:
                path = Path(tmp)/"session"
                log = Path(tmp)/"trace"
                opts = [base/replay.GEN, "-t", "2", "-c", "3072", "--session", path]
                if "docs" in case:
                    index = shutil.copytree(source/"index", Path(tmp)/"index")
                    opts.extend(["--rag", "--rag-index", index])
                    before = []
                else:
                    shutil.copyfile(source/"seed", path)
                    before = replay.records(path)
                    opts.append("--no-rag")
                with log.open("wb") as out, replay.server([lab/"bin/verified-server", *opts], env, out) as conn:
                    reply = replay.measure(conn, None, case["q"], stream=True, keep=True, ticket=True)["reply"]
                trace = json.loads(log.read_bytes())
                assert reply["finish_reason"] == "stop" and reply["stored"]
                assert replay.records(path) == before + [(case["q"], reply["response"])]
                assert len(trace["prompt"]) == reply["prompt_tokens"]
                assert trace["ids"][-1] == 7 and 7 not in trace["ids"][:-1]
                digest = sha256(json.dumps([trace["prompt"], trace["ids"]]).encode()).hexdigest()
                yield dict(i=i, token_hash=digest, snapshot=phone.r.sha(path))


def request(d, lab, i, case, route, flag=None):
    history = case.get("history", [])
    local, port = [int(addr.split(":")[1]) for addr in d.cfg["link"]]
    name = f"{i + (100 if flag else 0)}-{route}"
    init = f"cp inputs/{i}/seed {name}.v3\n" if history else ""
    opts = [replay.GEN, "-t", "2", "-c", "3072", "--session", name+".v3"]
    opts += ["--no-rag"] if history else ["--rag", "--rag-index", f"inputs/{i}/index"]
    if flag:
        opts.append(flag)
    args = shlex.join(opts)
    d.health_check()
    if route == "cli":
        raw = d.remote(init + f"taskset c0 ./moltar-agent {args} --prompt " +
                       shlex.quote(case["q"]) + f" 2>{name}.trace")
        assert raw.endswith(b"\n")
        row = {"response": raw[:-1].decode()}
    else:
        token = d.cfg["secret"]
        exe = "verified-server" if route == "stream" else "moltar-server"
        cmd = init + f"""echo $$ > server.pid
export MOLTAR_TOKEN={token}
exec taskset c0 ./{exe} {args} -p {port} > {name}.trace"""
        spec = dict(history=history, docs=case.get("docs", []), question=case["q"])
        start = perf_counter_ns()
        with sp.Popen([*d.adb, "shell", "-T", d.script(cmd)], stdout=sp.PIPE, stderr=sp.STDOUT) as p:
            try:
                result = phone.r.request(spec, route, p, local, port, token)
            finally:
                d.stop()
                p.communicate(timeout=45)
        assert p.returncode == 0
        reply = result["reply"]
        assert reply["stored"] and reply["turn"] == len(history)+1 and reply["finish_reason"] == "stop"
        assert "verification" not in reply and "evidence" not in reply
        row = {k: reply[k] for k in ("response", "prompt_tokens", "history_ids", "passage_ids")}
        row.update(complete_ns=result["complete_ns"], first_ns=result["first_text_ns"])
        assert 0 < row["first_ns"] <= row["complete_ns"] <= perf_counter_ns()-start
        if route == "stream":
            trace = json.loads(d.remote(f"cat {name}.trace"))
            assert bytes.fromhex(trace["draft"]) == reply["response"].encode()
            assert len(trace["prompt"]) == reply["prompt_tokens"]
            assert trace["ids"][-1] == 7 and 7 not in trace["ids"][:-1]
            digest = sha256(json.dumps([trace["prompt"], trace["ids"]]).encode()).hexdigest()
            row.update(token_hash=digest, generated=len(trace["ids"])-1)
            for k in ("native_ns", "retrieve_ns", "write_ns"):
                row[k] = trace[k]
    path = lab/(name+".v3")
    path.write_bytes(d.remote(f"cat {name}.v3"))
    before = replay.records(lab/"inputs"/str(i)/"seed") if history else []
    assert replay.records(path) == before + [(case["q"], row["response"])]
    return dict(i=i, route=route, flag=flag, snapshot=phone.r.sha(path), **row)


def collect(lab, serial, cases):
    d = phone.device(lab, lab, serial)
    assert not d.owner.exists()
    programs = ["moltar-agent", "moltar-server", "verified-server", "moltar_rag_native", *TESTS]
    files = {f: lab/"android/bin"/f for f in programs + phone.r.LIBS}
    files.update({f: lab/f for f in phone.r.MODELS})
    staged = {f: phone.r.sha(path) for f, path in files.items()}
    assert all(staged[f] == h for f, h in phone.r.MODELS.items())
    staged.update(phone.r.index_files(lab))
    before = d.snapshot()
    d.health_check()
    secret = secrets.token_hex(24)
    dest = d.shell(f"""set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir" """)
    d.cfg = dict(before=before, serial=serial, dir=dest, secret=secret, staged=staged)
    try:
        phone.r.save(d.owner, d.cfg)
        d.owner.chmod(0o600)
        for name, path in files.items():
            d.call("push", str(path.resolve(strict=True)), dest+"/"+name)
        d.call("push", str(lab/"inputs"), dest+"/")
        d.remote("chmod 700 "+" ".join(programs))
        assert d.inventory() == staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1] == b"6-7"
        for test in TESTS:
            assert b"PASS" in d.remote("taskset c0 ./"+test)
        target = f"tcp:{40000+secrets.randbelow(20000)}"
        local = "tcp:"+d.call("forward", "tcp:0", target).decode().strip()
        d.cfg["link"] = [local, target]
        d.owner.write_text(json.dumps(d.cfg))
        assert d.cfg["link"] in d.links()
        print("Verified files, CPU affinity and native tests", file=sys.stderr, flush=True)
        for i, case in enumerate(cases):
            flags = [None]
            if i in COMPARE:
                flags.append("--answer-notes" if "history" in case else "--no-answer-notes")
                if COMPARE.index(i) % 2:
                    flags.reverse()
            for flag in flags:
                yield request(d, lab, i, case, "stream", flag)
            if i in RELEASE:
                for route in ("json", "cli"):
                    yield request(d, lab, i, case, route)
        actual = d.inventory()
        assert all(actual[f] == h for f, h in staged.items())
    finally:
        d.cleanup()


def check(rows, host_rows, results, delivery):
    """Reuse a grade only for an exact match to the same frozen request."""
    assert len(results) == 68 and [r["i"] for r in host_rows] == list(range(68))
    known = {(r["i"], r["notes"]): r for r in delivery}
    pending = {(i, "stream", None) for i in range(68)}
    pending.update((i, "stream", "--no-answer-notes" if i < 44 else "--answer-notes") for i in COMPARE)
    pending.update((i, mode, None) for i in RELEASE for mode in ("json", "cli"))
    streams = {}
    for row in rows:
        i, route, flag = row["i"], row["route"], row["flag"]
        pending.remove((i, route, flag))
        guided = flag == "--answer-notes" if flag else "passage_ids" in results[i]["before"]
        expected = results[i]["after" if guided else "before"]
        ref = known[i, guided] if flag else host_rows[i]
        assert row["snapshot"] == ref["snapshot"] and row["response"] == expected["response"], (i, route, flag)
        if route == "cli":
            continue
        for key in ("passage_ids", "history_ids", "prompt_tokens"):
            assert row[key] == expected.get(key, []), (i, route, key)
        assert 0 < row["first_ns"] <= row["complete_ns"]
        if route == "stream":
            assert row["token_hash"] == ref["token_hash"] and row["generated"] > 0, (i, flag)
            assert 0 <= row["retrieve_ns"] < row["native_ns"] <= row["complete_ns"]
            assert 0 <= row["write_ns"] < row["native_ns"]
            streams[i, flag] = row
    assert not pending
    print("Moto: 68 defaults and 12 flag comparisons match host tokens, text, IDs and V3; "
          "8 JSON and CLI repeats match")
    counts = [i for i in COMPARE if i < 44]
    for flag in ("--no-answer-notes", None):
        sample = [streams[i, flag] for i in counts]
        times = {k: round(median(r[k] for r in sample)/1e6, 2)
                 for k in ("first_ns", "complete_ns", "native_ns", "retrieve_ns")}
        print("Moto counts", flag or "default", "median ms", {k[:-3]: v for k, v in times.items()})
    for key in ("first_ns", "complete_ns"):
        delta = median(streams[i, None][key] - streams[i, "--no-answer-notes"][key] for i in counts)
        print(f"Moto counts: median paired change in {key[:-3]}: {delta/1e6:+.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path)
    parser.add_argument("serial")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    lab = args.lab.resolve()
    cases = list(replay.cases("counts")) + list(replay.cases("pairs"))
    prepare(lab, cases)
    with (lab/"host-default.jsonl").open("x") as out:
        for row in host(lab, cases):
            print(json.dumps(row, separators=(",", ":")), file=out)
    with (lab/"handset.jsonl").open("x") as out, closing(collect(lab, args.serial, cases)) as rows:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
