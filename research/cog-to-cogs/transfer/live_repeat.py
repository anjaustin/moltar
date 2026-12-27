"""Opt-in host regression on copies of the archived indexes. Never regrade a draft."""
import argparse
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "verification")]
import recount
import run as trial


def session(conn, token, action, turns):
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    conn.request("POST", "/api/" + action, b"{}", headers)
    response = conn.getresponse()
    assert response.status == 200 and json.loads(response.read()) == {"success": True, "turns": turns}


def exercise(row, work, env, args):
    case = row["case"]
    i, question = case["i"], case["question"]
    history = case["history"]
    previous = len(history)
    saved = work / "http.v3"
    cli = work / "cli.v3"
    if history:
        seed = work / "inputs" / str(i) / "seed"
        assert recount.turn(seed.read_bytes()) == history, i
        shutil.copyfile(seed, saved)
        if args.cli:
            shutil.copyfile(seed, cli)
    model = args.models / trial.GEN
    token = env["MOLTAR_TOKEN"]
    memory = args.host / "research/memory"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [memory / "moltar-server", model, *trial.options(case, "json", "http"), "-p", str(port)]
    with sp.Popen(cmd, cwd=work, env=env, stdout=sp.PIPE, stderr=sp.STDOUT) as server:
        try:
            first = trial.request(case, "json", server, port, port, token)["reply"]
            with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=240)) as conn:
                session(conn, token, "save", previous + 1)
                snapshots = [saved.read_bytes()]
                session(conn, token, "load", previous + 1)
                repeat = trial.measure(conn, token, question, stream=True, ticket=True)["reply"]
                session(conn, token, "save", previous + 2)
                snapshots.append(saved.read_bytes())
        finally:
            server.terminate()
            log = server.communicate(timeout=45)[0]
        assert not server.returncode, (i, log[-500:])
    saved.unlink()

    expected = row["host"]["reply"]
    assert first["history_ids"] == expected["history_ids"], i
    # The five seeded controls recall the cabin assignment in preference
    # to the question. All other cases recall the previous request.
    assert repeat["history_ids"] == [0], i
    for n, answer in enumerate((first, repeat), 1):
        assert answer["turn"] == previous + n and answer["stored"] and answer["finish_reason"] == "stop", i
        assert answer["passage_ids"] == expected["passage_ids"], i
        check = answer["verification"]
        assert check["mode"] == "strict" and previous not in check["history_ids"], i
        assert check["history_ids"] == expected["verification"]["history_ids"], i
        assert set(check["history_ids"]) <= set(answer["history_ids"]), i
        assert set(check["passage_ids"]) <= set(answer["passage_ids"]), i
        assert recount.turn(snapshots[n-1]) == history + [[question, answer["response"]]] * n, i
        if args.cli:
            cmd = [memory / "moltar-agent", model, *trial.options(case, "cli", "cli"), "--prompt", question]
            result = sp.run(cmd, env=env, cwd=work, capture_output=True, check=True, timeout=240)
            assert result.stdout == (answer["response"] + "\n").encode(), i
            assert json.loads(result.stderr.split(b"[moltar] verification=")[1].splitlines()[0]) == check, i
            assert cli.read_bytes() == snapshots[n-1], i
    if args.cli:
        cli.unlink()

    def delivered(reply):
        v = reply["verification"]
        return reply["response"], v["reason"], v["passage_ids"]

    assert delivered(first) == delivered(repeat), i
    matches = delivered(first) == delivered(expected)
    assert (recount.digest(snapshots[0]) == row["host"]["snapshot"]) == matches, i
    if not matches:
        assert delivered(first) == ("I can't verify the wording of the evidence.", "source", []), i
        assert all(r["verification"]["decision"] == "defer" for r in (first, repeat)), i
    return matches


def main():
    if not __debug__:
        sys.exit("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, default=trial.ROOT, help="root of the built host checkout")
    parser.add_argument("--models", type=Path, default=os.environ.get("MOLTAR_DATA_DIR", trial.ROOT / "data"))
    parser.add_argument("--cli", action="store_true", help="also compare two independent CLI invocations")
    args = parser.parse_args()
    args.host, args.models = args.host.resolve(), args.models.resolve()
    for name, digest in trial.MODELS.items():
        assert trial.sha(args.models / name) == digest, name
    manifest = recount.RAW / "indexes.json"
    assert trial.sha(manifest) == "4364253299e8f034696e1582e71e8bba5a7658b1d1af3062885201146df72f1a"
    rows = recount.ledgers()
    assert [r["case"]["i"] for r in rows] == list(range(245))
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        shutil.copytree(recount.RAW / "inputs", work / "inputs")
        assert trial.index_files(work) == trial.load(manifest)["files"]
        (work / "bin").mkdir()
        (work / "bin" / trial.ENC).symlink_to(args.models / trial.ENC)
        (work / "bin/moltar_rag_native").symlink_to(args.host / "research/colbert/moltar_rag_native")
        env = trial.environment(work)
        differences = [i for i, row in enumerate(rows) if not exercise(row, work, env, args)]
        assert trial.index_files(work) == trial.load(manifest)["files"]
    assert differences == [86]
    print("200 panel cases and 45 controls: identical answers, reasons and citations after reload.")
    print("Historical differences:", differences)


if __name__ == "__main__":
    main()
