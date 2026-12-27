"""Replay the two frozen 100-case panels with today's strict host CLI."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "verification")]
import integrity
import recount
import run as trial


def replay(name, cases, rows, manifest_hash, args, work):
    archive = trial.ROOT / "build/cog-to-cogs" / name
    manifest = archive / "indexes.json"
    assert trial.sha(manifest) == manifest_hash, name
    files = trial.load(manifest)["files"]
    root = work / name
    shutil.copytree(archive / "inputs", root / "inputs")
    assert trial.index_files(root) == files
    assert len(cases) == len(rows) == 116
    env = trial.environment(work)
    for i, case in enumerate(cases[:100]):
        assert case["i"] == rows[i]["i"] == i
        if name == "verification":
            host = rows[i]
            assert host["platform"] == "host"
            expected = host["check"]
        else:
            host = rows[i]["host"]
            expected = host["reply"]["verification"]
        assert expected["reason"] == case["reason"] and expected["decision"] != "defer"
        session = root / f"{i}.v3"
        if case["history"]:
            seed = root / "inputs" / str(i) / "seed"
            assert recount.turn(seed.read_bytes()) == case["history"], (name, i)
            shutil.copyfile(seed, session)
        opts = trial.options(case, "cli", str(i))
        if name == "coverage" and i < 32:  # Original cabin settings.
            opts[:4] = ["-t", "3", "-c", "2048"]
        command = [args.host / "research/memory/moltar-agent", args.models / trial.GEN,
                   *opts, "--prompt", case["question"]]
        result = subprocess.run(command, env=env, cwd=root, capture_output=True, check=True, timeout=240)
        check = json.loads(result.stderr.split(b"[moltar] verification=")[1].splitlines()[0])
        assert result.stdout == (case["expected"] + "\n").encode(), (name, i, result.stdout)
        assert check == expected, (name, i, check, expected)
        assert trial.sha(session) == host["snapshot"], (name, i)
    assert trial.index_files(root) == files
    print(f"{name}: 100/100 answers, decisions, citations and V3 snapshots; 50/50 pairs")


def main():
    if not __debug__:
        sys.exit("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, default=trial.ROOT)
    parser.add_argument("--models", type=Path, default=os.environ.get("MOLTAR_DATA_DIR", trial.ROOT / "data"))
    args = parser.parse_args()
    args.host, args.models = args.host.resolve(), args.models.resolve()
    for name, digest in trial.MODELS.items():
        assert trial.sha(args.models / name) == digest, name
    for name, digest in integrity.HASHES.items():
        assert trial.sha(integrity.HERE / name) == digest, name
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "bin").mkdir()
        (work / "bin" / trial.ENC).symlink_to(args.models / trial.ENC)
        (work / "bin/moltar_rag_native").symlink_to(args.host / "research/colbert/moltar_rag_native")
        replay("verification", integrity.ledger("cases.jsonl"), integrity.ledger("answers.jsonl")[::2],
               "7e293ce8b1a6c8020ce4777042c95e37f8e64759398e7fc4898c734518feca0b", args, work)
        replay("coverage", *recount.ledgers(),
               "04eb7ed221d421b699b14e4f8f66cf01aa5538b133347ab61e95183c3410c297", args, work)


if __name__ == "__main__":
    main()
