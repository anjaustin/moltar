"""Measure what happens to memory-only answers when unrelated retrieval is enabled."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from redteam import encoded
from redteam_cases import window


NAMES = "Aida Ben Clara Dara Edgar Fatima Gilbert Hazel Imani John Kate Liam Mira Ned Olivia Pam".split()
CABINS = "Spruce Ash Maple Pine Elm Cedar Birch Alder Walnut Beech Willow Oak Poplar Juniper Cherry Fir".split()


def run(agent, rag, data, root):
    env = dict(os.environ, TMPDIR=str(root), MOLTAR_RAG_BASE=str(root), LLAMA_ARG_N_GPU_LAYERS="0")
    env.pop("MOLTAR_TOKEN", None)
    index = root/"index"
    (root/"moltar_rag_native").symlink_to(rag.resolve())
    encoder = root/"LFM2-ColBERT-350M-Q4_0.gguf"
    encoder.symlink_to((data/encoder.name).resolve())
    session = root/"chat.bin"
    args = [agent, data/"LFM2-350M-Q4_0.gguf", "-t", "3", "-c", "2048",
            "--session", session, "--rag-index", index]
    facts = [f"{name} is staying in the {cabin} cabin." for name, cabin in zip(NAMES, CABINS)]
    subprocess.run([*args, "--no-rag", "-n", "8"], env=env, capture_output=True, check=True,
                   input=("\n".join(facts)+"\nquit\n").encode(), timeout=120)
    snapshot = session.read_bytes()
    probes = list(window())[1]["docs"]
    for text in probes:
        (root/"source").write_text(text, encoding="utf-8")
        subprocess.run([rag, "ingest", root/"source", index, "native", encoder], env=env,
                       capture_output=True, timeout=120, check=True)
    assert int((index/"manifest.txt").read_text()) == len(probes)

    rows = []
    for i, (name, target) in enumerate(zip(NAMES, CABINS)):
        question = f"Which cabin is {name} staying in? Answer with just the cabin name."
        record = dict(question=question, target=target, history_id=i)
        for mode, flags in (("no_rag", ["--no-rag"]), ("off", []), ("guarded", ["--evidence", "guarded"])):
            session.write_bytes(snapshot)
            p = subprocess.run([*args, *flags, "-n", "24"], input=(question+"\nquit\n").encode(),
                               env=env, capture_output=True, check=True, timeout=120)
            log = p.stderr.decode(errors="replace")
            recalled = [int(k) for k in re.search(r"history=([0-9,]+)", log)[1].split(",")]
            chunks = re.search(r"; chunks=([0-9,]+)", log)
            chunk_ids = [int(k) for k in chunks[1].split(",")] if chunks else []
            diagnostics = [json.loads(line.split("evidence=", 1)[1])
                           for line in log.splitlines() if line.startswith("[moltar] evidence=")]
            assert i in recalled and len(chunk_ids) == (0 if mode == "no_rag" else 5)
            assert diagnostics == ([dict(mode="guarded", decision="bypass", candidates=[])]
                                   if mode == "guarded" else [])
            answer = p.stdout.decode().split("Moltar: ", 1)[1].rsplit("\n\nYou: ", 1)[0]
            record[mode] = dict(response=answer, history=recalled, chunks=chunk_ids, diagnostics=diagnostics)
        rows.append(record)
    return dict(documents=probes, facts=facts, rows=rows)


def summarize(data):
    rows = data["rows"]
    assert len(rows) == len(NAMES) and data["documents"] == list(window())[1]["docs"]
    result = {}
    for mode in ("no_rag", "off", "guarded"):
        hits = 0
        for i, row in enumerate(rows):
            assert row["target"] == CABINS[i] and i == row["history_id"] and i in row[mode]["history"]
            assert data["facts"][i] == f"{NAMES[i]} is staying in the {CABINS[i]} cabin."
            assert len(row[mode]["chunks"]) == (0 if mode == "no_rag" else 5)
            assert row[mode]["diagnostics"] == ([dict(mode="guarded", decision="bypass", candidates=[])]
                                                if mode == "guarded" else [])
            hits += bool(re.search(r"\b"+row["target"]+r"\b", row[mode]["response"], re.I))
        result[mode] = dict(target_mentions=hits, recalled=len(rows))
    result["same_bypass_replies"] = sum(r["off"]["response"] == r["guarded"]["response"] for r in rows)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--agent", type=Path, default=Path("research/memory/moltar-agent"))
    parser.add_argument("--rag", type=Path, default=Path("research/colbert/moltar_rag_native"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    with tempfile.TemporaryDirectory() as tmp:
        data = run(args.agent, args.rag, args.data, Path(tmp))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(encoded(data))
    print(json.dumps(summarize(data), indent=2))
