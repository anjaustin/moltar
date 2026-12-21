"""Compare the production ranker to fixed passage labels. Requires the real model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess as sp
import tempfile
import time

# Zero-based IDs for the 50 chunks in filename order. The initial labels
# were exploratory. Follow-up labels predate scoring on the audited build.
INITIAL = [
    (31, "How fast is LLM inference on the Moto G Power?"),
    (35, "What is the ColBERT embedding model?"),
    (32, "Why did stopping Android framework improve performance?"),
    (4, "What does taskset do?"),
    (2, "How does Linux cache file data?"),
    (4, "How do you set CPU affinity?"),
    (17, "How many cores does the Dimensity 930 have?"),
    (16, "What does NEON do?"),
    (21, "How many weights in a Q4_0 block?"),
    ([21, 22], "What is the difference between Q4_0 and Q8_0?"),
    (27, "How does speculative decoding speed up inference?"),
    (28, "How large is the KV cache?"),
    (23, "What is the purpose of a GGUF file?"),
    (36, "Which GPU does the Moto G Power have?"),
    (41, "How do you measure similarity of two vectors?"),
    (37, "What is LCVDB?"),
    (47, "How does ColBERT late interaction work?"),
    (48, "What is an inverted file index?"),
    (31, "How fast is LFM2-350M Q4_0 on the Moto G Power with Moltar?"),
    (45, "How do embeddings represent text?"),
]
FOLLOWUP = [
    (0, "What layers does Android add on top of the Linux kernel?"),
    (1, "How does mmap differ from calling read on a file?"),
    (3, "Which process is the parent of Android applications?"),
    (5, "What is Magisk?"),
    (6, "Which Linux frequency governor keeps a CPU at maximum frequency?"),
    (7, "How does the OOM killer choose a process?"),
    (8, "What does ADB stand for?"),
    (9, "Which package manager does Termux use?"),
    (10, "When was the Cortex-A78 released?"),
    (11, "Is the Cortex-A55 pipeline in order?"),
    (12, "What are SDOT and UDOT used for on ARMv8.2?"),
    (13, "What is the theoretical bandwidth of dual-channel LPDDR4X?"),
    (14, "How large is a private L2 cache on the A78?"),
    (15, "What is the job of the DynamIQ Shared Unit?"),
    (18, "Why does memory bandwidth limit the speed of token generation?"),
    (19, "What does DVFS stand for in mobile power management?"),
    (20, "Why quantize a model's weights to fewer bits?"),
    (24, "Can a single model use different precision in different layers?"),
    (25, "How are input activations quantized in the row-scaled kernel?"),
    (26, "Which lemma explains distance preservation by random projection?"),
    (29, "What does lower perplexity indicate?"),
    (30, "Which Motorola phone is Moltar designed for?"),
    (33, "Which optimizations were in the custom llama.cpp fork?"),
    (34, "What does the hybrid LFM2 architecture combine?"),
    (38, "What did the project's boot script do at startup?"),
    (39, "Which Android NDK toolchain is used for cross-compilation?"),
    (40, "How is the HNSW graph organized?"),
    (42, "What trade-off does approximate nearest neighbor search make?"),
    (43, "What is the full name of ColBERT?"),
    (44, "How does product quantization compress vectors?"),
    (46, "How does retrieval-augmented generation use external knowledge?"),
    (49, "What is scalar quantization in vector search?"),
]

# Separate corpus and labels fixed before the first run on the replacement.
FRESH = [
    ("The conservation lab freezes old maps for two days to remove insects.",
     "How long are maps kept frozen?"),
    ("Pine Street Library lends telescopes for a week with a refundable deposit.",
     "Where could I borrow equipment to look at stars?"),
    ("Riverside Observatory cancels public stargazing when clouds cover the sky.",
     "What weather causes the observatory to cancel an event?"),
    ("On Saturdays the harbor ferry allows bicycles only on the upper deck.",
     "Where on the ferry can I leave a bike at the weekend?"),
    ("North Park hosts a free bicycle repair workshop each Wednesday morning.",
     "When can I get a puncture repaired at the park?"),
    ("The museum sells replica maps of the harbor in its ground-floor shop.",
     "Where are copies of the harbor map sold?"),
    ("The night bus to Pine Street stops outside the museum after eleven.",
     "Where does the late bus to Pine Street pick people up?"),
    ("For overnight parking near the harbor, buy a permit at the ferry office.",
     "Who issues permits to leave a car by the harbor at night?"),
]


def evaluate(args, root):
    digest = hashlib.sha256()
    with args.model.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    assert digest.hexdigest() == "82e64c8fbd047a5ac7187be5f7d11bddc122c190a7bfcbd8bbfece42bc8fa5e7"
    text = root/"input.txt"
    index = root/"index"

    env = dict(os.environ, TMPDIR=str(root))

    def run(op, path):
        result = sp.run([args.rag, op, path, index, args.embed, args.model],
                        text=True, capture_output=True, timeout=180, env=env)
        assert not result.returncode, (op, path, result.stderr[-900:])
        return result

    def rank(question, count):
        text.write_text(question)
        start = time.monotonic_ns()
        result = run("query", text)
        elapsed = time.monotonic_ns() - start
        lines = [list(map(int, line.split("|"))) for line in result.stdout.splitlines()]
        assert len(lines) == min(5, count) and result.stdout.endswith("\n")
        assert all(len(row) == 3 and row[0] == i and 0 <= row[2] < count
                   for i, row in enumerate(lines, 1))
        assert len(set(row[2] for row in lines)) == len(lines)
        assert lines == sorted(lines, key=lambda row: (-row[1], row[2]))
        return dict(question=question, top=[row[2] for row in lines], scores=[row[1] for row in lines],
                    search_us=int(re.search(r"in (\d+) us", result.stderr)[1]), wall_ns=elapsed)

    def group(questions, count):
        rows = []
        for target, q in questions:
            row = rank(q, count)
            row["target"] = [target] if isinstance(target, int) else target
            rows.append(row)
        return dict(first=sum(r["top"][0] in r["target"] for r in rows),
                    top5=sum(bool(set(r["top"]) & set(r["target"])) for r in rows),
                    median_us=statistics.median(r["search_us"] for r in rows), results=rows)

    def verify_worker(rows, count):
        # Compare every ranked ID, score and passage byte with independent
        # single-query invocations, then repeat a query after unrelated ones.
        requests = bytearray()
        expected = bytearray()
        for seq, row in enumerate(rows + rows[:1], 1):
            text = row["question"].encode()
            requests.extend(struct.pack("=II", seq, len(text)) + text)
            snapshot = bytearray(f"MOLTAR1|{count}\n".encode())
            for rank, (score, doc) in enumerate(zip(row["scores"], row["top"]), 1):
                data = (index/f"chunk_{doc}.txt").read_bytes()
                snapshot.extend(f"{rank}|{score}|{doc}|{len(data)}\n".encode() + data + b"\n")
            expected.extend(struct.pack("=II", seq, len(snapshot)) + snapshot)
        result = sp.run([args.rag, "worker", "query", index, args.model, "5"],
                        input=requests, capture_output=True, timeout=180, env=env)
        assert result.returncode == 0 and result.stdout == expected, result.stderr[-900:]

    for source in sorted(Path(__file__).with_name("knowledge").glob("*.txt")):
        run("ingest", source)
    assert (index/"manifest.txt").read_text() == "50\n"
    report = dict(gguf_sha256=digest.hexdigest(), bytes=sum(p.stat().st_size for p in index.glob("*.emb")),
                  initial=group(INITIAL, 50), followup=group(FOLLOWUP, 50))
    if str(args.embed) == "native":
        verify_worker(report["initial"]["results"] + report["followup"]["results"], 50)
    index = root/"fresh"
    for doc, _ in FRESH:
        text.write_text(doc)
        run("ingest", text)
    report["fresh"] = group([(i, q) for i, (_, q) in enumerate(FRESH)], len(FRESH))
    if str(args.embed) == "native":
        verify_worker(report["fresh"]["results"], len(FRESH))
    index = root/"multiline"
    for a, b in [("Maple", "Cedar"), ("Cedar", "Maple")]:
        text.write_text(f"Red team room:\n{a}\nBlue team room:\n{b}")
        run("ingest", text)
    report["multiline"] = [rank(q, 2) for q in (
        "Which room is assigned to the red team, Maple or Cedar?", "Which team has room Maple?",
        "The red team meets in Cedar.", "The blue team meets in Cedar.")]
    if str(args.embed) == "native":
        verify_worker(report["multiline"], 2)
        # The independent TSV extractor's 4271 reference is CPU-specific.
        # Pin both sides of this fixture; the rankings above still exercise
        # the requested backend, including Metal on supported hosts.
        env["LLAMA_ARG_N_GPU_LAYERS"] = "0"
        index = root/"evidence"
        text.write_text("The Junco battery weighs 67 kg.")
        run("ingest", text)
        checks = []
        for ending in ("", "\n", "\r\n", "?", "?\n"):
            text.write_bytes(("How heavy is the Junco battery"+ending).encode())
            result = run("evidence", text)
            rank_id, score, doc, margin = map(int, result.stdout.strip().split("|"))
            assert (rank_id, doc, margin) == (1, 0, 4271), (ending, result.stdout)
            checks.append(dict(ending=ending, score=score, margin=margin))
        assert len({r["score"] for r in checks[:3]}) == 1
        report["evidence_query_endings"] = checks
        cmd = [args.rag, "worker", "evidence", index, args.model, "5"]
        requests, replies = bytearray(), bytearray()
        doc = (index/"chunk_0.txt").read_bytes()
        for seq, row in enumerate(checks, 1):
            question = ("How heavy is the Junco battery" + row["ending"]).encode()
            requests.extend(struct.pack("=II", seq, len(question)) + question)
            answer = f'MOLTAR1|1\n1|{row["score"]}|0|4271|{len(doc)}\n'.encode() + doc + b"\n"
            replies.extend(struct.pack("=II", seq, len(answer)) + answer)
        result = sp.run(cmd, input=requests, capture_output=True, timeout=60, env=env)
        assert result.returncode == 0 and result.stdout == replies
        # An incomplete or invalid request must not publish a response.
        for bad in (b"x", struct.pack("=II", 1, 0), struct.pack("=II", 1, 4097),
                    struct.pack("=II", 2, 1) + b"x", struct.pack("=II", 1, 2) + b"x",
                    struct.pack("=II", 1, 1) + b"\0"):
            result = sp.run(cmd, input=bad, capture_output=True, timeout=60, env=env)
            assert result.returncode == 1 and not result.stdout
    print(json.dumps(report, indent=2))
    assert report["initial"]["first"] >= 17 and report["initial"]["top5"] == 20
    assert report["followup"]["first"] >= 30 and report["followup"]["top5"] == 32
    assert report["fresh"]["first"] == report["fresh"]["top5"] == len(FRESH)
    assert all(r["scores"][0] != r["scores"][1] for r in report["multiline"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O; checks use assertions")
    parser = argparse.ArgumentParser()
    for name in ("rag", "embed", "model"):
        parser.add_argument("--"+name, required=True, type=Path)
    with tempfile.TemporaryDirectory() as directory:
        evaluate(parser.parse_args(), Path(directory))
