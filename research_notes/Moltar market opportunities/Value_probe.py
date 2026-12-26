"""Read-only economic controls for Value.md. Python 3.9+, no packages or device.

Run from the checkout with python3 -I -B -S "research_notes/Moltar market
opportunities/Value_probe.py" [path/to/moltar-determinism-eb11543.zip].
The archive is optional; the FTS5 control needs SQLite built with FTS5.
No archive members are extracted, imported or run.
"""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import statistics
import zipfile


OUTER = "f072b072a1d428099c1a0f39867df798f8576a24475bf68831dbd4f3270f8e6e"
INNER = "5a4c98c2bd357d650f2ed658d9a386c41aea8655b0f55a6ae151b3ec4aacc56a"
# Canonical JSON SHA-256 of the FOLLOWUP, INITIAL, and FRESH literals. Pinning the
# parsed label data rather than the whole test file keeps runner-only edits from
# invalidating this control; the literals are unchanged from the original study.
LABELS = "da37051024bab097df46853ef0b12a9455bd9332586bbac1eac4dfd86799fa98"
CORPUS = "e6032e0ba72a13c6c2381d5174ada946818891b1f25f0a9bb9d50dfc42ca9fe2"
# LiquidAI pinned Q4_0 artifacts in Value_sources.psv V01, V02; not in ZIP.
MODELS = {
    "LFM2-350M-Q4_0.gguf": (219306944, "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796"),
    "LFM2-ColBERT-350M-Q4_0.gguf": (218404448, "82e64c8fbd047a5ac7187be5f7d11bddc122c190a7bfcbd8bbfece42bc8fa5e7"),
}
TARGETS = (1, 10, 100, 1000)


def check(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected input digest; use the pinned evidence and checkout.")


def load_rows(path):
    with path.open("rb") as src:
        data = src.read(2_000_000)  # both pinned inputs are smaller
    if hashlib.sha256(data).hexdigest() == OUTER:
        with zipfile.ZipFile(io.BytesIO(data)) as outer:
            data = outer.read("moltar-determinism/moltar-evidence-eb11543.zip")
    check(data, INNER)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        prefix = "moltar-evidence/"
        hashes = archive.read(prefix + "logs/final-device-hashes").decode().splitlines()
        for name, (_, digest) in MODELS.items():
            if f"{digest}  {name}" not in hashes:
                raise ValueError("Unexpected model identity")
        rows = []
        for member in ("final/phone.json", "transfer-phone.json"):
            rows.extend(json.loads(archive.read(prefix + member)))
    if len(rows) != 100:
        raise ValueError("Unexpected number of cases")
    return rows


def size(obj):
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def payload(rows):
    # Match the archived order; each case's active index is selected externally.
    # Model one format for distributing source text and the ordered index lists.
    docs = list(dict.fromkeys(d for r in rows for d in r["docs"]))
    ids = {d: i for i, d in enumerate(docs)}
    indices = [[ids[d] for d in r["docs"]] for r in rows]
    pack = size({"docs": docs, "indices": indices})
    model = sum(b for b, _ in MODELS.values())
    q = sum(size({"message": r["question"]}) for r in rows)
    a = sum(size(r["off"]["body"]) for r in rows)
    text = sum(len(r["question"].encode()) + len(r["off"]["body"]["response"].encode())
               for r in rows)
    # Compare identical uncompressed exchanges to fixed downloads on one link.
    # Whole passes of this exact mix. No app bytes, refresh or metered fallback.
    def counts(fixed, per_pass):
        return {k: len(rows) * ((fixed * k + per_pass - 1) // per_pass) for k in TARGETS}

    return dict(turns=len(rows), unique_documents=len(docs),
                unique_indices=len(set(map(tuple, indices))),
                unique_questions=len({r["question"] for r in rows}),
                model_B=model, pack_B=pack,
                requests_B=q, replies_B=a, json_B=q+a, text_only_B=text,
                turns_json=counts(model+pack, q+a), turns_text=counts(model+pack, text),
                turns_json_pack_only=counts(pack, q+a),
                turns_json_one_full_refresh=counts(2*(model+pack), q+a),
                max_recurring_local_B_per_turn={k: (q+a) / (len(rows)*k) for k in TARGETS})


def timings(rows):
    times = [r["off"]["ns"] for r in rows]
    avg = sum(times)/len(times)/1e9
    return dict(n=len(rows), mean_s=avg, median_s=statistics.median(times)/1e9,
                required_other_mean_s={k: k*avg for k in TARGETS},
                wait_only_extra_mean_s={k: (k-1)*avg for k in TARGETS})


def lexical(docs, questions, tokenizer):
    # One BM25 baseline and its stemming variant. No product code is imported.
    db = sqlite3.connect(":memory:")
    try:
        db.execute("PRAGMA page_size=4096")
        db.execute(f"CREATE VIRTUAL TABLE d USING fts5(text, tokenize='{tokenizer}')")
        db.executemany("INSERT INTO d(rowid,text) VALUES(?,?)", enumerate(docs))
        db.execute("INSERT INTO d(d) VALUES('optimize')")
        db.commit()
        result = {"logical_database_B": 4096*db.execute("PRAGMA page_count").fetchone()[0]}
        for name, pairs in questions.items():
            first = top5 = 0
            misses = []
            for target, q in pairs:
                terms = dict.fromkeys(re.findall("[a-z0-9]+", q.lower()))
                query = " OR ".join(f'"{t}"' for t in terms)
                ranks = [i for i, in db.execute(
                    "SELECT rowid FROM d WHERE d MATCH ? ORDER BY bm25(d),rowid LIMIT 5",
                    (query,))]
                wanted = {target} if isinstance(target, int) else set(target)
                first += bool(wanted.intersection(ranks[:1]))
                top5 += bool(wanted.intersection(ranks))
                if not wanted.intersection(ranks[:1]):
                    misses.append(target)
            result[name] = dict(n=len(pairs), first=first, top5=top5, missed_first_ids=misses)
        return result
    finally:
        db.close()


def fts():
    base = Path(__file__).resolve().parents[2] / "research" / "colbert"
    raw = (base / "test_retrieval.py").read_bytes()
    tests = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(raw).body
             if isinstance(n, ast.Assign) and n.targets[0].id in ("FOLLOWUP", "INITIAL", "FRESH")}
    check(json.dumps(tests, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(), LABELS)
    files = [p.read_bytes() for p in sorted((base/"knowledge").glob("*.txt"))]
    check(b"".join(files), CORPUS)
    docs = [p.decode().strip() for f in files for p in f.strip().split(b"\n\n")]
    if len(docs) != 50:
        raise ValueError("Unexpected paragraph count")
    fresh = tests.pop("FRESH")
    fresh_queries = {"FRESH": [(i, q) for i, (_, q) in enumerate(fresh)]}
    result = {"sqlite_version": sqlite3.sqlite_version}
    for tokenizer in ("unicode61", "porter unicode61"):
        result[tokenizer] = dict(
            knowledge=lexical(docs, tests, tokenizer),
            separate=lexical([d for d, _ in fresh], fresh_queries, tokenizer))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--skip-fts", action="store_true", help="Only run the archive controls")
    args = parser.parse_args()
    output = {}
    if args.archive:
        cases = load_rows(args.archive)
        output["payload"] = payload(cases)
        output["phone_ordinary"] = dict(all=timings(cases), challenge=timings(cases[:60]),
                                        audit=timings(cases[60:76]), transfer=timings(cases[76:]))
    if not args.skip_fts:
        output["fts5"] = fts()
    if not output:
        parser.error("supply an archive or enable FTS5")
    print(json.dumps(output, indent=2))
