"""Run the frozen v1 evidence counterexamples through Moltar's HTTP API."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from redteam_cases import (corpus, final_check, followup, holdout, measurements,
                           paraphrased_conflicts, transfer_check, window)

CORPUS_SHA256 = "1693f7daa91468a4b744012c2013e969215fc83b2dfcffc585dc8d0c8f2d8c37"
MODES = ("off", "shadow", "filter", "guarded")


def encoded(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def cases():
    rows = corpus()
    assert hashlib.sha256(encoded(rows)).hexdigest() == CORPUS_SHA256
    return rows


def summarize(rows, modes=MODES):
    """Keep a literal response and a numeric mention separate from correctness."""
    result = {}
    for mode in modes:
        groups = {}
        for row in rows:
            group = row.get("group", row["id"].split("/")[1])
            if group == "route":
                continue
            response = row[mode]["body"]
            answer = response["response"].strip()
            counts = groups.setdefault(group, Counter())
            counts["total"] += 1
            counts["exact"] += answer == (row["gold"] or "UNKNOWN")
            numbers = re.findall(r"[-+]?[0-9]+(?:[.][0-9]+)?", answer)
            counts["mentions_number"] += bool(numbers)
            if row["gold"]:
                counts["mentions_only_target_number"] += set(numbers) == {row["gold"]}
                if "source" in row:
                    counts["source_in_prompt"] += row["source"] in response["passage_ids"]
            if "evidence" in response:
                counts[response["evidence"]["decision"]] += 1
        result[mode] = groups
    return result


def verify(rows):
    for row in rows:
        off, shadow, filtered, guarded = [row[m]["body"] for m in MODES]
        assert all(not row[m]["body"]["stored"] and not row[m]["body"]["history_ids"]
                   and row[m]["ns"] > 0 for m in MODES)
        for mode in MODES:
            body = row[mode]["body"]
            ids = body["passage_ids"]
            assert body["passages"] == len(set(ids)) == len(ids)
            assert all(0 <= i < len(row["docs"]) for i in ids)
            if mode == "off":
                assert "evidence" not in body
            else:
                assert body["evidence"]["mode"] == mode
        assert off == {k: v for k, v in shadow.items() if k != "evidence"}
        info = guarded["evidence"]
        assert info["candidates"] == filtered["evidence"]["candidates"] == shadow["evidence"]["candidates"]
        if info["candidates"]:
            assert [i for i, _ in info["candidates"]] == off["passage_ids"]
            assert shadow["evidence"]["decision"] == "observe"
        else:
            assert filtered["evidence"]["decision"] == shadow["evidence"]["decision"] == "bypass"
        decision = filtered["evidence"]["decision"]
        if decision in ("defer", "bypass"):
            assert off == {k: v for k, v in filtered.items() if k != "evidence"}
        elif decision == "abstain":
            assert filtered["response"] == "UNKNOWN" and filtered["finish_reason"] == "abstain"
            assert not filtered["prompt_tokens"] and not filtered["passage_ids"]
        else:
            assert decision == "select"
            assert filtered["passage_ids"] == [max(info["candidates"], key=lambda pair: pair[1])[0]]
        if info["decision"] in ("abstain", "defer"):
            assert guarded["response"] == "UNKNOWN" and guarded["finish_reason"] == "abstain"
            assert not guarded["prompt_tokens"] and not guarded["passage_ids"]
            assert (info["decision"] == "defer") == (filtered["evidence"]["decision"] == "defer")
        else:
            assert info["decision"] in ("bypass", "select")
            assert guarded == {**filtered, "evidence": {**filtered["evidence"], "mode": "guarded"}}


def check_guard(rows):
    """Regression assertions for the revised policy, separate from historical protocol checks."""
    for row in rows:
        if row.get("group") == "route":
            continue
        body = row["guarded"]["body"]
        action = body["evidence"]["decision"]
        if row["gold"] is None:
            assert action in ("abstain", "defer") and body["response"] == "UNKNOWN", row["id"]
        elif action == "select":
            selected, = body["passage_ids"]
            if "source" in row:
                assert selected == row["source"], row["id"]
            assert row["gold"] in row["docs"][selected], row["id"]
        if row.get("edit") in ("direct", "replacement") or row["id"].endswith("/control"):
            assert action == "select", row["id"]


def run(rows, server, select, out, *, exploratory=False):
    import evaluate as ev

    for mode in MODES:
        with server(mode) as port:
            for i, row in enumerate(rows):
                select(i)
                row[mode] = ev.ask(port, row["question"])
        out.write_bytes(encoded(rows))
    verify(rows)
    if not exploratory:
        check_guard(rows)
    print(f"{len(rows)} cases, {len(rows)*len(MODES)} responses; protocol checks passed")
    print(json.dumps(summarize(rows), indent=2))


def main():
    import evaluate as ev

    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--server", type=Path, default=ev.COLBERT.parent/"memory/moltar-server")
    parser.add_argument("--rag", type=Path, default=ev.COLBERT/"moltar_rag_native")
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--followup", action="store_true", help="Separate exploratory suffix edits")
    group.add_argument("--pairs", action="store_true", help="Additional subject and relation pairs")
    group.add_argument("--final", action="store_true", help="Host-only transfer after guard changes")
    group.add_argument("--measurements", action="store_true", help="Unit and quantity regression pairs")
    group.add_argument("--transfer", action="store_true", help="Host-only transfer after the unit checks")
    group.add_argument("--window", action="store_true", help="Duplicate sources and a sixth conflicting passage")
    group.add_argument("--paraphrases", action="store_true", help="Exploratory conflicts with different wording")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = cases()
    if args.followup:
        rows = list(followup())
    elif args.pairs:
        rows = list(holdout())
    elif args.final:
        rows = list(final_check())
    elif args.measurements:
        rows = list(measurements())
    elif args.transfer:
        rows = list(transfer_check())
    elif args.window:
        rows = list(window())
    elif args.paraphrases:
        rows = list(paraphrased_conflicts())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = dict(os.environ, TMPDIR=tmp, MOLTAR_RAG_BASE=tmp, LLAMA_ARG_N_GPU_LAYERS="0")
        env.pop("MOLTAR_TOKEN", None)
        (root/ev.COL).symlink_to((args.data/ev.COL).resolve())
        (root/"moltar_rag_native").symlink_to(args.rag.resolve())

        def ingest(pool, text, i):
            (root/"text").write_text(text, encoding="utf-8")
            subprocess.run([args.rag, "ingest", root/"text", pool, "native", root/ev.COL],
                           env=env, stdout=subprocess.DEVNULL, check=True, timeout=120)

        def select(i):
            (root/"active").unlink(missing_ok=True)
            (root/"active").symlink_to(root/"indices"/str(i))

        ev.prepare(root, rows, ingest)
        run(rows, lambda mode: ev.host_server(args, root/"active", env, mode), select, args.out,
            exploratory=args.paraphrases)


if __name__ == "__main__":
    main()
