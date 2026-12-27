"""Check optional prompts, actual sampled tokens, delivery and V3 in fresh processes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay


def run(tools, env, tmp, flags, q, seed, notes):
    path = tmp/"state"
    log = tmp/"trace"
    opts = [*flags, "--session", path]
    if notes is not None:
        opts.append("--answer-notes" if notes else "--no-answer-notes")
    path.unlink(missing_ok=True)
    if seed:
        path.write_bytes(seed)
    cli = sp.run([tools/"moltar-agent", *opts, "--prompt", q], env=env, capture_output=True,
                 check=True, timeout=90)
    snapshot = path.read_bytes()
    assert replay.records(path)[-1] == (q, cli.stdout.decode().removesuffix("\n"))
    row = dict(notes=notes, snapshot=sha256(snapshot).hexdigest())
    routes = [(False, None), (True, None), (True, "--verify")]
    if "--rag" in flags:
        routes.append((True, "--evidence"))
    for stream, shadow in routes:
        if seed:
            path.write_bytes(seed)
        else:
            path.unlink()
        cmd = [tools/"verified-server", *opts]
        if shadow:
            cmd.extend([shadow, "shadow"])
        with log.open("wb") as out:
            start = perf_counter_ns()
            with replay.server(cmd, env, out) as conn:
                startup = perf_counter_ns()-start
                http = replay.measure(conn, None, q, stream=stream)
        trace = json.loads(log.read_bytes())
        reply = http["reply"]
        assert reply["stored"] and reply["finish_reason"] == "stop"
        assert path.read_bytes() == snapshot, (q, notes, stream, shadow, cli.stdout, reply)
        assert bytes.fromhex(trace["draft"]) == reply["response"].encode() == cli.stdout[:-1]
        assert len(trace["prompt"]) == reply["prompt_tokens"]
        assert trace["ids"][-1] == 7 and 7 not in trace["ids"][:-1]
        if shadow == "--verify":
            assert reply.pop("verification")["mode"] == "shadow"
        elif shadow == "--evidence":
            evidence = reply.pop("evidence")
            assert evidence["mode"] == "shadow"
            row["evidence"] = evidence["candidates"]
        if not stream:
            plain = reply
            tokens = trace["prompt"], trace["ids"]
            row.update(prompt=len(tokens[0]), generated=len(tokens[1])-1,
                       token_hash=sha256(json.dumps(tokens).encode()).hexdigest())
        else:
            assert reply == plain and tokens == (trace["prompt"], trace["ids"])
        if shadow:
            continue
        assert 0 <= trace["write_ns"] < trace["native_ns"] <= http["complete_ns"]
        assert 0 <= trace["retrieve_ns"] <= trace["native_ns"]
        if stream:
            assert 0 < http["first_text_ns"] <= http["complete_ns"]
            row["first"] = http["first_text_ns"]
        row["stream" if stream else "json"] = dict(
            startup=startup, complete=http["complete_ns"], native=trace["native_ns"],
            retrieve=trace["retrieve_ns"], writes=trace["write_ns"])
    return row, plain


def collect(args):
    inputs = list(replay.cases("counts"))
    expected = list(map(json.loads, (HERE/"results.jsonl").read_bytes().splitlines()))
    # Include an unchanged sum, an unsupported subgroup and an unrelated question.
    inputs.append(dict(q="What is the capital of France?", history=[]))
    with replay.models(args.data, args.ranker) as (base, env):
        for step, i in enumerate((0, 2, 3, 5, 11, 13, 17, 34, 40, 43, 44, 45, 46, 47, 48)):
            case = inputs[i]
            with TemporaryDirectory(dir=base) as d:
                tmp = Path(d)
                flags = [base/replay.GEN, "-t", "2", "-c", "3072", "--temp", "0"]
                seed = None
                if "docs" in case:
                    flags += ["--rag", "--rag-index", replay.ingest(case, base, env, tmp)]
                else:
                    flags.append("--no-rag")
                    if case["history"]:
                        data = "\n".join([*case["history"], "quit", ""]).encode()
                        sp.run([args.bin/"moltar-agent", *flags, "--session", tmp/"seed"],
                               env=env, input=data, capture_output=True, check=True, timeout=90)
                        seed = (tmp/"seed").read_bytes()
                pair = {}
                for notes in ((True, False) if step % 2 else (False, True)):
                    row, reply = run(args.bin, env, tmp, flags, case["q"], seed, notes)
                    if i < 48:
                        ref = expected[i]["after" if notes else "before"]
                        for key in ("response", "prompt_tokens", "passage_ids", "history_ids"):
                            assert reply[key] == ref.get(key, []), (i, key, reply)
                    pair[notes] = row, reply
                # No flags must give the guided count or the original history
                # branch, including every sampled token and the saved session.
                default, reply = run(args.bin, env, tmp, flags, case["q"], seed, None)
                target, expected_reply = pair["docs" in case]
                assert reply == expected_reply, i
                for key in ("token_hash", "snapshot", "evidence"):
                    assert default.get(key) == target.get(key), (i, key)
                for row, _ in pair.values():
                    yield dict(i=i, **row)


def check_delivery(rows):
    assert len(rows) == 30
    expected = list(map(json.loads, (HERE/"results.jsonl").read_bytes().splitlines()))
    checked = {}
    for row in rows:
        i = row["i"]
        pair = checked.setdefault(i, {})
        assert row["notes"] not in pair
        pair[row["notes"]] = row
        assert row["generated"] > 0 and 0 < row["first"] <= row["stream"]["complete"]
        if i != 48:
            ref = expected[i]["after" if row["notes"] else "before"]
            assert row["prompt"] == ref["prompt_tokens"]
        for route in ("stream", "json"):
            t = row[route]
            assert 0 <= t["writes"] < t["native"] <= t["complete"] and t["startup"] > 0
            assert 0 <= t["retrieve"] <= t["native"]
    assert set(checked) == {0, 2, 3, 5, 11, 13, 17, 34, 40, 43, 44, 45, 46, 47, 48}
    for i, pair in checked.items():
        if i < 44:
            assert pair[True]["evidence"] == pair[False]["evidence"]
            assert [k for k, _ in pair[True]["evidence"]] == expected[i]["before"]["passage_ids"]
        for key in ("token_hash", "snapshot"):
            assert (pair[True][key] == pair[False][key]) == (i in (0, 3, 48))


def summarize(rows):
    for notes in (False, True):
        for category in ("counts", "names"):
            block = [r for r in rows if r["notes"] == notes and r["i"] not in (0, 3, 48)
                     and (r["i"] < 44) == (category == "counts")]
            assert len(block) == (8 if category == "counts" else 4)
            metrics = dict(startup=[r["stream"]["startup"] for r in block],
                           json=[r["json"]["complete"] for r in block],
                           first=[r["first"] for r in block],
                           stream=[r["stream"]["complete"] for r in block])
            streams = [r["stream"] for r in block]
            for name in ("native", "retrieve"):
                metrics[name] = [s[name] for s in streams]
            metrics["residual"] = [s["complete"]-s["native"]+s["writes"] for s in streams]
            print(category, "on" if notes else "off", "ms",
                  {k: round(median(v)/1e6, 3) for k, v in metrics.items()},
                  "median generated", median(r["generated"] for r in block), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", help="omit to summarize stored observations")
    parser.add_argument("--bin", type=Path, default=replay.MEMORY)
    parser.add_argument("--ranker", type=Path, default=replay.MEMORY.parent/"colbert/moltar_rag_native")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    if args.data:
        rows = list(collect(args))
    else:
        rows = list(map(json.loads, (HERE/"delivery.jsonl").read_bytes().splitlines()))
    check_delivery(rows)
    summarize(rows)
    if args.data:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")))
