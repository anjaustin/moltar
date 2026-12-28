"""Locked host check of the compiled reader and actual HTTP delivery."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MEMORY = HERE.parents[1]/"memory"
sys.path.insert(0, str(HERE.parent/"adaptation"/"experience"/"recovery"))
import validation as v
sys.path.insert(0, str(HERE.parent/"reliability"))
from replay import GEN, LOCKS, measure, models, server


def cases():
    buses, times = v.available()
    previous, guards = v.cases()
    for bus, text in ([(x["route"], x["body"]) for x in previous] +
                      [(b, s) for b, s, _ in guards]):
        buses.add(bus)
        buses.update(re.findall(r"\b[0-9]{3,4}\b", text))
        times.update(v.e.CLOCK.findall(text))
    pool = [str(i) for i in range(1000, 10000) if str(i) not in buses]
    clocks = sorted({f"{h:02}:{m:02}" for h in range(24) for m in range(60)} - times)
    rng = Random(21983)
    rng.shuffle(pool)
    rng.shuffle(clocks)
    rows = []
    for twins in v.p0.d.SEEN + v.p0.d.NEW + v.d.ADDITIONAL:
        for slot, wording in enumerate(twins):
            bus, other = pool.pop(), pool.pop()
            a, b, x, y = (clocks.pop() for _ in range(4))
            question = rng.choice(("When", "What time")) + f" does bus {bus} "
            question += rng.choice(("depart?", "leave?", "leave now?", "depart now?"))
            for left, right, extra in ((a, b, x), (a, b, y), (b, a, x)):
                line = f"Bus {bus} {wording.format(left, right)}."
                context = f"Bus {other} leaves at {extra}."
                text = f"{context} {line}" if int(bus) % 2 else f"{line} {context}"
                rows.append((f"{text} {question} Answer only HH:MM.", (left, right)[slot]))
    bus, other = pool.pop(), pool.pop()
    a, b = clocks.pop(), clocks.pop()
    literal = f"Bus {bus} leaves at {a}."
    revision = f"Bus {bus} moved to {a} from {b}."
    for text, expected in (
        (literal, a), (literal+" "+literal, a), (f"Bus {other} leaves at {a}.", "UNKNOWN"),
        (literal+f" Bus {bus} leaves at {b}.", "CONFLICT"),
        (literal+" "+revision, "ABSTAIN"), (revision+" "+revision, "ABSTAIN"),
        (revision+" Service cancelled.", "ABSTAIN"), (revision+" Not confirmed.", "ABSTAIN"),
        (f"Bus {bus} might leave at {a}.", "ABSTAIN"),
        (f"Bus {bus} leaves at {a} on school days only.", "ABSTAIN"),
        (f"Bus {bus} leaves at {a} unless rerouted.", "ABSTAIN"),
        (f"Bus {bus} leaves at the earlier of {a} and {b}.", "ABSTAIN"),
    ):
        rows.append((f"{text} When does bus {bus} leave? Answer only HH:MM.", expected))
    rows.extend((q, None) for q in (
        f"{revision} Where does bus {bus} go?",
        f"{revision} What time does bus {bus} leave? Also give the fare.",
        f"{revision} When did bus {bus} leave yesterday?",
        "What is the capital of France?",
    ))
    assert len(rows) == len(set(x for x, _ in rows)) == 88
    return rows


def manifest(rows):
    sources = [HERE/n for n in ("host.py", "PROTOCOL.md", "export.py")]
    sources += [MEMORY/n for n in ("departure.h", "departure_forms.h", "chat.h", "chat.c",
                                    "moltar-agent.c", "moltar-server.c", "test_departure.c")]
    return dict(parent=v.locked(), model=LOCKS[GEN], inputs=v.e.digest(rows),
                sources={p.name: sha256(p.read_bytes()).hexdigest() for p in sources})


def collect(data, dest, rows, freeze):
    cmd = [MEMORY/"test_departure", "--batch"]
    raw = subprocess.check_output(cmd, text=True, input="".join(q+"\n" for q, _ in rows))
    answers = raw.splitlines()
    assert len(answers) == len(rows)
    with models(data, MEMORY.parent/"colbert/moltar_rag_native") as (base, env), ExitStack() as stack:
        cmd = [MEMORY/"moltar-server", base/GEN, "--no-memory", "--no-rag"]
        clients = {name: stack.enter_context(server(cmd+flags, env)) for name, flags in
                   (("plain", ["--no-departure-recovery"]), ("default", []))}
        with dest.open("x") as out:
            print(v.e.compact(dict(freeze=freeze)), file=out)
            for i, (message, _) in enumerate(rows):
                row = dict(i=i, reader=answers[i])
                for name in (clients if i % 2 else reversed(clients)):
                    conn = clients[name]
                    one = measure(conn, None, message, keep=True)
                    two = measure(conn, None, message, stream=True, keep=True)
                    reply = one["reply"]
                    assert reply == two["reply"] and reply["finish_reason"] == "stop"
                    assert not reply["stored"] and not reply["history_ids"] and not reply["passage_ids"]
                    row[name] = dict(text=reply["response"], basis=reply.get("departure"),
                                     tokens=reply["prompt_tokens"], deltas=len(two["delta_ns"]),
                                     first=two["first_text_ns"], stream=two["complete_ns"],
                                     json=one["complete_ns"])
                print(v.e.compact(row), file=out, flush=True)


def report(path, rows, freeze):
    header, *data = map(json.loads, path.read_bytes().splitlines())
    assert header == dict(freeze=freeze) and len(rows) == len(data)
    for i, ((_, expected), record) in enumerate(zip(rows, data)):
        before, after = record["plain"], record["default"]
        assert i == record["i"] and before["tokens"] == after["tokens"] > 0 and not before["basis"]
        if expected is None:
            assert record["reader"] == "BYPASS" and not after["basis"] and before["text"] == after["text"]
        else:
            assert after["basis"] and after["deltas"] == 1
            assert record["reader"] == after["text"] == expected, (i, record, expected)
    for mode in ("plain", "default"):
        correct, clocks, marks = [], [], Counter()
        for (_, expected), row in zip(rows[:72], data):
            answer = row[mode]["text"]
            correct.append(answer == expected)
            times = v.e.CLOCK.findall(answer)
            clocks.append(times == [expected])
            marks["correct" if correct[-1] else "omitted" if not answer else "no clock" if not times else
                  "extra text" if clocks[-1] else "wrong or multiple clocks"] += 1
        print(mode, dict(marks), "sole correct clock", sum(clocks),
              "reversals", sum(correct[i] and correct[i+2] for i in range(0, 72, 3)),
              "triples", sum(all(correct[i:i+3]) for i in range(0, 72, 3)))
        print("median ms", {k: round(median(r[mode][k] for r in data[:72] if r[mode][k])/1e6, 2)
                            for k in ("first", "stream", "json")})
        if mode == "plain":
            assert sum(correct) < 72
        else:
            assert sum(correct) == 72
    print("PASS: 72 changes, 12 controls, 4 bypasses; unchanged prompt lengths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, metavar="DATA")
    parser.add_argument("records", nargs="?", type=Path, default=HERE/"host.jsonl")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    rows = cases()
    freeze = (HERE/"freeze.jsonl").read_bytes()
    header = json.loads(freeze)
    assert header["inputs"] == v.e.digest(rows) and header["parent"] == v.locked()
    if args.collect:
        assert manifest(rows) == header
        collect(args.collect, args.records, rows, sha256(freeze).hexdigest())
    report(args.records, rows, sha256(freeze).hexdigest())
