"""Explain the failed signature check on the original 144 audit cases, without regrading."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import d, e, p0

PATH = d.HERE/"shapes.jsonl"
SHAPES = ("one_prefix", "two_prefix", "one_answer", "two_answer", "two_copies")


def measure(checkpoint, dest):
    from liquid import Frozen, encode, t
    rows, _, _, _, audit, _ = ev.load()
    if dest.exists():
        raise FileExistsError(dest)
    data = []
    with Frozen(checkpoint) as reader, t.inference_mode():
        def mask(tokens, positions):
            x = t.tensor(tokens, device=reader.meta["device"])
            h = reader.model.model(input_ids=x, use_cache=False).last_hidden_state.cpu()
            masks = [e.ternary((v[positions[1]].float()-v[positions[0]].float()).tolist()) for v in h]
            assert len(set(masks)) == 1
            return f"{masks[0]:0512x}"

        for i in audit:
            case = d.parse(rows[i])
            prompt = case.prompts()[1]
            chat = "<|startoftext|><|im_start|>user\n"+prompt+"<|im_end|>\n<|im_start|>assistant\n"
            prefix = encode(reader.tok, chat)
            positions = [len(encode(reader.tok, chat[:m.start()].rstrip()))-1
                         for m in e.CLOCK.finditer(chat)]
            answers = [prefix + encode(reader.tok, clock) for clock in sorted(case.clocks)]
            assert len(positions) == 2 and positions[1] < len(prefix)
            batches = ([prefix], [prefix]*2, answers[:1], answers, answers[:1]*2)
            data.append(dict(index=i, tokens=len(prefix), key=e.digest(prompt),
                             masks={key:mask(batch, positions) for key,batch in zip(SHAPES,batches)}))
    with dest.open("x") as stream:
        print(e.compact(dict(freeze=d.locked(), base=e.BASE, script=p0.d.sha(__file__),
                             ledger=p0.d.sha(ev.RECORDS/"records.sha256"))), file=stream)
        for obj in data:
            print(e.compact(obj), file=stream)


def recount(path=PATH):
    rows, _, records, _, audit, _ = ev.load()
    head, *data = map(json.loads, path.read_bytes().splitlines())
    assert head == dict(freeze=d.locked(), base=e.BASE, script=p0.d.sha(__file__),
                        ledger=p0.d.sha(ev.RECORDS/"records.sha256"))
    assert [x["index"] for x in data] == list(audit)
    counts, bits, membership = Counter(), Counter(), Counter()
    memory = d.history()[0]
    for rec in data:
        i = rec["index"]
        case = d.parse(rows[i])
        assert rec["key"] == e.digest(case.prompts()[1])
        trace = e.observe(case, records[i]["original"])
        masks = {k:int(x, 16) for k,x in rec["masks"].items()}
        assert set(masks) == set(SHAPES)
        masks["primary"] = trace.state
        masks["audit"] = e.observe(case, audit[i]["original"]).state
        for a,b in (("primary","audit"), ("primary","one_prefix"), ("audit","two_answer"),
                    ("one_prefix","two_prefix"), ("one_answer","two_copies"),
                    ("one_prefix","one_answer"), ("two_prefix","two_copies"),
                    ("two_copies","two_answer")):
            n = e.count(masks[a] ^ masks[b])
            counts[a+" vs "+b] += n > 0
            if (a,b) == ("primary","audit"):
                bits[n] += 1
        def neighbors(state):
            e.validate_bits(state)
            query = replace(trace, state=state)
            return [t.trace.key for t in e.nearest(query, memory.lessons)]
        primary, secondary = neighbors(masks["primary"]), neighbors(masks["audit"])
        membership["changed_order_or_members"] += primary != secondary
        membership["changed_members"] += set(primary) != set(secondary)
    return dict(n=len(data), differences=counts, changed_bits=dict(sorted(bits.items())),
                neighbors=membership)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, default=PATH)
    args = parser.parse_args()
    if args.checkpoint:
        measure(args.checkpoint, args.file)
    print(e.compact(recount(args.file)))
