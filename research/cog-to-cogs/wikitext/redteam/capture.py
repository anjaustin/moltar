"""Capture the unmodified packaged decoder on the original validation rows."""
from collections import Counter
from pathlib import Path
import json
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import BASE, ROOT, ZIP, digest, line, lock, save, start


def capture(extracted, out):
    sys.path.insert(0, str(extracted/"research/cog-to-cogs/wikitext"))
    import predict
    from data import records
    full = extracted/BASE.relative_to(ROOT)/"full"
    original = json.loads((full/"validation.json").read_bytes())
    agent, info = predict.restore(full)
    model = agent.model
    best = dict(model.db.execute("select id,best from rows"))
    texts = records(BASE/"dataset", "validation")
    assert len(texts) == original["data"]["rows"]
    assert sum(map(len, texts)) == original["data"]["bytes"]
    totals = {name:Counter() for name in original["next_unit"]}
    prompts = []
    with (out/"forced.jsonl").open("xb") as f:
        for i, raw in enumerate(texts, 1):
            agent.reset()
            sequence = []
            for unit in (*model.codec.split(raw)[0], None):
                y = 0 if unit is None else model.address.get(unit, -1)
                result = predict.predict(agent, best)
                sequence.append(result)
                kind = "end" if unit is None else "text" if unit.strip() else "whitespace_or_empty"
                for label in ("all", kind):
                    totals[label].update(total=1, correct=int(result >= 0 and result == y),
                                         wrong=int(result >= 0 and result != y),
                                         missing=int(result == -1), conflict=int(result == -2),
                                         unseen_target=int(y == -1))
                if unit is not None:
                    agent.advance(y)
            f.write(line([i, sequence]))
            matches = list(re.finditer(rb"\S+", raw))
            if len(matches) > 8:
                prompts.append((i, raw[:matches[7].end()]))
    assert totals == original["next_unit"]
    print("forced matched", totals["all"]["total"], flush=True)
    endings = Counter()
    with (out/"free.jsonl").open("xb") as f:
        for j, (i, prefix) in enumerate(prompts):
            item = dict(row=i, **predict.generate(agent, prefix))
            if j < 3:
                assert item == original["examples"][j]
            endings[item["status"]] += 1
            f.write(line(item))
            if (j+1) % 250 == 0:
                print("generated", j+1, "of", len(prompts), flush=True)
    assert info["order_sha256"] == original["order_sha256"]
    model.close()
    return dict(forced=totals, eligible=len(prompts), statuses=endings,
                recordings={n:digest(out/n) for n in ("forced.jsonl", "free.jsonl")})


def main(out):
    names = ("capture.py",)
    frozen = start(out, names)
    begin = perf_counter_ns()
    with TemporaryDirectory(dir=out) as temp:
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(temp)
        summary = capture(Path(temp), out)
    assert frozen == lock(names)
    save(out/"summary.json", summary)
    save(out/"elapsed.json", dict(elapsed_ns=perf_counter_ns()-begin))
    print(summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
