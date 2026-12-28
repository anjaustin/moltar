"""Separate replay of the explicit-withdrawal safeguard. Never changes the P1 grade."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import d, e, r
import withdrawal


def report():
    rows, guards, records, probes, _, _ = ev.load()
    memory, votes = d.history()[0], ev.probe_votes(probes)
    counts, outputs = {}, []

    def forbidden(*_):
        raise AssertionError("structural bypass invoked inference")

    for bus, text, expected in guards:
        reply = withdrawal.decide(memory, bus, text, forbidden, forbidden, {}).decision
        assert (reply.time or reply.status) == expected
    for panel in d.PANELS:
        items, changes, reasons = [], Counter(), Counter()
        for i, row in enumerate(rows):
            if row["panel"] != panel:
                continue
            case, record = d.parse(row), records[i]
            choices, frozen = ev.run(case, record, votes, memory)
            bypass = "no longer" in case.sentence
            result = withdrawal.decide(memory, case.route, case.body,
                                       forbidden if bypass else lambda _: record["original"],
                                       forbidden if bypass else lambda _: record["swapped"],
                                       {} if bypass else votes)
            if not bypass:
                assert frozen == result
            answer = result.decision.time
            changes[ev.status(choices["recovered"], row["gold"]) + " -> " +
                    ev.status(answer, row["gold"])] += 1
            reasons[result.decision.reason] += 1
            choices["recovered"] = answer
            items.append((row, choices, result))
            outputs.append((i, e.asdict(result.decision)))
        summary = ev.summarize(items)
        counts[panel] = dict(totals=summary["totals"]["recovered"],
                             from_baseline=summary["changes"]["baseline"],
                             from_p1=changes, reasons=reasons,
                             extra_reads=summary["extra_reads"])
    return dict(panels=counts, controls=len(guards), digest=e.digest(outputs))


if __name__ == "__main__":
    print(e.compact(report()))
