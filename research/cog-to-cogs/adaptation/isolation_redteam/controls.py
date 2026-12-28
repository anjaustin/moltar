"""Numeric reranking control and its calibration against historical answer changes."""
import re

import challenge as c


def prior_changes():
    rows = c.d.evaluation(c.original())
    idx = [i for i, r in enumerate(rows) if r["family"] == "sum" and r["split"] == "same"]
    base = c.read(c.ARCHIVE, "baseline")["ids"]["greedy"]
    changed = 0
    for seed in c.d.SEEDS:
        reply = c.read(c.ARCHIVE, f"eval-sum-{seed}")["ids"][0]["greedy"]
        changed += sum(reply[i] != base[i] for i in idx)
    return [rows[i] for i in idx], [base[i][0] for i in idx], changed


def choose(top, pieces, margin):
    """Return the smallest available decimal token; keep the original on a numerical tie."""
    winner, score = top[0]

    def number(index):
        text = pieces[str(index)].strip()
        return int(text) if re.fullmatch("0|[1-9][0-9]*", text) else None

    best = number(winner)
    if best is not None:
        for index, value in top[1:]:
            v = number(index)
            if v is not None and v < best and score-value <= margin:
                best, winner = v, index
    return winner


def calibrate(ranks, pieces, changed):
    margins = sorted({-1.0} | {row[0][1]-v for row in ranks for _, v in row})

    def key(margin):
        flips = sum(choose(row, pieces, margin) != row[0][0] for row in ranks)
        return abs(flips*len(c.d.SEEDS)-changed), margin

    return min(margins, key=key)
