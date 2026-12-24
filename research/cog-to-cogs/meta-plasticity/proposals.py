"""Count the options that the earlier attention learner offered at each training event.

From the repository root: python3.12 -IBS research/cog-to-cogs/meta-plasticity/proposals.py
An optional filename saves the same JSON to a new file. No evaluation split is read.
Requires the local delayed-response and attention runs under build/cog-to-cogs.
"""
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2] / "build/cog-to-cogs"
SOURCE = HERE.parent / "consequences/attention"
sys.path.insert(0, str(SOURCE / "consolidation"))
from audit import NONE, Reader, Replay, verify
from replay_choices import learn, suffixes
from stream import digest, load, save


class Coverage(Replay):
    def __init__(self, base, selected):
        super().__init__(Reader(base))
        self.words = load(base / "tape/vocab.json")
        self.nonblank = [bool(w and w.encode().strip()) for w in self.words]
        self.selected = selected
        self.completed = set()
        self.stats = Counter()
        self.suppressed = 0
        self.row = 1

    def predict(self, h, p, local, gap, mask, log=None):
        d = super().predict(h, p, local, gap, mask, log)
        # Include intermediate challengers even when they lost before the
        # matching stage's recorded output. Descendants of a unanimous history
        # have no proposal yet, even if they occur in the final address graph.
        options = {local}
        for depth, node in suffixes(self.m.obs, h):
            if not self.visits[node]:
                break
            if depth > 1:
                options.add(self.best[node])
            if self.visits[node] == self.peak[node]:
                break
        assert d[1] in options
        options.add(d[2])
        assert d[3] in options
        # The last pass only offers recall if a completed row supplied a probe.
        if h[-1] in self.completed:
            options.add(d[4])
        elif d[4] not in (NONE, d[3]):
            self.suppressed += 1
        self.options = options - {NONE}
        return d

    def observe(self, h, y, t):
        answer = self.selected[t - 1]
        assert answer == NONE or answer in self.options
        if self.nonblank[y]:
            self.stats["total"] += 1
            if answer == y:
                self.stats["selected_correct"] += 1
            elif y in self.options:
                self.stats["offered_but_missed"] += 1
            else:
                self.stats["absent"] += 1
                root = self.m.obs.links[h[-1]]
                prior = self.counts.get((root << 32) | y, 0)
                self.stats["absent_with_pair_already_observed"] += bool(prior)
                if t == 2081:  # Illustrative event chosen after counting.
                    self.example = dict(event=t, row=self.row, prefix=[self.words[x] for x in h[-4:]],
                                        options=[self.words[x] for x in sorted(self.options)],
                                        selected=self.words[answer], actual=self.words[y],
                                        previous_pair_count=prior)
        if not y:
            self.row += 1
            self.completed.update(h)
        super().observe(h, y, t)


def main():
    c = BASE / "wikitext2-consequences"
    a = BASE / "wikitext2-attention"
    r = BASE / "wikitext2-consolidation/run"
    seal = verify(c, a, r)
    selected = memoryview((r / "selected.bin").read_bytes()).cast("I")
    reader = Coverage(c, selected)
    training, _ = learn(reader, c, a / "run")
    earlier = load(a / "run/sealed.json")["training"]
    assert all(earlier[k] == v for k, v in training.items())
    assert len(selected) == training["events"] == seal["training"]["events"]
    assert reader.suppressed == seal["training"]["missing_probe"]
    s = reader.stats
    s["misses"] = s["total"] - s["selected_correct"]
    assert s["misses"] == s["absent"] + s["offered_but_missed"]
    sources = (Path(__file__), SOURCE / "replay_choices.py", SOURCE.parent / "reconstruct.py",
               c / "tape/prepared.json", c / "run/sealed.json", a / "run/sealed.json", r / "sealed.json")
    return dict(scope="Nonblank WikiText-2 training targets, fixed upstream forecasts, all eligible "
                      "attention proposals at each event before its outcome. No claim of predictability.",
                nonblank=s, example=reader.example, replay=training,
                sha256={str(p.relative_to(BASE.parents[1])): digest(p) for p in sources})


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        sys.exit("python3.12 -IBS proposals.py [NEW_RECEIPT.json]")
    result = main()
    if len(sys.argv) == 2:
        save(Path(sys.argv[1]), result)
    print(json.dumps(result, sort_keys=True, indent=2))
