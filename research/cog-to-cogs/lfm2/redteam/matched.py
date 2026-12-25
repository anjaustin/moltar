"""Exploratory matched training control; never open references here."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probes
from probes import audit, capture, net, old, sha, load, lines, save, write_rows


def design():
    return dict(parent=capture.integrity(), code=probes.provenance(),
                amendment=sha(HERE/'ADDITIONAL.md'), program=sha(Path(__file__)))


def train(out):
    before = design()
    rows = audit.coqa('train')
    table = audit.native()
    drafts = audit.observations()
    assert old.serialized(drafts) == load(old.HERE/'record/design.json')['draft_ids']
    out.mkdir()
    bank = net.Bank(len(drafts))
    for i, seq in sorted(drafts.items()):
        row = rows[i]
        draft = audit.units(audit.decode(seq, table))
        pool = net.Pool(draft, audit.units(row['questions'][0]), draft)
        assert pool.n == len(draft)*(len(draft)+1)//2
        bank.step(pool, lambda: audit.units(row['answers']['input_text'][0]))
    active, summed = bank.freeze()
    weights = sorted((repr(k), v) for k, v in active.items() if v)
    assert weights == sorted((repr(k), v) for k, v in summed.items() if v)
    write_rows(out/'weights', weights)
    write_rows(out/'trace.jsonl', bank.trace)
    stats = dict(n=len(bank.trace), available=sum(z[2] is not None for z in bank.trace),
                 nonzero=len(weights), changed=sum(bool(z[-1]) for z in bank.trace),
                 hits=sum(z[3] for z in bank.trace))
    assert design() == before
    save(out/'frozen.json', dict(lock=before, files={p.name: sha(p) for p in out.iterdir()}, stats=stats))
    print(stats, sha(out/'frozen.json'))


def predict(model, original, dest, source=None):
    assert old.previous.verify(model, 'frozen.json')['lock'] == design()
    old.previous.verify(original, 'committed.json')
    assert load(original/'design.json')['upstream'] == sha(source/'sealed.json' if source else old.QA/'sealed.json')
    items, _ = probes.inputs(source)
    weights = old.weights(model/'weights')
    dest.mkdir()
    choices = []
    for item, (index, flags, controls) in zip(items, lines(original/'decisions.jsonl'), strict=True):
        _, question, draft, _, _, _ = item
        if draft:
            pool = net.Pool(draft, question, draft)
            addr = old.choose(pool, (weights, weights))
        else:
            addr = None
        action = probes.gate(flags, addr)
        assert action == controls[probes.ARMS.index('draft_only')][0] and index == len(choices)
        choices.append([index, action, addr])
    write_rows(dest/'decisions.jsonl', choices)
    save(dest/'committed.json', dict(model=sha(model/'frozen.json'), parent=sha(original/'committed.json'),
                                    decisions=sha(dest/'decisions.jsonl')))
    print('Sealed', len(choices), sha(dest/'committed.json'))


if __name__ == '__main__':
    assert __debug__
    {'train': train, 'predict': predict}[sys.argv[1]](*map(Path, sys.argv[2:]))
