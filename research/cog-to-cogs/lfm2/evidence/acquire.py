"""Supply the arbitration split to the same locked CPU draft collector."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'redteam'))
import independent as audit
import challenge as capture
from challenge import B, src, sha, load, save, old

CUT = 5760
FAILED = 6734
REQUEST = [i for i in range(CUT, 7199) if i != FAILED]


def check(folder):
    info = old.previous.verify(folder, 'setup.json')
    assert info['plan'] == sha(HERE/'PLAN.md') and info['program'] == sha(Path(__file__))
    assert info['locks'] == capture.integrity()
    assert info['locks']['program'] == '3f8b8c217563ea1319e1f8a2e647704d3b2c862641df7a915db3f2778032d599'
    assert [k for k,*_ in audit.rows(folder/'input')] == REQUEST
    return info


def setup(folder, lab):
    native = src.pins(lab)
    assert native == load(B/'lfm2-train-01/freeze.json')['lock']
    data = audit.coqa('train', answers=False)
    folder.mkdir()
    prompts = src.pack(folder, lab, data, [[k,1] for k in REQUEST], src.vocab())
    assert list(prompts) == REQUEST
    for k, _, _, tokens in audit.rows(B/'lfm2-train-01/input'):
        if k in prompts:
            assert prompts[k] == tokens
    full = capture.recover.compile_cpu(folder, lab)
    save(folder/'setup.json', dict(plan=sha(HERE/'PLAN.md'), program=sha(Path(__file__)),
        locks=capture.integrity(), model=native['model'], step=native['step'], full=full,
        train=native['split'], cut=CUT, excluded=[FAILED], rows=len(REQUEST),
        max_prompt=max(map(len, prompts.values())),
        files={f.name: sha(f) for f in folder.iterdir()}))
    check(folder)
    print('Inputs', sha(folder/'setup.json'), len(REQUEST), 'first questions', flush=True)


def recorded(folder):
    check(folder)
    seal = old.previous.verify(folder, 'sealed.json')
    replies = audit.rows(folder/'drafts.jsonl')
    assert [j for j,_ in replies] == list(range(len(REQUEST)))
    drafts = {k: seq for k, (_,seq) in zip(REQUEST, replies, strict=True) if seq}
    earlier = audit.observations()
    common = set(earlier).intersection(drafts)
    assert len(drafts) == seal['counts']['ended']
    assert all(drafts[i] == earlier[i] for i in common)
    return drafts, dict(**seal['counts'], repeated=len(common), omitted=[FAILED],
                        failures=sorted(set(REQUEST)-drafts.keys()))


if __name__ == '__main__':
    assert __debug__
    dest, native_dir = map(Path, sys.argv[1:])
    setup(dest, native_dir)
    capture.drafts(dest, native_dir)
    print('Verified', recorded(dest)[1])
