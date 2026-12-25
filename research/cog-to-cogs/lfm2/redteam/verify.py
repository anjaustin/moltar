"""Check public records and finite arithmetic. No weights, model calls or network."""
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
import io
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import independent as a
import recount_red as recount
import compare
import forensics

PINS = {
    'coqa/report.json': '38c5e77619c24d6896c74878445fd3ac8f934af92ae250447e3999b0653d3e33',
    'external/report.json': 'd05ec57281bd603cc14f9985b01d6f3a41c654ca20821f3b257755291d43bd91',
    'supplement/coqa/report.json': '1db8dec653f5dbf31c93d2266f9b182248e77c6fd6c80a083005abb36ea02a1a',
    'supplement/external/report.json': '506997891f78032bedf5f7b75302efd1541fcc91a826549bd868fe4dde5dbaa3',
    'audit/checks.json': '03c3889846ef7ff92f96f70621a7cfd4986ee76b190c2453d3cc552d4ace3b89'
}


def features():
    sys.path.insert(0, str(a.RECORD.parent))
    import interval_net as net
    n = 0
    for draft in product(('x','2','!','é'), repeat=4):
        for q in [('q',), ('a','x','?')]:
            doc = ('!', 'x', *reversed(draft), 'é', '2')
            expected = list(a.spans(doc, draft))
            spans = list(net.intervals(doc, draft))
            assert [(i,j,*flags) for i,j,flags in expected] == spans
            for span, row in zip(expected, net.features(q, draft, spans), strict=True):
                assert a.addresses(q, draft, span) == list(enumerate(row))
                n += 1
    print('Independent 50-field comparisons:', n)


def truth_table():
    # Exercise the paired reporting code on every possible 8-bit pattern.
    offer = [[0,0,1,1,0], 2, [1,2]]
    decisions = [[i, offer[0], [offer[1:]]] for i in (0,1)]
    for pattern in product((0,1), repeat=8):
        marks = [[1+bit, bit, bit, bit, float(bit), 0] for bit in pattern]
        ends = [marks[0], marks[7]]
        report = recount.factorial([(0,1,[offer]*8)], [(0,1,marks,1)], decisions,
                                   dict(intact=ends, available=ends))
        for i, bit in enumerate(pattern):
            cell = report['cells'][format(i, '03b')]
            assert (cell['exact'], cell['gained']-cell['lost']) == (bit, bit-pattern[0])
        lost = pattern[0] and not pattern[-1]
        key = ''.join(str(1-pattern[k]) for k in (4,2,1))
        assert report['transitions']['broken'] == lost
        assert report['single_changes_among_losses'] == ({key: 1} if lost else {})
    print('Paired reporting patterns:', 2**8)


def main():
    for path, h in PINS.items():
        assert a.sha(HERE/path) == h, path
    assert a.sha(a.RECORD/'results.json') == '360ada51cf00956011bf7f8dd6c49919a14b6337a529dd321bbc19f7109d5b29'
    for name, h in a.read(a.RECORD/'results.json')['files'].items():
        assert a.sha(a.RECORD/name) == h, name
    for name, h in a.read(a.RECORD/'design.json')['sources'].items():
        assert a.sha(HERE.parents[1]/name) == h, name
    # pulse.py imports the original clocked simulator from the repository archive.
    simulator = a.ROOT/'archive/research/ca_routing'
    assert a.sha(simulator/'learn.py') == 'b9b422c3e7db37986e451dd72556a337371e6594790cee2cb24bcf747375122d'
    assert a.sha(simulator/'fabric.py') == 'de005562fbe6e40272aa65bd3d46c7e06673c3faeb31cc5bbfecdc898d116887'
    for path in HERE.glob('*.py'):
        compile(path.read_bytes(), path.name, 'exec')
    features()
    truth_table()
    with redirect_stdout(io.StringIO()):
        for panel in ('coqa', 'external'):
            recount.verify(HERE/panel)
            compare.verify(HERE/panel, HERE/'supplement'/panel)
        forensics.verify(HERE/'audit')
    coqa = a.read(HERE/'coqa/report.json')['report']['sections']['coqa']
    ext = a.read(HERE/'external/report.json')['report']
    extra = a.read(HERE/'supplement/external/report.json')['report']
    diagnosis = a.read(HERE/'audit/checks.json')['report']
    pair = ext['pairs']['scores']
    for key in ('intact', 'joint', 'filter', 'shortcut', 'either', 'available'):
        assert pair[key]['both'] == diagnosis['both'][key]
    assert sum(diagnosis['losses'].values()) == pair['intact']['broken']
    for label, block in [('CoQA', coqa), *ext['sections'].items()]:
        print(label, block['n'], 'joint -> combined:', block['scores']['joint']['exact'],
              '->', block['scores']['intact']['exact'])
    print('Both correct:', {k: pair[k]['both'] for k in ('joint','either','shortcut','intact','filter')},
          'matched:', extra['pairs']['scores']['matched']['both'])
    print('Lost:', pair['intact']['broken'], diagnosis['losses'])


if __name__ == '__main__':
    if not __debug__ or sys.version_info < (3,10):
        sys.exit('Use Python 3.10+ with assertions enabled.')
    main()
