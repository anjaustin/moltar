"""After scoring: separate missed routes from absent text without changing any action."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recount_interval as replay

RECORD = HERE/'record'
BOUNDS = replay.BOUNDS
RESULT = '360ada51cf00956011bf7f8dd6c49919a14b6337a529dd321bbc19f7109d5b29'


def exposure():
    """Record only answer class, overlap and one literal occurrence bit."""
    import learn_interval as run
    from score_direct import normalize
    assert run.sources() == replay.load(RECORD/'design.json')['sources']
    train = run.src.build.dataset(run.B, 'train')
    tok = run.src.build.tokens
    stories = {row['story'] for row in train}
    answers = {normalize(a) for row in train for a in row['answers']['input_text']}
    answers.update(normalize(' '.join(tok(a))) for row in train for a in row['answers']['input_text'])
    rows = run.src.build.dataset(run.B, 'validation')
    _, drafts = run.validation()
    flags = replay.lines(BOUNDS/'validation.jsonl')
    facts = []
    for i, (row, draft, signal) in enumerate(zip(rows, drafts, flags, strict=True)):
        assert (row['story'] not in stories) == signal[5]
        text = row['answers']['input_text'][0]
        words, expected = tuple(tok(text)), normalize(text)
        assert expected
        kind = ('yes', 'no', 'unknown').index(expected)+1 if expected in ('yes', 'no', 'unknown') else 0
        literal = any(draft[j:j+len(words)] == words for j in range(len(draft)))
        facts.append([i, kind, int(expected not in answers), int(literal)])
    return facts


def derive(facts):
    decisions = replay.lines(RECORD/'actions.jsonl')
    grades = replay.lines(RECORD/'grades.jsonl')
    signals = replay.lines(BOUNDS/'validation.jsonl')
    past = replay.grades()
    by_group = defaultdict(Counter)
    limits = Counter()
    use_length = defaultdict(Counter)
    for i, (act, ref, info, old, observation) in enumerate(zip(
            decisions, grades, signals, past, facts, strict=True)):
        j, kind, new, literal = observation
        assert i == j == act[0] == ref[0] == old[0] == info[0]
        joint = old[3+act[1][0]]
        either = any(old[3:5])
        previous_fixed = old[3+int(info[2] or not info[1])]
        use, (a, b) = act[-1][0]
        assert (use == 2) == (not any(info[1:3]))
        formed = ref[3][0][0]
        available = ref[1]
        actual = formed if use == 2 else joint
        assert actual == (formed if not any(info[1:3]) else old[3+use])
        limits['prior_joint'] += joint
        limits['previous_fixed'] += previous_fixed
        limits['gain_vs_fixed'] += actual and not previous_fixed
        limits['loss_vs_fixed'] += previous_fixed and not actual
        limits['either_reader'] += either
        limits['formed'] += formed
        limits['actual'] += actual
        limits['joint_or_formed'] += joint or formed
        limits['either_or_formed'] += either or formed
        limits['any_shared'] += available
        limits['actual_gate_perfect_interval'] += available if use == 2 else joint
        limits['joint_or_any_shared'] += joint or available
        limits['either_or_any_shared'] += either or available
        limits['ignored_good_interval'] += use != 2 and formed and not joint
        limits['overrode_good_reader'] += use == 2 and not formed and joint
        limits['both_correct'] += joint and formed
        if use == 2:
            use_length[str(b-a)]['n'] += 1
            use_length[str(b-a)]['exact'] += actual
        tags = ['all', ('content', 'yes', 'no', 'unknown')[kind],
                'unseen_answer' if new else 'seen_answer', 'fresh_story' if info[5] else 'repeated_story',
                'used_interval' if use == 2 else 'kept_reader']
        if info[5] and new:
            tags.append('fresh_story_and_unseen_answer')
        if joint != actual:
            tags.append('gain' if actual else 'loss')
        for name in tags:
            c = by_group[name]
            c['n'] += 1
            c['prior'] += joint
            c['formed'] += formed
            c['actual'] += actual
            c['gain'] += actual and not joint
            c['loss'] += joint and not actual
            c['neither_reader'] += not either
            c['shared_available'] += available
            c['literal_in_draft'] += literal
    assert limits['joint_or_formed'] == (limits['actual'] + limits['ignored_good_interval']
                                         + limits['overrode_good_reader'])
    measured = replay.load(RECORD/'results.json')['report']['groups']['all']['scores']
    assert [limits[k] for k in ('actual', 'prior_joint', 'formed')] == [
        measured[k]['exact'] for k in ('learned', 'joint', 'learned_alone')]
    lessons = [r for r in replay.lines(BOUNDS/'withheld.jsonl') if r[6] is not None]
    return dict(questions=by_group, ceilings=limits, interval_lengths=use_length,
                training=dict(observed=len(lessons), neither_reader=sum(not any(r[3:5]) for r in lessons)))


def verify(folder):
    meta = replay.load(folder/'limits.json')
    assert meta['result'] == replay.sha(RECORD/'results.json') == RESULT
    assert meta['code'] == replay.sha(Path(__file__))
    assert meta['exposure'] == replay.sha(folder/'exposure.jsonl')
    report = derive(replay.lines(folder/'exposure.jsonl'))
    assert meta['report'] == report
    print('Exact matches and hindsight limits:', dict(report['ceilings']))
    for k in ('loss', 'gain', 'unseen_answer', 'fresh_story_and_unseen_answer'):
        print(k, dict(report['questions'][k]))


if __name__ == '__main__':
    assert __debug__
    if len(sys.argv) == 3 and sys.argv[1] == 'record':
        dest = Path(sys.argv[2])
        assert replay.sha(RECORD/'results.json') == RESULT
        rows = exposure()
        result = derive(rows)
        dest.mkdir()
        with (dest/'exposure.jsonl').open('x') as f:
            for row in rows:
                print(json.dumps(row, separators=(',', ':')), file=f)
        with (dest/'limits.json').open('x') as f:
            print(json.dumps(dict(result=RESULT, code=replay.sha(Path(__file__)),
                exposure=replay.sha(dest/'exposure.jsonl'), report=result), sort_keys=True, indent=2), file=f)
    else:
        assert len(sys.argv) == 1
        dest = HERE/'analysis'
    verify(dest)
