"""Paired controls on the 500 already completed answers. No new choices.

Recount by identity of the training stories, unique draft match, relative
length and which route would otherwise have won. Keep normalized reference
occurrence in prose separate from complete matches. This is descriptive;
the signal was chosen after observing the original generation results.
"""
from pathlib import Path
from collections import defaultdict,Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import whole_score as s

def run():
    p=s.OUT
    t=s.get(p/'results.json')
    assert t['source']==s.sha(s.__file__) and t['parent']==s.sha(p/'sealed.json')
    assert all(s.sha(p/x)==h for x,h in s.get(p/'sealed.json')['files'].items())
    assert s.pins()==s.get(p/'freeze.json')['pins']
    training=s.w.A.build.dataset(s.B,'train')
    seen={x['story']for x in training}
    log=s.get(p/'outputs.json')
    counts=defaultdict(Counter)
    proofs=[]
    for j,((pair,inputs),row,qa)in enumerate(zip(s.rows(),s.w.A.build.dataset(s.B,'validation'),
                                                s.get(s.QA/'graded.json'),strict=True)):
        gold=s.normalize(row['answers']['input_text'][0])
        good=[s.normalize(' '.join(v))==gold for v in pair]
        size=list(map(len,pair))
        a,b,chosen,reverse=[(k>>j)&1 for k in log[j][:4]]
        assert a==s.contains(pair[0],inputs[0]) and b==s.contains(pair[1],inputs[0])
        assert chosen==(b and not a) and reverse==(b or not a)
        short=int(size[1]<size[0])
        status='primary_only'if a>b else 'alternate_only'if b>a else 'both'if a else 'neither'
        groups=['all','fresh'if row['story']not in seen else 'repeated',status]
        if a!=b:
            groups+=['unique','matched_shorter' if size[chosen]<size[1-chosen]else
                      'matched_longer'if size[chosen]>size[1-chosen]else 'equal_size']
        inside=[s.contains(gold.split(),s.normalize(qa[k]['text']).split())for k in ('full','follow')]
        for category in groups:
            c=counts[category]
            c['n']+=1
            c['primary']+=good[0]
            c['alternate']+=good[1]
            c['either']+=any(good)
            c['witness']+=good[chosen]
            c['reverse_tie']+=good[reverse]
            c['shorter']+=good[short]
            c['ordinary_draft']+=qa['full']['exact']
            c['switched_draft']+=qa['follow']['exact']
            c['ref_in_ordinary']+=inside[0]
            c['ref_in_switched']+=inside[1]
            c['occurrence_gained']+=inside[1] and not inside[0]
            c['occurrence_lost']+=inside[0] and not inside[1]
            for label,left,right in [('vs_primary',chosen,0),('vs_alternate',chosen,1),
                         ('vs_shorter',chosen,short),('reverse_vs_alternate',reverse,1)]:
                c['gain_'+label]+=good[left] and not good[right]
                c['loss_'+label]+=good[right] and not good[left]
        if j in (8,41,68,191,331):
            proofs.append(dict(index=j,question=row['questions'][0],reference=row['answers']['input_text'][0],
                  baseline=qa['full']['text'],switched=qa['follow']['text'],reader_candidates=pair,
                  primary_on_tie=chosen,alternate_on_tie=reverse,story_in_training=row['story']in seen))
    aggregate=counts['all']
    for name,mode in [('primary','full_reader'),('alternate','answer_reader'),('witness','witness'),
                      ('reverse_tie','reverse_tie'),('shorter','shorter'),('ordinary_draft','full'),('switched_draft','follow')]:
        assert aggregate[name]==t['summary'][mode]['exact']
    assert aggregate['ref_in_ordinary']==t['summary']['full']['contains_reference']
    assert aggregate['ref_in_switched']==t['summary']['follow']['contains_reference']
    assert aggregate['either']==t['summary']['witness']['either_reader_exact']
    assert counts['fresh']['n']==s.get(s.ARCHIVE)['scores']['full']['fresh_conversations']
    for name in ['all','fresh','repeated','unique','equal_size']:print(name,dict(counts[name]))
    s.save(p/'paired.json',dict(source=s.sha(__file__),parent=s.sha(p/'results.json'),counts=counts,
                                training_conversations=len(training),training_stories=len(seen),examples=proofs))

if __name__=='__main__':
    assert __debug__
    run()
