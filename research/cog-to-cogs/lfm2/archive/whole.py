"""A separate, post-run first-turn experiment: LFM2 as a witness.

RAW. Keep the original CoQA trained readers, natural first answers and
labels intact. Compare their *entire* responses. Both readers learned
from 108,647 CoQA turns. The primary received the evidence spans too;
the alternative received only the answers. The observation for this
experiment is the entire naturally completed baseline LFM2 generation.
No changed prompts, deadlines, training, rephrasing, or truncated replies.

NODES. Stream that observation into a bank of switching circuits. One per
candidate advances a bit at each matching word, restarting at every word.
On a unique whole-sequence match use its candidate. Fall back to the
primary on both or neither. No fields for correct answers, record types,
or dates. Use exactly the reader's lowercasing and punctuation tokens,
not the scoring normalization. MEM remains unmodified. A post-run replay
using both readers and the LFM2 draft is not a live generation speed test.

REFLECT. Compare both individual candidates, reversing tie priority,
preferring the shorter alternative, testing presence in the question
or story instead, and each of the 499 nonidentity cyclic shifts of the
500 complete LFM2 replies. Verify every circuit match by independent
sequence comparisons. All controls use the same completed responses.

SYNTHESIZE. Seal the choices before scoring with the original exact and
word F1 definitions. Report change counts, exact gains/losses, and the
maximum possible when restricted to these two complete candidates.
This is a test of a supplied rule on previously exposed validation inputs.
"""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from first_qa import HERE,SRC,B,get,save,sha,w,source
from score_direct import replies,ABSENT
from together import Circuit

QA=HERE/'coqa-first-01'
OUT=HERE/'whole-01'
TRAIN=B/'direct-02'
ARCHIVE=SRC/'integration/dialogue/direct/aligned-results.json'

def circuits(n):
    # Previous state, word postings, end flags, previous complete match.
    c=Circuit(3*n+1)
    prev,match,last=[c.pins[k*n:(k+1)*n]for k in range(3)]
    active=[c.AND(a,b) for a,b in zip((1,*prev[:-1]),match,strict=True)]
    # Exactly one final position per nonempty candidate.
    seen=0
    for a,b in zip(active,last,strict=True):seen=c.XOR(seen,c.AND(a,b))
    old=c.pins[-1]
    c.outputs=(*active,c.choose(seen,1,old))
    pick=Circuit(3)
    primary,secondary,default=pick.pins
    pick.outputs=(pick.choose(pick.XOR(primary,secondary),secondary,default),)
    for k in range(8):
        x=tuple((k>>i)&1 for i in range(3))
        assert pick.literal(x)==pick.run(x)==(x[1]if x[0]!=x[1]else x[2],)
    return c,pick

def pins():
    a=get(ARCHIVE)
    info=get(TRAIN/'cells/matched.json')
    for name in ['full','answer']:
        key='free/'+name+'.bin'
        assert sha(TRAIN/key)==sha(TRAIN/'cells'/key)==a['files'][name+'.bin']==info['files'][key]
        assert sha(TRAIN/'train'/(name+'.model'))==info['files']['train/'+name+'.model']
    assert sha(TRAIN/'committed.json')==info['commitments']==a['commitments']
    assert sha(QA/'graded.json')==get(QA/'results.json')['samples']
    assert sha(TRAIN/'train/full.model')==get(QA/'freeze.json')['checkpoint']
    return {str(k):sha(k)for k in (Path(__file__),HERE/'whole_score.py',QA/'results.json',QA/'graded.json',
                  QA/'freeze.json',ARCHIVE,TRAIN/'cells/matched.json',TRAIN/'committed.json',SRC/'generation/pulse.py',
                  SRC/'integration/dialogue/metrics.py',SRC/'integration/dialogue/direct/score_direct.py')}

def rows():
    streams=[replies(TRAIN/'cells/free'/file)for file in ('full.bin','answer.bin')]
    for (story,query,_),entry,record in zip(source(),get(QA/'graded.json'),w.A.build.dataset(B,'validation'),strict=True):
        assert story==record['story'] and query==record['questions'][0]
        candidates=[]
        for stream in streams:
            _,_,cycle,_,words=next(stream)
            assert cycle==ABSENT and words
            candidates.append(words)
            for _ in record['questions'][1:]:next(stream)
        assert not entry['full']['invalid'] and entry['full']['ids'][-1]==7
        yield candidates,[w.A.build.tokens(v)for v in (entry['full']['text'],query,story)]
    assert all(next(s,None)is None for s in streams)

def run():
    data=list(rows())
    assert len(data)==500
    width=max(len(v)for pair,_ in data for v in pair)
    c,pick=circuits(width)
    OUT.mkdir()
    save(OUT/'freeze.json',dict(pins=pins(),width=width,match=c.size(),choice=pick.size()))
    words=defaultdict(lambda:[0]*width)
    final=[0]*width
    for lane,seq in enumerate(v for pair,_ in data for v in pair):
        for i,u in enumerate(seq):words[u][i]|=1<<lane
        final[len(seq)-1]|=1<<lane
    high=(1<<(2*len(data)))-1
    blank=[0]*width
    def scan(obs):
        state=(0,)*(width+1)
        for v in obs:
            state=c.run((*state[:-1],*words.get(v,blank),*final,state[-1]),high)
        return state[-1]
    def fold(word):
        mask=(1<<len(data))-1
        # Interleave output banks into a primary and alternate bit-vector.
        a,b=(sum(((word>>(2*j+k))&1)<<j for j in range(len(data)))for k in range(2))
        return [a,b,pick.run((a,b,0),mask)[0],pick.run((a,b,mask),mask)[0]]
    matrix=[]
    for i,(pair,sources) in enumerate(data):
        v=fold(scan(sources[0]))
        checks=[(scan(text)>>(2*i))&3 for text in sources[1:]]
        checks=[pick.run((k&1,k>>1,0))[0]for k in checks]
        matrix.append([*v,*checks])
    # Run the physical simulation on the complete actual match and
    # mismatch transitions for each lane of the first pair.
    for lane,word in enumerate(data[0][0]):
        state=(0,)*(width+1)
        for v in [word[0],*word,None]:
            x=(*state[:-1],*((z>>lane)&1 for z in words.get(v,blank)),*((z>>lane)&1 for z in final),state[-1])
            state=c.run(x)
            assert state==c.literal(x)
        assert state[-1]
    assert pins()==get(OUT/'freeze.json')['pins']
    save(OUT/'outputs.json',matrix)
    save(OUT/'sealed.json',dict(files={k.name:sha(k)for k in OUT.iterdir()}))
    print('Whole-candidate circuit',sha(OUT/'sealed.json'),c.size(),pick.size())

if __name__=='__main__':
    assert __debug__
    run()
