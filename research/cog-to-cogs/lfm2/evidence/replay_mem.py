"""Independent scalar model from raw rows. No imports of the reader or its driver."""
from collections import Counter
from itertools import accumulate
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'redteam'))
import independent as raw


def keys(start,values):
    return list(enumerate(values,start))


def packed(key):
    t,v = key
    a,b = v if isinstance(v,tuple) else (v,0)
    return (t<<56)+(a<<28)+b


def encode(row,lexicon,training):
    story = row['story']
    spans = list(re.finditer(r'\w+|[^\s\w]',story.lower()))
    text = [w.group() for w in spans]
    local = {}
    def encode_word(word):
        if training:
            return lexicon.setdefault(word,len(lexicon)+1)
        return lexicon[word] if word in lexicon else local.setdefault(word,len(lexicon)+len(local)+1)
    original = ''.join(c*len(c.lower()) for c in story)
    words = list(map(encode_word,text))
    forms = []
    for w in spans:
        original_token = original[w.start():w.end()]
        forms.append(raw.kind(w.group())+8*original_token[0].isupper()+16*all(map(str.isupper,original_token)))
    q = list(map(encode_word,raw.units(row['questions'][0])))
    cuts = [k+1 for k,t in enumerate(text) if t in {'.','!','?'}]
    if not cuts or cuts[-1]!=len(words):
        cuts.append(len(words))
    return words,forms,q,cuts,spans


def target(row,spans):
    labels = row['answers']
    answer = raw.units(labels['input_text'][0])
    text = tuple(m.group() for m in spans)
    left,right = labels['answer_start'][0],labels['answer_end'][0]
    valid = 0<=left<right<=len(row['story'])
    if valid:
        left,right = [len(row['story'][:x].lower()) for x in (left,right)]
    starts = [(i,i+len(answer)) for i in range(len(text)) if text[i:i+len(answer)]==answer]
    preferred = [s for s in starts if valid and left<=spans[s[0]].start() and spans[s[1]-1].end()<=right]
    return (preferred or starts or [(0,0)])[0],starts


def scan(words,shape,q,cuts,weights,output=None):
    """Build endpoint contributions independently, with scalar signed integers."""
    width = int.bit_length
    first,second = (q+[0,0])[:2]
    n = len(words)
    near = [int(w in q) for w in words]
    prefix = list(accumulate(near,initial=0))
    phrases = set(zip(q,q[1:]))
    left,right,lines = [],[],[]
    def value(terms):
        return sum(weights.get(key,0) for key in terms)

    for line,(a,b) in enumerate(zip([0]+cuts[:-1],cuts,strict=True)):
        shared = set(q).intersection(words[a:b])
        h,z = len(shared),width(b-a)
        hits = [j for j in range(a,b) if near[j]]
        f = width(len(hits))
        p = width(sum(pair in phrases for pair in zip(words[a:b],words[a+1:b])))
        s = width(line)
        support = keys(1,[s,(first,s),z,h,f,p,(h,z),(f,z),(first,h),(first,p),(h,p),
                          (h,width(len(q))),(second,h),(p,z),(f,p)])+[(16,w) for w in shared]
        for k in range(a,b):
            lines.append(line)
            x,w,y = [words[j] if a<=j<b else 0 for j in (k-1,k,k+1)]
            u,t,v = [shape[j] if a<=j<b else 0 for j in (k-1,k,k+1)]
            pat = u+32*t+1024*v
            m = sum(1<<r for r,j in enumerate((k,k-1,k+1)) if j in hits)
            d,e = [width(min((abs(k-j) for j in hits if (j-k)*sign>0),default=0)) for sign in (-1,1)]
            g = d+32*e
            pos,tail = width(k-a),width(b-k-1)
            parts = [w,x,y,(x,w),(w,y),t,(u,t),(t,v),pat,pos,tail,d,e,g,m,(t,m),(pat,m),
                     (g,t),(g,m)]
            parts += [(first,item) for item in (w,x,y,t,pat,pos,tail,m,d,e,g)]
            parts += [(second,item) for item in (w,x,y,t,m,pat)]
            parts += [(t,x),(t,y),(u,w),(v,w),(pos,m),(tail,m),(pos,t),(tail,t),
                      (first,t+32*m),(second,t+32*m),(first,u+32*t),(first,t+32*v),
                      near[k],(first,near[k]),(second,near[k]),words[k-2] if k-a>=2 else 0,
                      words[k+2] if k+2<b else 0,(width(sum(near[a:k])),width(sum(near[k+1:b])))]
            left.append(keys(20,parts)+support)
            right.append(keys(80,parts))
    def duration(k):
        w = width(k)
        return keys(140,[k,w,(first,k),(first,w),(second,k),(second,w),(width(len(q)),w)])
    def edges(x,y):
        i = x*32+y
        return keys(150,[i,(first,i),(second,i)])
    def inner(l,h,cross):
        return keys(160,[h,(first,h),(second,h),(h,l),cross,(cross,l),(first,l*64+2*h+cross)])
    def features(a,b):
        return set(left[a]+right[b-1]+duration(b-a)+edges(shape[a],shape[b-1])+
                   inner(width(b-a),width(sum(near[a:b])),int(lines[a]!=lines[b-1])))

    ends = list(map(value,right))
    lengths = [0]+[value(duration(k)) for k in range(1,n+1)]
    mix = [[[value(inner(l,h,z)) for z in (0,1)] for h in range(l+1)] for l in range(width(n)+1)]
    corner = {x:[value(edges(x,y)) for y in range(32)] for x in set(shape)}
    scores = []
    for a,pins in enumerate(left):
        start = value(pins)
        form = corner[shape[a]]
        count = prefix[a]
        line = lines[a]
        scores.extend([start+ends[j]+lengths[j+1-a]+form[shape[j]]+
                       mix[width(j+1-a)][width(prefix[j+1]-count)][line!=lines[j]]
                       for j in range(a,n)])
    assert len(scores)==n*(n+1)//2
    if output is not None:
        assert scores==list(memoryview(output.read(len(scores)*8)).cast('q'))
    def pop():
        peak = max(scores)
        idx = scores.index(peak)
        scores[idx] = -(1<<63)
        a = 0
        while idx>=n-a:
            idx-=n-a
            a+=1
        return a,a+idx+1,peak
    return (n,*pop(),*pop()),features


def learn(rows,mem):
    lexicon = {}
    live,total,last,counts = Counter(),Counter(),Counter(),Counter()
    trace = struct.iter_unpack('<3IqIIq3I',(mem/'fit.trace').read_bytes())
    for i,(row,actual) in enumerate(zip(rows,trace,strict=True)):
        w,t,q,cuts,spans = encode(row,lexicon,True)
        prediction,features = scan(w,t,q,cuts,live)
        wanted,answers = target(row,spans)
        guess = prediction[1:3]
        hit = int(guess in answers)
        assert actual==(*prediction,*wanted,hit),(i,actual,prediction,wanted,hit)
        counts.update(intervals=len(w)*(len(w)+1)//2,turns=1,available=int(bool(answers)),correct=hit)
        if not answers or hit:
            continue
        win,lose = features(*wanted),features(*guess)
        # Integrate the previous live state at each change, then flush at EOF.
        for k in win|lose:
            total[k]+=(i-last[k])*live[k]
            last[k]=i
            live[k]+=int(k in win)-int(k in lose)
        counts.update(updates=1,net_writes=len(win^lose))
    for key in last:
        total[key]+=(len(rows)-last[key])*live[key]
    data = (mem/'weights').read_bytes()
    assert struct.unpack('<Q',data[:8])==(len(total),)
    assert sorted((packed(k),v) for k,v in total.items())==list(struct.iter_unpack('<Qq',data[8:]))
    counts.update(addresses=len(total),nonzero=sum(map(bool,total.values())))
    return total,lexicon,counts


def replay(mem,dest):
    import pyarrow.parquet as pq
    train = raw.coqa('train')
    weights,lexicon,counts = learn(train[:5760],mem)
    print('Independent training:',dict(counts),flush=True)
    path = raw.B/'lfm2-red-addone.parquet'
    assert raw.sha(path)=='017fd323d1fa0ceaf17899fcc019b14bd6cca88e28a7285cc664a2b21c3a9072'
    extra = [dict(story=r['context'],questions=[r['question']]) for r in
             pq.read_table(path,columns=['question','context']).to_pylist()]
    verified = {}
    for group,rows in [('calibration',train[5760:]),('coqa',raw.coqa('validation',False)),('external',extra)]:
        for blind in ([False] if group=='calibration' else [False,True]):
            key = group+('-blind' if blind else '')
            trace = struct.iter_unpack('<3IqIIq',(mem/(key+'.trace')).read_bytes())
            fields = 0
            with (mem/(key+'.field')).open('rb') as f:
                for i,(item,actual) in enumerate(zip(rows,trace,strict=True)):
                    w,t,q,cuts,_ = encode(item,lexicon,False)
                    expected,_ = scan(w,t,[] if blind else q,cuts,weights,f)
                    assert actual==expected,(i,actual,expected)
                    fields+=len(w)*(len(w)+1)//2
                assert f.read(1)==b''
            print(key,len(rows),fields,flush=True)
            verified[key]=fields
    assert verified==raw.read(mem/'sealed.json')['sizes']
    raw.save(dest,dict(reader=raw.sha(mem/'sealed.json'),training=counts,sizes=verified,
                       program=raw.sha(Path(__file__)),helper=raw.sha(Path(raw.__file__))))


if __name__=='__main__':
    assert __debug__
    replay(*map(Path,sys.argv[1:]))
