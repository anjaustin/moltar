"""After scoring, trace natural decisions, including the displaced correct ones."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from reconstruct import Reader, receipts, suffixes
from score import ARMS, DECISION, AGE, CONTACT, SOURCE, GAP, PATH, LENGTH, CHOICE, LOCAL_CHOICE
from stream import digest, load, save
from replay import NONE, RESET, rules


def training(base,words):
    vocab={w:i for i,w in enumerate(words)}
    phrases=("come to the","due to the","member of the","a member of the",
             "was a member of the","he was a member of the")
    queries={q:tuple(vocab[w] for w in q.split()) for q in phrases}
    gaps=[(vocab[a],vocab[b]) for a,b in (("Mississippi","New"),("site","Historic"))]
    histories=defaultdict(list)
    common=Counter()
    row=1
    h=[]
    counts=defaultdict(Counter)
    leader={}
    competition=defaultdict(Counter)
    decisive=defaultdict(list)
    state=defaultdict(int)
    read,move=rules(True)
    tape=memoryview((base/"tape/train.bin").read_bytes()).cast("I")
    local=memoryview((base/"run/local/commitments.bin").read_bytes()).cast("I")[4::6]
    seen=set()
    for y,p in zip(tape,local,strict=True):
        if h and h[-1]==vocab["the"]:
            common[y]+=1
            older=NONE
            for length in range(1,min(len(h),6)+1):
                key=tuple(h[-length:])
                if not any(key==q[-length:] for q in queries.values()):
                    break
                proposed=leader.get(key,NONE)
                before=state[key]
                if proposed!=NONE and length>1:
                    c=competition[key]
                    c["visits_with_both"]+=1
                    if proposed==older:
                        c["agree"]+=1
                    elif y in (proposed,older):
                        c["decisive"]+=1
                        state[key]=move[before,int(older==y)]
                        if length>=3:
                            decisive[key].append(dict(row=row,position=len(h),inherited=words[older],
                                                      proposed=words[proposed],actual=words[y]))
                    else:
                        c["both_wrong"]+=1
                if length==1 or not read[before]:
                    older=proposed
                counts[key][y]+=1
                if proposed==NONE or counts[key][y]>=counts[key][proposed]:
                    leader[key]=max(counts[key],key=counts[key].get)
        if len(h)>=3:
            for a,x in gaps:
                if h[-1]==x and a in seen:
                    histories[words[a]+" … "+words[x]].append(dict(
                        row=row,position=len(h),local=words[p] if p!=NONE else None,actual=words[y]))
        if y:
            if len(h)>=2:
                seen.add(h[-2])
            h.append(y)
        else:
            row+=1
            seen.clear()
            h.clear()
    detail={}
    for phrase,key in queries.items():
        c=counts[key]
        top=sorted(c,key=lambda y:(c[y],common[y]),reverse=True)
        detail[phrase]=dict(visits=c.total(),distinct=len(c),genus=c[vocab["genus"]],
                            leaders=[(words[y],c[y],common[y]) for y in top[:3]],
                            local=competition[key],decisive=decisive[key])
    return dict(matching=detail,gap=histories)


def pairs(groups):
    """Count all pairs, not just the two examples. A position can recur."""
    counts=defaultdict(Counter)
    for (x,z,cut),cases in groups.items():
        for (a,y,p,r,n),(b,t,q,s,m) in combinations(cases,2):
            if a==b or r==s:
                continue
            c=counts["same_target" if y==t else "different_targets"]
            c["pairs"]+=1
            c["separated"]+=p!=q
            c["both_correct"]+=p==y and q==t
            c["local_both_correct"]+=cut==y==t
            c["both_three"]+=n==m==3
            c["both_three_and_correct"]+=n==m==3 and p==y and q==t
    return counts


def trace(base,out):
    _,scored=receipts(base)
    words=load(base/"tape/vocab.json")
    words[0]="<END>"
    def spell(x):
        return words[x] if 0<=x<len(words) else None
    m=Reader(base)
    m.check_paths(memoryview((base/"tape/train.bin").read_bytes()).cast("I"))
    targets=struct.iter_unpack("<i",(base/"eval/forced.bin").read_bytes())
    tapes={k:DECISION.iter_unpack((base/f"eval/{k}-forced.bin").read_bytes()) for k in ARMS}
    h,p=[RESET[0]],[RESET[1]]
    outputs=[]
    row=1
    examples=[]
    matches=[]
    changes=defaultdict(Counter)
    groups=defaultdict(list)
    for (y,) in targets:
        ds={k:next(it) for k,it in tapes.items()}
        d=ds["full"]
        j=len(h)-1
        if y==0:
            row+=1
            h,p=[RESET[0]],[RESET[1]]
            outputs.clear()
            continue
        if y<0 or words[y].encode().strip():
            cut,full=d[LOCAL_CHOICE],d[CHOICE]
            if j>=3 and y>0 and all(0<x<NONE for x in h[-3:]) and cut>=0:
                a,b,c=h[-3:]
                if all(u[LOCAL_CHOICE]==u[CHOICE]==w for w,u in zip((b,c),outputs[-2:])):
                    groups[b,c,cut].append((a,y,full,row,d[LENGTH]))
            if full!=cut:
                labels=["match"] if d[PATH] else ["gap"]
                if not d[PATH]:
                    i=d[CONTACT]
                    assert i and d[GAP]==full
                    if m.contacts[10*i-7]==1:
                        labels.append("gap_one_win")
                    if d[AGE]>=m.obs.depth:
                        labels.append("gap_outside_local")
                    if cut!=d[0]:
                        labels.append("gap_local_differs_from_frequency")
                for label in labels:
                    counts=changes[label]
                    counts["changed"]+=1
                    counts["gains"]+=y>0 and full==y
                    counts["losses"]+=y>0 and cut==y
            if (row,j) in ((1730,223),(3007,41),(203,109),(159,122)):
                sample=dict(row=row,position=j,actual=words[y],history=[spell(x) for x in h[-7:]],
                            predictions={n:spell(v[-1]) for n,v in ds.items()})
                if d[PATH]:
                    assert d[LENGTH]==3
                    sample["previous"]=[spell(v[-1]) for v in outputs[-2:]]
                    sample["path"]=d[PATH]
                    # Exchange just the matching state before the shared two
                    # inputs. Longer paths and incoming proposals stay put.
                    assert ds["sequence"][PATH]==d[PATH]
                    matches.append((sample,d))
                else:
                    # Suppress exactly one connection. Rescan all the other
                    # active cues, then run every matching review again.
                    dropped=m.predict(h,p,ARMS["full"],ignore=d[CONTACT])
                    assert d[AGE]>=m.obs.depth
                    sample.update(source=words[d[SOURCE]],distance=d[AGE],contact=d[CONTACT],
                                  next_source=spell(dropped[SOURCE]),without_contact=spell(dropped[-1]))
                    sample["local_paths"]=[]
                    for n,k in suffixes(m.obs,h):
                        path=m.reverse.get(k)
                        r=m.paths[3*path+2] if path else 0
                        sample["local_paths"].append(dict(length=n,peak=m.obs.cells[8*k+3],
                            leader=spell(m.obs.cells[8*k+2]),review_path=path,
                            supports_gap=(r,d[GAP]) in m.valid if r else None))
                examples.append(sample)
        h.append(NONE if y<0 else y)
        p.append(NONE if d[LOCAL_CHOICE]<0 else d[LOCAL_CHOICE])
        outputs.append(d)
    assert all(next(t,None) is None for t in tapes.values())
    assert len(matches)==2
    for (sample,d),(other,donor) in (matches,matches[::-1]):
        a,b,c=sample["history"][-3:]
        assert [b,c]==sample["previous"]==other["history"][-2:]
        assert a!=other["history"][-3] and d[LOCAL_CHOICE]==donor[LOCAL_CHOICE]
        state=donor[PATH]
        for symbol in (c,b):
            assert spell(m.paths[3*state+1])==symbol
            state=m.paths[3*state]
        assert spell(m.paths[3*state+1])==other["history"][-3] and not m.paths[3*state]
        # No eligible paths shorter than three. If the incoming proposal
        # has support on the exchanged route, the review passes it through.
        def exchange(candidate):
            r=m.paths[3*donor[PATH]+2]
            proposed=m.review(donor[PATH],candidate,d[0])
            return dict(incoming=words[candidate],supported=(r,candidate) in m.valid,
                        answer=words[candidate if proposed==NONE else proposed])
        sample.update(swapped_origin=state,full_exchange=exchange(d[GAP]),
                      sequence_exchange=exchange(d[LOCAL_CHOICE]))
    paired=scored["forced"]["paired"]["full_vs_cut"]
    for k in ("changed","gains","losses"):
        assert paired[k]==sum(changes[n][k] for n in ("gap","match"))
    result=dict(training=training(base,words),examples=examples,pairs=pairs(groups),
                changes=changes,trace=digest(Path(__file__)),validation=digest(base/"eval/validation.json"))
    save(out,result)
    print(examples,dict(changes),dict(result["pairs"]))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3:
        sys.exit("python -IB trace.py EXPERIMENT NEW_RECEIPT")
    trace(*map(Path,sys.argv[1:]))
