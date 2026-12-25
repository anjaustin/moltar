"""Switches downstream of the immutable MEM scores. No feedback wire to MEM."""
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'generation'))
from pulse import Circuit, bits, number

WIDTH = 64
COUNT = 11
STATES = 16
ARMS = ('incumbent','mem','learned','global','reverse','omission','blind')


def disjoin(c, a, b):
    return c.XOR(c.XOR(a,b),c.AND(a,b))


@lru_cache(None)
def mask():
    c = Circuit(2)
    c.outputs = (c.AND(*c.pins),)
    return c


def occurs(seq, pattern):
    """One bit per start in the original sequence."""
    assert pattern
    live = (1 << max(0,len(seq)-len(pattern)+1))-1
    postings = {}
    for j,w in enumerate(seq):
        postings[w] = postings.get(w,0) | (1<<j)
    for i,w in enumerate(pattern):
        live, = mask().run((live,postings.get(w,0)>>i))
    assert live == sum(1<<j for j in range(len(seq)) if seq[j:j+len(pattern)]==pattern)
    return live


@lru_cache(None)
def compare():
    c = Circuit(2*WIDTH)
    a,b = c.pins[:WIDTH],c.pins[WIDTH:]
    high = c.greater(a,b)
    c.outputs = (*c.select(high,b,a),*c.select(high,a,b))
    return c


def order(values):
    """Bitonic sorting network with a full-width high sentinel."""
    assert values and all(0<=x<(1<<WIDTH)-1 for x in values)
    n = 1<<(len(values)-1).bit_length()
    vals = [*values,*([(1<<WIDTH)-1]*(n-len(values)))]
    # Pack one lane per wire. Each layer compares disjoint partners.
    planes = [number((x>>j)&1 for x in vals) for j in range(WIDTH)]
    high = (1<<n)-1
    size = 2
    while size<=n:
        step = size//2
        while step:
            active = sum(1<<k for k in range(n) if not k&step)
            flip = sum(1<<k for k in range(n) if not k&step and k&size)
            lo = [x&active for x in planes]
            hi = [(x>>step)&active for x in planes]
            v = compare().run((*lo,*hi),active)
            planes = []
            for x,y in zip(v[:WIDTH],v[WIDTH:],strict=True):
                toggle = (x^y)&flip
                planes.append((x^toggle)|((y^toggle)<<step))
            step //= 2
        size *= 2
    assert all(not x&~high for x in planes)
    sorted_values = [number((x>>i)&1 for x in planes) for i in range(len(values))]
    assert sorted_values==sorted(values)
    return sorted_values


@lru_cache(None)
def subtract():
    c = Circuit(2*WIDTH)
    left,right = c.pins[:WIDTH],c.pins[WIDTH:]
    negative = c.add(tuple(c.NOT(x) for x in right),(1,)+(0,)*(WIDTH-1))
    c.outputs = c.add(left,negative)
    return c


def unsigned(x):
    assert -(1<<63)<=x<(1<<63)
    return x&((1<<64)-1)


def gap(top,other):
    v = number(subtract().run(bits(unsigned(top),WIDTH)+bits(unsigned(other),WIDTH)))
    assert v==top-other and 0<=v<1<<63
    return v


def maximum(values):
    if not values:
        return None
    high = 1<<63
    return order([x+high for x in values])[-1]-high


@lru_cache(None)
def address():
    # Words: lead, lead threshold, challenge gap, gap threshold.
    c = Circuit(3+4*WIDTH)
    phrase,seen,absent = c.pins[:3]
    a,b,d,e = [c.pins[i:i+WIDTH] for i in range(3,c.inputs,WIDTH)]
    c.outputs = (phrase,seen,c.greater(a,b),disjoin(c,absent,c.greater(d,e)))
    return c


def state(observation, thresholds):
    # [route, seen, literal agreement, lead over runner, lead over rival or null]
    route,seen,_,lead,delta = observation
    t,u = thresholds
    inputs = (int(route==2),seen,int(delta is None),*bits(lead,WIDTH),*bits(t,WIDTH),
              *bits(delta or 0,WIDTH),*bits(u,WIDTH))
    key = number(address().run(inputs))
    assert key==(route==2)+2*seen+4*(lead>t)+8*(delta is None or delta>u)
    return key


@lru_cache(None)
def learn():
    # Lanes are the 16 addresses and a seventeenth unconditional copy.
    c = Circuit(4+2*COUNT)
    active,diff,old,new = c.pins[:4]
    elig = c.AND(c.AND(active,diff),c.XOR(old,new))
    out = []
    for j,reward in enumerate((old,new)):
        carry = c.AND(elig,reward)
        for k in range(COUNT):
            x = c.pins[4+j*COUNT+k]
            out.append(c.XOR(x,carry))
            carry = c.AND(x,carry)
        out.append(carry)
    c.outputs = tuple(out)
    return c


@lru_cache(None)
def freeze():
    c = Circuit(2*COUNT)
    old,new = c.pins[:COUNT],c.pins[COUNT:]
    c.outputs = (c.greater(new,old),c.greater(old,new))
    return c


def fit(tape):
    # The gaps are captured before grading. Labels only feed the count cells.
    assert len(tape) < (1<<COUNT)
    rivals = [obs for _,obs,*_ in tape if obs is not None and not obs[2]]
    medians = []
    for field in (3,4):
        ordered = order([obs[field] for obs in rivals if obs[field] is not None])
        medians.append(ordered[len(ordered)//2])
    high = (1<<(STATES+1))-1
    pins = (0,)*(2*COUNT)
    check = [[0,0] for _ in range(STATES+1)]
    for i,obs,old,new in tape:
        if obs is None:
            assert old is None
            continue
        key = state(obs,medians)
        if obs[2]:
            assert old==new
        out = learn().run(((1<<key)|(1<<STATES),int(not obs[2])*high,old*high,new*high,*pins),high)
        assert not out[COUNT] and not out[-1]
        pins = (*out[:COUNT],*out[COUNT+1:-1])
        if old!=new:
            for lane in (key,STATES):
                check[lane][new]+=1
    counts = [[number((p>>j)&1 for p in pins[k:k+COUNT]) for k in (0,COUNT)]
              for j in range(STATES+1)]
    normal,reverse = freeze().run(pins,high)
    assert counts==check and normal==number(b>a for a,b in check) and reverse==number(a>b for a,b in check)
    return dict(thresholds=medians, counts=counts, policy=normal, reverse=reverse,
                lessons=len(tape), disagreements=len(rivals))


@lru_cache(None)
def route():
    c = Circuit(6)
    same,seen,normal,unconditional,reverse,enabled = c.pins
    take = c.AND(enabled,c.NOT(same))
    c.outputs = tuple(c.AND(take,k) for k in (normal,unconditional,reverse,c.NOT(seen)))
    return c


def choices(policy, obs):
    k = state(obs,policy['thresholds'])
    normal,reverse = policy['policy'],policy['reverse']
    branches = route().run((obs[2],obs[1],(normal>>k)&1,(normal>>STATES)&1,(reverse>>k)&1,1))
    assert list(branches)==[int(not obs[2] and b) for b in (
        policy['counts'][k][1]>policy['counts'][k][0],
        policy['counts'][-1][1]>policy['counts'][-1][0],
        policy['counts'][k][0]>policy['counts'][k][1], not obs[1])]
    # Index 0 is the incumbent, 1 is the MEM interval, 2 the blind control.
    return [0,1,*branches,2]
