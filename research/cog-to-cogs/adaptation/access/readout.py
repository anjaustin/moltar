"""Read a frozen score matrix given only the two unordered inventories."""
from itertools import permutations
from math import fsum, isfinite

METHODS = ("raw", "center", "match", "mean", "recenter", "rotate", "agree", "bags")


def common(values):
    """None denotes an abstention, never a correct UNKNOWN."""
    return values[0] if all(v==values[0] for v in values) else None


def independent(matrix, centered):
    # Subtract the same offset for this time from every question.
    offsets = {v:fsum(row[v] for row in matrix.values())/len(matrix) if centered else 0.
               for v in next(iter(matrix.values()))}
    answers = {}
    for key,row in matrix.items():
        adjusted = {v:x-offsets[v] for v,x in row.items()}
        best = max(adjusted.values())
        answers[key] = common([v for v,x in adjusted.items() if x==best])
    return answers


def allocations(ids, times):
    """Unique multisets of edges; repetitions of the same edge carry multiplicity."""
    assert len(ids)==len(times)==3
    return sorted({tuple(sorted(zip(sorted(ids),p))) for p in permutations(times)})


def match(edges, matrix):
    scores = [fsum(matrix[u][v] for u,v in candidate) for candidate in edges]
    best = max(scores)
    tied = [e for score,e in zip(scores,edges) if score==best]
    result = {}
    for u in matrix:
        options = []
        for e in tied:
            values = {t for key,t in e if key==u}
            options.append(values.pop() if len(values)==1 else "CONFLICT")
        result[u] = common(options)
    return result


def recover(ids, times, matrices):
    """Three cyclic presentations of the same evidence. No display text or pairing."""
    assert len(matrices)==3 and len(ids)==len(times)==3
    for mat in matrices:
        assert set(mat)==set(ids)
        for row in mat.values():
            assert set(row)==set(times) and all(isfinite(v) for v in row.values())
    total = {u:{v:fsum(m[u][v] for m in matrices) for v in sorted(set(times))}
             for u in sorted(set(ids))}
    blank = {u:dict.fromkeys(row,0.) for u,row in total.items()}
    edges = allocations(ids,times)
    votes = [match(edges,m) for m in matrices]
    return dict(raw=independent(matrices[0],False),center=independent(matrices[0],True),
                match=votes[0],mean=independent(total,False),recenter=independent(total,True),
                rotate=match(edges,total),agree={u:common([v[u] for v in votes]) for u in total},
                bags=match(edges,blank))


def answer(results, method, query):
    return results[method].get(query,"UNKNOWN")
