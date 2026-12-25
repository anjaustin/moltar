"""Join references only to sealed actions. Ranks are diagnostics, never inputs."""
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recount
import rail_study as study
import grade_red as scoring
from rail_study import audit, passage, sha, save, load, write_rows


def acceptable(doc,refs):
    """Enumerate all contiguous answers to the unchanged whole-reply grader.

    Spaces separate every word/punctuation token. Normalization distributes
    across these spaces, including for articles and punctuation that vanish.
    """
    cleaned = [tuple(audit.clean(w).split()) for w in doc]
    answers = {tuple(r.split()) for r in refs}
    prefixes = {row[:i] for row in answers for i in range(len(row)+1)}
    for a in range(len(doc)):
        run = ()
        for k in range(a,len(doc)):
            run += cleaned[k]
            if run not in prefixes:
                break
            if run in answers:
                assert scoring.normalize(' '.join(doc[a:k+1])) in refs
                yield a,k+1


def best_rank(doc,refs,values):
    eligible = [study.index(len(doc),a,b) for a,b in acceptable(doc,refs)]
    if not eligible:
        return 0
    idx = max(eligible,key=values.__getitem__)
    score = values[idx]
    return 1+sum(v>score or (v==score and j<idx) for j,v in enumerate(values))


def grade(panel,mem,choices):
    source = study.ROOT if panel=='external' else None
    samples,pairs = study.probes.inputs(source)
    refs = scoring.references(source,pairs)
    judges,originals = {},{}
    for i,j in pairs.items():
        short = samples[i][0]
        assert samples[j][0][:len(short)]==short and refs[i]==refs[j]
        judges[i] = judges[j] = scoring.Scoring(refs[i],short,samples[j][0][len(short):])
        originals[j] = study.explain(samples[i][2],samples[i][3],choices[i][3])
    records = []
    for i,(item,action,(info,values),targets) in enumerate(zip(
            samples,choices,study.streams(mem,panel),refs,strict=True)):
        doc,_,draft,readers,_,_ = item
        row,observed,blind,prior,obs,_ = action
        assert i==row and list(info)==observed and len(doc)==info[0]
        if i not in judges:
            judges[i] = scoring.Scoring(targets,doc,())
        judge = judges[i]
        old = study.explain(draft,readers,prior)
        proposal = doc[info[1]:info[2]]
        assert (old==proposal)==obs[2] and audit.available(draft,proposal)==obs[1]
        marks = [judge.mark(t) for t in (old,proposal,doc[slice(*blind)])]
        rank = best_rank(doc,judge.refs,values)
        assert (rank==1)==marks[1][1]
        phrase = draft[slice(*prior[1])] if prior[1] is not None else None
        flags = [int(any(audit.available(text,r) for r in judge.literal)) for text in (doc,draft)]
        flags.extend([int(readers[0]==readers[1]==phrase),
                      int(any(acceptable(draft,judge.refs))),
                      int(audit.available(draft,originals[i])) if i in originals else None])
        records.append([i,rank,marks,flags])
    return records


def evaluate(inputs,mem,replica,prior,source,trained,actions,dest):
    seal = load(actions/'committed.json')
    frozen = recount.check(trained,'trained.json')
    assert seal['trained']==sha(trained/'trained.json') and seal['arms']==list(recount.ARMS)
    assert all(passage.digest(actions/k)==h for k,h in seal['files'].items())
    pins = recount.check(trained,'proposals.json')['pins']
    assert pins['code']==study.programs() and pins['source']==sha(source/'sealed.json')
    assert pins['prior']==sha(prior/'prefix.json') and pins['mem']==sha(mem/'sealed.json')
    assert pins['replica']==sha(replica/'sealed.json')
    assert sha(inputs/'sealed.json')==load(mem/'trained.json')['inputs']
    assert passage.receipt(inputs)['sources']==passage.sources()
    passage.compare(mem,replica)
    sources = {k:sha(HERE/k) for k in ('grade_field.py','recount.py','../redteam/grade_red.py')}
    reports,records = {},{}
    for panel in ('coqa','external'):
        choices = audit.rows(actions/(panel+'.jsonl'))
        records[panel] = grade(panel,mem,choices)
        reports[panel] = recount.report(panel,choices,records[panel],frozen['policy'],
                audit.rows(actions/'exchange.jsonl') if panel=='external' else None)
    assert all(sha(HERE/k)==h for k,h in sources.items()) and load(actions/'committed.json')==seal
    dest.mkdir()
    for folder,names in [(trained,(*frozen['files'],'trained.json')),
                         (actions,('committed.json','coqa.jsonl','external.jsonl','exchange.jsonl'))]:
        for name in names:
            shutil.copyfile(folder/name,dest/name)
    for src,name in [(source/'setup.json','native_setup'), (source/'sealed.json','native'),
                     (prior/'prefix.json','prefix'), (inputs/'sealed.json','inputs'),
                     (mem/'trained.json','mem_training'), (mem/'sealed.json','mem'),
                     (replica/'trained.json','scalar_training'),(replica/'sealed.json','scalar')]:
        shutil.copyfile(src,dest/(name+'.json'))
    for panel,data in records.items():
        write_rows(dest/(panel+'.grades'),data)
    save(dest/'results.json',dict(files={p.name:sha(p) for p in dest.iterdir()},code=sources,report=reports))
    recount.verify(dest)
    print('Report',sha(dest/'results.json'))


if __name__=='__main__':
    assert __debug__
    evaluate(*map(Path,sys.argv[1:]))
