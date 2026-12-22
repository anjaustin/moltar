"""Single-request screens. No question IDs, reference answers or sibling cases."""
import re


IGNORE = frozenset("""
    a an the and or of to at on in for from by with s
    who what which when where how many much
    is are was were be been has have had do did does
    i me we you he she it they this that there
    can will should
""".split())


def terms(text):
    return set(re.findall(r"\d+(?:[.:]\d+)?|[^\W\d_]+", text.casefold())) - IGNORE


def decide(question, ranked, draft, reversed_draft, singles, probabilities):
    """The probabilities are for text tokens of the full draft, excluding EOG."""
    first, second = map(terms, ranked)
    query = terms(question)
    novel = terms(draft) - query
    copied = bool(novel) and novel <= (first | second)
    sources = [i for i, doc in enumerate((first, second)) if query and query <= doc]
    source = None
    if len(sources) == 1:
        i = sources[0]
        docs = (first, second)
        if novel <= docs[i] and novel - docs[1-i]:
            source = i

    matches = [i for i, reply in enumerate(singles) if draft == reply]
    match = matches[0] if len(matches) == 1 else None
    aligned = source is not None and source == match
    order = reversed_draft == draft
    probable = min(probabilities) >= .5
    return dict(copy=copied, source=source is not None, probability=probable,
                order=order, dependence=match is not None, first_only=match == 0,
                aligned=aligned, primary=aligned and order,
                primary_probability=aligned and order and probable)
