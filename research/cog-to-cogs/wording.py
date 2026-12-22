"""Optional, post-study input normalization for the bounded count verifier.

Run as a JSON-lines filter. Supply a question, two documents in docs and an
optional draft. A deferral explicitly returns no verified answer.
"""
import json
import re
import sys

import grounding


def _sentence(q, s):
    """Preserve each sentence, including unrecognized qualifications."""
    n, u = q.name, q.unit
    word, num = grounding.WORD, grounding.NUMBER
    groups = rf"(?:the )?({word}) and ({word}) groups"
    m = re.fullmatch(rf"{groups} (?:together )?(?:cover|include|account for) all {u} at the {n}", s)
    if not m:
        m = re.fullmatch(rf"all {u} at the {n} (?:are covered by|belong to at least one of) {groups}", s)
    if m:
        return f"the {m[1]} and {m[2]} groups account for everything of this kind at the {n}"

    m = re.fullmatch(rf"of the ({num}) {u} at the {n}, exactly ({num}) are (not )?({word})", s)
    if not m:
        m = re.fullmatch(rf"the {n} has ({num}) {u} in total, exactly ({num}) of which are (not )?({word})", s)
    if m:
        total, count, negation, label = m.groups()
        return f"exactly {count} of the {total} {u} at the {n} are {negation or ''}{label}"

    if s in ("the groups are disjoint", f"no {u} belong to both groups",
             f"the groups have no {u} in common"):
        return "none belong to both groups"
    m = re.fullmatch(rf"exactly ({num}) {u} belong to both groups", s)
    if not m:
        m = re.fullmatch(rf"the groups have exactly ({num}) {u} in common", s)
    if m:
        return f"exactly {m[1]} belong to both groups"
    m = re.fullmatch(rf"the final total is ({num}) {u}, of which ({num}) are ({word})", s)
    if m:
        return f"the final total is {m[1]}, including {m[2]} that are {m[3]}"
    return s


def normalize(question, docs):
    q = grounding.request(question)
    if not q or len(docs) != 2:
        return docs
    result = []
    for doc in docs:
        if not doc.isascii() or len(doc) > 8192 or not doc.strip().endswith("."):
            return docs
        lines = [" ".join(part.lower().split()) for part in doc.strip()[:-1].split(".")]
        result.append(". ".join(_sentence(q, line) for line in lines)+".")
    return result


def review(question, docs, draft=None):
    if not isinstance(question, str) or not isinstance(docs, (list, tuple)) or not all(
            isinstance(d, str) for d in docs) or (draft is not None and not isinstance(draft, str)):
        raise ValueError("Expected a question, passages and optional draft as strings")
    evidence = normalize(question, docs)
    proof = grounding.derive(question, evidence)
    if proof is None:
        return dict(action="defer", answer=None)
    if draft is None:
        action, answer = "render", grounding.render(proof)
    else:
        action, answer = grounding.resolve(question, evidence, draft)
    if not grounding.accepts(proof, answer):
        raise ValueError("Unsupported response")
    facts = {k: proof.values()[k] for k in proof.request.slots}
    return dict(action=action, answer=answer, rule=proof.rule, facts=facts)


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(review(**json.loads(line))), flush=True)
