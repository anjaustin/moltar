"""Passive metamorphic check. No access to prompts, references, grades or logits."""
import re


def decision(text, names):
    """Read a unique option in the final sentence. No assumed order or fallback."""
    sentences = [s for s in re.split(r"[.!?\n]+", text) if s.strip()]
    if not sentences:
        return None
    last = sentences[-1].casefold()
    found = {word.casefold() for word in names
             if re.search(r"\b"+re.escape(word.casefold())+r"\b", last)}
    return found.pop() if len(found) == 1 else None


def compare(left, right, must_change):
    if left is None or right is None:
        return "defer"
    if (left != right) == must_change:
        return "consistent"
    return "collapsed" if must_change else "unstable"
