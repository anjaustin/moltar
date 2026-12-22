"""Count incompatible binary decisions without knowing which identity is correct."""


def minimum_errors(names, values):
    """The middle two views reverse the required decision. Ignore unreadable values."""
    a, b = (name.casefold() for name in names)
    if a == b or len(values) != 4 or any(v not in (None, a, b) for v in values):
        raise ValueError("Expected four decisions with two distinct options")
    totals = [0, 0]
    for i, value in enumerate(values):
        if value is not None:
            totals[(value == b) != (i in (1, 2))] += 1
    bound = min(totals)
    return dict(bound=bound, state="flag" if bound else "defer" if None in values else "consistent")
