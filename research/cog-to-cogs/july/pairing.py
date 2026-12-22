"""A comparison has no access to the source, calendar, references or grades."""
from math import isfinite


def compare(left, right):
    if left is None or right is None or not isfinite(left) or not isfinite(right) or left == right:
        return None
    return ("even", "odd") if left > right else ("odd", "even")
