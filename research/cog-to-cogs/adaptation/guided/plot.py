"""Draw paired transfer estimates from the sealed records. No plotting dependencies."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recount import contrast, load


def signed(n):
    value = Decimal(n).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return f"{value:+.2f}".replace("-", "−") if n else "0.00"


def figure():
    rows, outputs, _ = load()
    methods = [("A6", "Combined"), ("A4", "Activation"), ("A5-high", "High Fisher"),
               ("A5-low", "Low Fisher"), ("A5-mix", "Mixed Fisher"),
               ("A7-random", "Random at random sites"), ("A7-guided", "Guided at random sites")]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 928 514" role="img" aria-labelledby="title desc">',
        '<title id="title">Sampled accuracy relative to A3, in percentage points</title>',
        '<desc id="desc">All paired intervals include zero. The combined method gains 2.34 points. '
        'Its gains come from rules, while scores on extrema decline.</desc>',
        '<rect width="928" height="514" fill="#ffffff"/>',
        '<g font-family="Arial, sans-serif" font-size="15" fill="#182935">',
        '<text x="20" y="30" font-size="19" font-weight="bold">Sampled transfer accuracy vs A3</text>',
        '<text x="20" y="54">Paired median difference in percentage points · 95% bootstrap intervals</text>',
        '<rect x="12" y="92" width="904" height="36" fill="#e3f4f2"/>',
        '<text x="20" y="84" font-weight="bold">Projection</text>',
        '<text x="712" y="84" font-weight="bold">Median</text>',
        '<text x="826" y="84" font-weight="bold">Interval</text>',
        '<text x="20" y="377" font-weight="bold">A6 by task</text>',
    ]

    def x(v):
        return 425 + 11*v

    for n in range(-15, 21, 5):
        color = "#485c69" if n == 0 else "#dde5e9"
        parts.append(f'<path d="M{x(n)} 92V352 M{x(n)} 388V460" stroke="{color}"/>')
        parts.append(f'<text x="{x(n)}" y="84" text-anchor="middle">{n:+d}</text>'.replace("+0", "0"))

    def estimate(y, arm, label, panel="transfer"):
        result = contrast(rows, outputs, panel, arm, "A3", draws=10000)
        point = result["median"]
        low, high = result["interval"]
        color = "#006f69" if arm == "A6" else "#405d82"
        parts.extend([
            f'<text x="20" y="{y+5}">{label}</text>',
            f'<path d="M{x(low)} {y}H{x(high)} M{x(low)} {y-5}v10 M{x(high)} {y-5}v10" '
            f'stroke="{color}" stroke-width="2"/>',
            f'<circle cx="{x(point)}" cy="{y}" r="5" fill="{color}"/>',
            f'<text x="767" y="{y+5}" text-anchor="end" fill="{color}" font-weight="bold">{signed(point)}</text>',
            f'<text x="906" y="{y+5}" text-anchor="end">{signed(low)} to {signed(high)}</text>',
        ])

    for i, (arm, label) in enumerate(methods):
        estimate(110 + 37*i, arm, arm.split("-")[0] + "  " + label)
    estimate(405, "A6", "Extrema", "extreme")
    estimate(442, "A6", "Conditional rules", "rule")
    parts.extend([
        '<text x="20" y="490" fill="#425565">A3 uses random directions on the selected blocks. '
        'Only the highlighted comparison was primary.</text>',
        '</g></svg>',
    ])
    return "\n".join(parts)


if __name__ == "__main__":
    print(figure())
