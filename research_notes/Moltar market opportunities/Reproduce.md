# Reproduce the Moltar market catalog

These commands run from the repository root. They use Python 3.9+, openpyxl 3.1.5, SQLite with FTS5 and an installed Playwright Chromium headless shell. The recorded runs used Python 3.9.6 and SQLite 3.51.0. If dependencies are isolated, expose the appropriate package directory via `PYTHONPATH` for each script and the local browser directory via `PLAYWRIGHT_BROWSERS_PATH` for the browser check. Use `-B -S` in that configuration. The scripts need no web access or checkpoint downloads.

```sh
study='research_notes/Moltar market opportunities'
python3 -B "$study/build.py"
python3 -B "$study/webcheck.py"
python3 -B "$study/verify_market.py"
```

[catalog.py](catalog.py) reads `A.psv` through `J.psv`, `Deployment.psv` and all 15 source registers with `csv.DictReader(delimiter="|", quoting=csv.QUOTE_NONE)`. It applies [review.py](review.py) to copies in memory. The overlay implements the [independent review](Challenges.md), keeps all original application IDs and source keys, adds citations to corrections and labels statistics from the sector protocols. In particular, M106, M175 and M282 are Adjacent. Related IDs can share an experiment while retaining different evidence and acceptance tests.

[build.py](build.py) writes the [static workbook](../../reports/Moltar%20market%20opportunities.xlsx) and injects escaped JSON into the [local template](explorer.template.html) to create the [offline catalog](../../reports/Moltar%20market%20opportunities.html). Rebuilding overwrites those two generated files. The [report](../../reports/Moltar%20market%20opportunities.md) and [five public journal entries](../../journal/markets_synth.md) are authored Markdown. The generated workbook is tracked alongside the report.

[webcheck.py](webcheck.py) opens only the generated file in a new offline Chromium context, checks every record and scoped link, and writes [webchecks.json](webchecks.json). Use `--screens` with an existing directory for optional desktop and mobile inspection. No publisher page is opened. [verify_market.py](verify_market.py) checks the ID sequence, distinct normalized names and metrics, grades, paths, status, sector membership, reference keys, exact URL counts, HTML payload, both workbook read modes, report links and figures. Excel filters are table filters. Row-height allowances and wrapped text are checked programmatically; platform-specific spreadsheet rendering can differ. The workbook contains no formulas, cached totals or macros.

## Check the archived measurements

With the original verified `moltar-determinism-eb11543.zip`, set `BUNDLE` to its location and run:

```sh
python3 -B "$study/verify_market.py" --bundle "$BUNDLE"
python3 -I -B -S "$study/Value_probe.py" "$BUNDLE"
```

The first command writes [verification.json](verification.json) only after checking the archive digests and CRCs, replay summaries, recorded resolver streams, phone scores, timing, memory and factual grading. Without the archive, it leaves the full verification log intact. The second command prints the [original control](Value_probe.py), including hypothetical link payloads. The original checks use the experimental overlay on base `b4b5a6e`; see the [technical review](Technical.md) and [experiment](../../research/colbert/experiment/README.md). The FTS5 comparison reruns on the host using the pinned labels and corpus. No Android trial or new model inference is part of this build.

The source library retains each key and its own scope, counting duplicate URL strings once for the distinct-URL total. Register resolution verifies the supplied key and link, without rechecking external availability. Vendor descriptions, program terms and list prices are specific to the cited versions and dates. Confirm permissions, currency, applicability and a current counteroffer before commercial work.
