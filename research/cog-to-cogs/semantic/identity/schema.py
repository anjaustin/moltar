"""Version the private store. Keep frozen reader 3 and its CLI unchanged."""
from pathlib import Path
import sys


def generate(store3):
    # The final two fields of a game fact were reserved (zero) in version 3.
    edits = [
        ("0x334d534d", "0x344d534d"),
        ("static int valid(", """/* For games only, name/length now locate a second mention's digits. */
static int valid_witness(const document *d, const fact *f, unsigned i) {
    if (!f->length) return !f->name;
    unsigned at=f->name, n=f->length;
    if (at<=f->number || at>=d->size || n!=1+(f->value>=10u) || n>d->size-at ||
        n>f->end-f->number || memcmp(d->text+at,d->text+f->number,n)) return 0;
    if (strchr("0123456789",d->text[at-1]) ||
        (at+n<d->size && strchr("0123456789",d->text[at+n]))) return 0;
    for (unsigned j=0; j<d->count; ++j)
        if (at==d->facts[j].number || (j!=i && at==d->facts[j].name)) return 0;
    return 1;
}

static int valid("""),
        ("f->length || f->name)", "!valid_witness(d,f,i))"),
    ]
    for before, after in edits:
        assert store3.count(before) == 1
        store3 = store3.replace(before, after)
    return store3


if __name__ == "__main__":
    assert __debug__
    out = Path(sys.argv[1])
    (out/"store4.c").write_text(generate((out/"store3.c").read_text()))
